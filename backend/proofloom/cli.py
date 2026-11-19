"""Development CLI: ``python -m proofloom.cli <command>``.

Commands
    run-task --user EMAIL --question TEXT [--query Q ...]
        Creates a development project/job/task for that user and runs the acquisition pipeline
        on it. NEEDS the database AND outbound network (search + page fetches): live use is
        opt-in (Phase 3 Stage 7).
    rerun-task --user EMAIL TASK_ID [--query Q ...]
        Runs an existing task again as a NEW execution (``rerun=True``).
    show-task --user EMAIL TASK_ID
        Prints the task status, its summary and its candidate links (owner-scoped).
    run-job --user EMAIL --topic TEXT [--description TEXT] [--auto-approve]
        Creates a development project/job and runs the agent driver (Phase 4, plan v6 §8):
        Planner → plan approval → research → synthesis → report → critic. REAL run: database,
        Ollama and outbound network. Stops at the plan approval unless --auto-approve (which
        writes an auditable approval row and bypasses no validation).
    resume-job --user EMAIL JOB_ID [--auto-approve]
        Runs the driver again on an existing job; every finished step is reused.
    decide-plan --user EMAIL JOB_ID (--approve | --reject) [--feedback TEXT]
        Decides the job's pending plan approval.
    purge-source-text --older-than-days N (--dry-run | --yes)
        Retention: NULLs ``sources.content_text`` and drops the block layout for sources
        retrieved more than N days ago. Evidence passages are kept. Without ``--yes`` nothing is
        changed.

Always runs on a SelectorEventLoop (psycopg's async mode cannot use Windows' Proactor loop).
Exit codes: 0 ok, 1 failure, 2 usage error / not found.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from collections.abc import Callable, Coroutine, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from proofloom.database.session import selector_loop_factory

EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m proofloom.cli",
                                     description="Proof-Loom development commands")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run-task", help="create a dev task and run acquisition (DB + network)")
    run.add_argument("--user", required=True, help="owner e-mail")
    run.add_argument("--question", required=True)
    run.add_argument("--query", action="append", default=None,
                     help="search query (repeatable); default: the question")

    rerun = sub.add_parser("rerun-task", help="run an existing task as a new execution")
    rerun.add_argument("--user", required=True)
    rerun.add_argument("task_id", type=uuid.UUID)
    rerun.add_argument("--query", action="append", default=None)

    show = sub.add_parser("show-task", help="print a task's outcome")
    show.add_argument("--user", required=True)
    show.add_argument("task_id", type=uuid.UUID)

    job = sub.add_parser("run-job", help="create a dev job and run the agents (DB + LLM + net)")
    job.add_argument("--user", required=True, help="owner e-mail")
    job.add_argument("--topic", required=True)
    job.add_argument("--description", default=None)
    job.add_argument("--auto-approve", action="store_true",
                     help="approve the plan (recorded as an approval row)")

    resume = sub.add_parser("resume-job", help="run the agents again on an existing job")
    resume.add_argument("--user", required=True)
    resume.add_argument("job_id", type=uuid.UUID)
    resume.add_argument("--auto-approve", action="store_true")

    decide = sub.add_parser("decide-plan", help="approve or reject a job's pending plan")
    decide.add_argument("--user", required=True)
    decide.add_argument("job_id", type=uuid.UUID)
    verdict = decide.add_mutually_exclusive_group(required=True)
    verdict.add_argument("--approve", action="store_true")
    verdict.add_argument("--reject", action="store_true")
    decide.add_argument("--feedback", default=None)

    purge = sub.add_parser("purge-source-text", help="retention: drop old stored page text")
    purge.add_argument("--older-than-days", type=int, required=True)
    mode = purge.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="only count")
    mode.add_argument("--yes", action="store_true", help="really purge")
    return parser


def purge_cutoff(days: int, *, now: datetime | None = None) -> datetime:
    if days < 0:
        raise ValueError("older-than-days must be >= 0")
    return (now or datetime.now(UTC)) - timedelta(days=days)


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str, ensure_ascii=False))  # noqa: T201


# ---------------------------------------------------------------------- commands (DB)


async def _owner_id(session: Any, email: str) -> uuid.UUID | None:
    from proofloom.database.repositories.users import UserRepository

    user = await UserRepository(session).get_by_email(email.strip().lower())
    return user.id if user else None


async def _run(args: argparse.Namespace, *, rerun: bool) -> int:
    from proofloom.core.config import get_settings
    from proofloom.database.repositories.research import ResearchRepository
    from proofloom.database.session import Database
    from proofloom.research.pipeline import TaskAcquisition
    from proofloom.research.sql_store import SqlAcquisitionStore
    from proofloom.search.factory import build_search_service
    from proofloom.tools.fetcher import SafeFetcher

    settings = get_settings()
    db = Database(settings.db)
    try:
        async with db.session_factory() as s, s.begin():
            owner = await _owner_id(s, args.user)
            if owner is None:
                print("error: unknown user", file=sys.stderr)  # noqa: T201
                return EXIT_USAGE
            if rerun:
                task_id = args.task_id
            else:
                _job, task = await ResearchRepository(s).create_dev_task(
                    owner, question=args.question)
                task_id = task.id
        search = build_search_service(settings)
        async with SafeFetcher(settings.fetch) as fetcher:
            try:
                pipeline = TaskAcquisition(
                    SqlAcquisitionStore(db.session_factory), search, fetcher,
                    fetch=settings.fetch, evidence=settings.evidence, limits=settings.limits)
                report = await pipeline.run(owner, task_id, queries=args.query, rerun=rerun)
            finally:
                await search.aclose()
        _print({"task_id": str(task_id), **report.as_summary()})
        return EXIT_OK
    finally:
        await db.dispose()


async def _show(args: argparse.Namespace) -> int:
    from proofloom.core.config import get_settings
    from proofloom.database.repositories.research import ResearchRepository
    from proofloom.database.repositories.task_sources import TaskSourceRepository
    from proofloom.database.session import Database

    db = Database(get_settings().db)
    try:
        async with db.session_factory() as s:
            owner = await _owner_id(s, args.user)
            task = (await ResearchRepository(s).get_task_for_owner(owner, args.task_id)
                    if owner else None)
            if task is None:
                print("error: task not found", file=sys.stderr)  # noqa: T201
                return EXIT_USAGE
            links = await TaskSourceRepository(s).list_for_task(task.id)
            _print({"task_id": str(task.id), "status": task.status.value,
                    "summary": task.result_summary, "error": task.error,
                    "sources": [{"rank": r.search_rank, "status": r.status.value,
                                 "reason": r.reason, "url": r.url,
                                 "evidence_count": r.evidence_count} for r in links]})
            return EXIT_OK
    finally:
        await db.dispose()


async def _purge(args: argparse.Namespace) -> int:
    from proofloom.core.config import get_settings
    from proofloom.database.repositories.sources import SourceRepository
    from proofloom.database.session import Database

    cutoff = purge_cutoff(args.older_than_days)
    db = Database(get_settings().db)
    try:
        async with db.session_factory() as s, s.begin():
            n = await SourceRepository(s).purge_text(older_than=cutoff, dry_run=args.dry_run)
        _print({"older_than": cutoff.isoformat(), "dry_run": args.dry_run,
                "sources": n})
        return EXIT_OK
    finally:
        await db.dispose()


async def _job(args: argparse.Namespace, *, create: bool) -> int:
    from proofloom.agents.driver import DriverDeps, LiveAgents, SqlApprovalStore, run_job
    from proofloom.core.config import get_settings
    from proofloom.database.models import ResearchJob, ResearchProject
    from proofloom.database.session import Database
    from proofloom.llm.factory import create_llm_service
    from proofloom.research.pipeline import TaskAcquisition
    from proofloom.research.sql_store import SqlAcquisitionStore
    from proofloom.search.factory import build_search_service
    from proofloom.tools.fetcher import SafeFetcher

    settings = get_settings()
    db = Database(settings.db)
    try:
        async with db.session_factory() as s, s.begin():
            owner = await _owner_id(s, args.user)
            if owner is None:
                print("error: unknown user", file=sys.stderr)  # noqa: T201
                return EXIT_USAGE
            if create:
                project = ResearchProject(owner_id=owner, name="Development")
                s.add(project)
                await s.flush()
                job = ResearchJob(project_id=project.id, owner_id=owner, topic=args.topic,
                                  description=args.description,
                                  thread_id=f"dev-{uuid.uuid4()}",
                                  config={"source": "dev-cli"})
                s.add(job)
                await s.flush()
                job_id = job.id
            else:
                job_id = args.job_id
        llm = create_llm_service(settings)
        search = build_search_service(settings)
        try:
            async with SafeFetcher(settings.fetch) as fetcher:
                acquisition = TaskAcquisition(
                    SqlAcquisitionStore(db.session_factory), search, fetcher,
                    fetch=settings.fetch, evidence=settings.evidence, limits=settings.limits)
                agents = LiveAgents(session_factory=db.session_factory, settings=settings,
                                    llm=llm, acquisition=acquisition)
                result = await run_job(owner, job_id, deps=DriverDeps(
                    agents, SqlApprovalStore(db.session_factory)),
                    auto_approve=args.auto_approve)
        finally:
            await search.aclose()
            await llm.aclose()
        _print(result.as_summary())
        return EXIT_FAIL if result.stage in ("failed", "lease_held") else EXIT_OK
    finally:
        await db.dispose()


async def _decide_plan(args: argparse.Namespace) -> int:
    from proofloom.agents.driver import SqlApprovalStore
    from proofloom.agents.errors import AgentError
    from proofloom.core.config import get_settings
    from proofloom.database.session import Database

    db = Database(get_settings().db)
    try:
        async with db.session_factory() as s, s.begin():
            owner = await _owner_id(s, args.user)
        if owner is None:
            print("error: unknown user", file=sys.stderr)  # noqa: T201
            return EXIT_USAGE
        try:
            view = await SqlApprovalStore(db.session_factory).decide(
                owner, args.job_id, approve=args.approve, decided_by=owner,
                feedback=args.feedback)
        except AgentError as exc:
            print(f"error: {exc.code}", file=sys.stderr)  # noqa: T201
            return EXIT_USAGE if exc.code == "job_not_found" else EXIT_FAIL
        _print({"job_id": str(args.job_id), "approval_id": str(view.id),
                "status": view.status.value, "plan_attempt": view.plan_attempt})
        return EXIT_OK
    finally:
        await db.dispose()


Command = Callable[[argparse.Namespace], Coroutine[Any, Any, int]]
COMMANDS: dict[str, Command] = {
    "run-task": lambda a: _run(a, rerun=False),
    "rerun-task": lambda a: _run(a, rerun=True),
    "show-task": _show,
    "run-job": lambda a: _job(a, create=True),
    "resume-job": lambda a: _job(a, create=False),
    "decide-plan": _decide_plan,
    "purge-source-text": _purge,
}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "purge-source-text" and args.older_than_days < 0:
        print("error: --older-than-days must be >= 0", file=sys.stderr)  # noqa: T201
        return EXIT_USAGE
    try:
        return asyncio.run(COMMANDS[args.command](args), loop_factory=selector_loop_factory)
    except KeyboardInterrupt:
        return EXIT_FAIL
    except Exception as exc:  # report the class only: messages may carry connection details
        print(f"error: {type(exc).__name__}", file=sys.stderr)  # noqa: T201
        return EXIT_FAIL


if __name__ == "__main__":
    raise SystemExit(main())
