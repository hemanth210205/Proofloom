"""Development CLI: parsing, safety rails and the selector event loop. No database is touched:
command coroutines are replaced by recorders."""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid
from datetime import UTC, datetime
from typing import Any

import pytest

from proofloom import cli
from proofloom.database.session import selector_loop_factory

TASK = str(uuid.uuid4())


@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, argparse.Namespace, Any]]:
    calls: list[tuple[str, argparse.Namespace, Any]] = []

    def recorder(name: str) -> Any:
        async def command(args: argparse.Namespace) -> int:
            calls.append((name, args, type(asyncio.get_running_loop())))
            return 0
        return command

    monkeypatch.setattr(cli, "COMMANDS", {name: recorder(name) for name in cli.COMMANDS})
    return calls


@pytest.mark.parametrize(("argv", "command", "checks"), [
    (["run-task", "--user", "a@b.dev", "--question", "Why?"], "run-task",
     {"user": "a@b.dev", "question": "Why?", "query": None}),
    (["run-task", "--user", "a@b.dev", "--question", "Why?", "--query", "q1", "--query", "q2"],
     "run-task", {"query": ["q1", "q2"]}),
    (["rerun-task", "--user", "a@b.dev", TASK], "rerun-task", {"task_id": uuid.UUID(TASK)}),
    (["show-task", "--user", "a@b.dev", TASK], "show-task", {"task_id": uuid.UUID(TASK)}),
    (["purge-source-text", "--older-than-days", "30", "--dry-run"], "purge-source-text",
     {"older_than_days": 30, "dry_run": True, "yes": False}),
    (["purge-source-text", "--older-than-days", "30", "--yes"], "purge-source-text",
     {"dry_run": False, "yes": True}),
])
def test_dispatch(recorded: list, argv: list[str], command: str, checks: dict) -> None:
    assert cli.main(argv) == 0
    ((name, args, loop_type),) = recorded
    assert name == command
    for key, value in checks.items():
        assert getattr(args, key) == value
    if sys.platform == "win32":
        assert loop_type is asyncio.SelectorEventLoop


@pytest.mark.parametrize("argv", [
    [],
    ["run-task", "--question", "q"],                                   # no user
    ["show-task", "--user", "a@b.dev", "not-a-uuid"],
    ["purge-source-text", "--older-than-days", "30"],                  # neither mode
    ["purge-source-text", "--older-than-days", "30", "--dry-run", "--yes"],
    ["purge-source-text", "--older-than-days", "x", "--yes"],
])
def test_usage_errors(recorded: list, argv: list[str]) -> None:
    with pytest.raises(SystemExit) as info:
        cli.main(argv)
    assert info.value.code == 2 and recorded == []


def test_negative_days_refused(recorded: list) -> None:
    assert cli.main(["purge-source-text", "--older-than-days", "-1", "--yes"]) == 2
    assert recorded == []


def test_purge_cutoff() -> None:
    now = datetime(2026, 11, 6, tzinfo=UTC)
    assert cli.purge_cutoff(30, now=now) == datetime(2026, 10, 7, tzinfo=UTC)
    assert cli.purge_cutoff(0, now=now) == now
    with pytest.raises(ValueError):
        cli.purge_cutoff(-1, now=now)


def test_failures_print_only_the_exception_class(monkeypatch: pytest.MonkeyPatch,
                                                 capsys: pytest.CaptureFixture[str]) -> None:
    async def boom(args: argparse.Namespace) -> int:
        raise RuntimeError("postgresql://user:hunter2@127.0.0.1:5433/db unreachable")

    monkeypatch.setattr(cli, "COMMANDS", {**cli.COMMANDS, "show-task": boom})
    assert cli.main(["show-task", "--user", "a@b.dev", TASK]) == 1
    err = capsys.readouterr().err
    assert err.strip() == "error: RuntimeError" and "hunter2" not in err


def test_selector_loop_factory_is_used(monkeypatch: pytest.MonkeyPatch, recorded: list) -> None:
    seen: dict[str, Any] = {}
    real_run = asyncio.run

    def spy(coro: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        return real_run(coro, **kwargs)

    monkeypatch.setattr(cli.asyncio, "run", spy)
    cli.main(["show-task", "--user", "a@b.dev", TASK])
    assert seen["loop_factory"] is selector_loop_factory


def test_module_is_runnable() -> None:
    import subprocess
    from pathlib import Path

    out = subprocess.run([sys.executable, "-m", "proofloom.cli", "--help"],  # noqa: S603
                         capture_output=True, text=True, timeout=60, check=True,
                         cwd=Path(__file__).resolve().parents[2])
    for command in cli.COMMANDS:
        assert command in out.stdout
