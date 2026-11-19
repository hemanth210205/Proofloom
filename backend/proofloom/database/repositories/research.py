"""Projects, jobs and tasks. Every read of a job/task is scoped to its owner (D11)."""

from __future__ import annotations

import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from proofloom.database.models import ResearchJob, ResearchProject, ResearchTask
from proofloom.database.models.enums import JobStatus


class ResearchRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_task_for_owner(self, owner_id: uuid.UUID, task_id: uuid.UUID, *,
                                 lock: bool = False) -> ResearchTask | None:
        stmt = (select(ResearchTask)
                .join(ResearchJob, ResearchJob.id == ResearchTask.job_id)
                .where(ResearchTask.id == task_id, ResearchJob.owner_id == owner_id))
        if lock:
            stmt = stmt.with_for_update(of=ResearchTask)
        return (await self.session.execute(stmt)).scalar_one_or_none()

    async def lock_task(self, task_id: uuid.UUID) -> ResearchTask | None:
        stmt = select(ResearchTask).where(ResearchTask.id == task_id).with_for_update()
        return (await self.session.execute(stmt)).scalar_one_or_none()

    async def create_dev_task(self, owner_id: uuid.UUID, *, question: str,
                              project_name: str = "Development",
                              ) -> tuple[ResearchJob, ResearchTask]:
        """Development CLI only: a project, a RUNNING job and one PENDING task."""
        project = ResearchProject(owner_id=owner_id, name=project_name[:200])
        self.session.add(project)
        await self.session.flush()
        job = ResearchJob(project_id=project.id, owner_id=owner_id, topic=question,
                          thread_id=f"dev-{uuid.uuid4()}", status=JobStatus.RUNNING,
                          config={"source": "dev-cli"})
        self.session.add(job)
        await self.session.flush()
        task = ResearchTask(job_id=job.id, question_key="RQ-001", question=question)
        self.session.add(task)
        await self.session.flush()
        return job, task
