"""FastAPI dependencies: settings, DB session, services and the authenticated user."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from proofloom.api.sse import SseSettings
from proofloom.core.config import Settings
from proofloom.core.errors import AuthenticationError
from proofloom.database.models import User
from proofloom.database.session import Database
from proofloom.llm.service import LLMService
from proofloom.services.auth_service import AuthService
from proofloom.services.jobs import JobRunner, JobService, live_agents_factory
from proofloom.services.reports import ReportService

_bearer = HTTPBearer(auto_error=False)


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_database(request: Request) -> Database:
    return request.app.state.db


def get_llm(request: Request) -> LLMService:
    return request.app.state.llm


LLMDep = Annotated[LLMService, Depends(get_llm)]


async def get_session(
    db: Annotated[Database, Depends(get_database)],
) -> AsyncIterator[AsyncSession]:
    async with db.session_factory() as session:
        yield session


SettingsDep = Annotated[Settings, Depends(get_settings_dep)]
SessionDep = Annotated[AsyncSession, Depends(get_session)]


def get_auth_service(session: SessionDep, settings: SettingsDep) -> AuthService:
    return AuthService(session, settings.auth)


AuthServiceDep = Annotated[AuthService, Depends(get_auth_service)]


async def get_current_user(
    auth: AuthServiceDep,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> User:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise AuthenticationError("Not authenticated")
    return await auth.resolve_user(credentials.credentials)


CurrentUser = Annotated[User, Depends(get_current_user)]


def client_ip(request: Request) -> str | None:
    return request.client.host if request.client else None


# ---------------------------------------------------------------------- research product API


def get_job_service(db: Annotated[Database, Depends(get_database)]) -> JobService:
    return JobService(db.session_factory)


def get_report_service(db: Annotated[Database, Depends(get_database)]) -> ReportService:
    return ReportService(db.session_factory)


def get_runner(request: Request) -> JobRunner:
    """The process-wide job runner (created on first use; shut down with the app)."""
    state = request.app.state
    runner = getattr(state, "runner", None)
    if runner is None:
        factory = getattr(state, "agents_factory", None) or live_agents_factory(state)
        runner = state.runner = JobRunner(state.db.session_factory, factory)
    return runner


def get_sse_settings(request: Request) -> SseSettings:
    return getattr(request.app.state, "sse_settings", None) or SseSettings()


JobServiceDep = Annotated[JobService, Depends(get_job_service)]
ReportServiceDep = Annotated[ReportService, Depends(get_report_service)]
RunnerDep = Annotated[JobRunner, Depends(get_runner)]
SseSettingsDep = Annotated[SseSettings, Depends(get_sse_settings)]
