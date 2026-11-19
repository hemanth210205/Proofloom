"""Reports: list, detail, revision history, revision content, citations with sources and
passages, the Critic review and the AUTHORITATIVE approval state. Read-only: no endpoint can
change report content or approval (approval is only ever granted by the Critic)."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Path, Query

from proofloom.api.deps import CurrentUser, ReportServiceDep
from proofloom.schemas.common import ERROR_RESPONSES, Page
from proofloom.schemas.research import (
    ApprovalStateResponse,
    CitationOut,
    ReportDetail,
    ReportSummary,
    ReviewResponse,
    RevisionDetail,
    RevisionSummary,
)

router = APIRouter(prefix="/reports", tags=["reports"], responses=ERROR_RESPONSES)
Version = Annotated[int, Path(ge=1, le=9999)]


@router.get("", response_model=Page[ReportSummary], summary="List the user's reports",
            description="Most recently updated first. ``approval.approved`` is authoritative.")
async def list_reports(user: CurrentUser, reports: ReportServiceDep,
                       limit: Annotated[int, Query(ge=1, le=100)] = 20,
                       offset: Annotated[int, Query(ge=0)] = 0) -> Page[ReportSummary]:
    items, total = await reports.list(user.id, limit=limit, offset=offset)
    return Page[ReportSummary](items=items, total=total, limit=limit, offset=offset)


@router.get("/{report_id}", response_model=ReportDetail,
            summary="A report with its current revision")
async def get_report(report_id: uuid.UUID, user: CurrentUser,
                     reports: ReportServiceDep) -> ReportDetail:
    return await reports.detail(user.id, report_id)


@router.get("/{report_id}/approval", response_model=ApprovalStateResponse,
            summary="Authoritative approval state",
            description="From ``approval_state``: one consistent read-only snapshot that "
                        "checks the approval binding (plan, scope, every planned task, the "
                        "cited syntheses and evidence). Never derived from a stored status.")
async def get_approval(report_id: uuid.UUID, user: CurrentUser,
                       reports: ReportServiceDep) -> ApprovalStateResponse:
    detail = await reports.detail(user.id, report_id)
    return await reports.approval(user.id, detail.job_id)


@router.get("/{report_id}/revisions", response_model=list[RevisionSummary],
            summary="Revision history", description="Oldest first; revisions are immutable.")
async def list_revisions(report_id: uuid.UUID, user: CurrentUser,
                         reports: ReportServiceDep) -> list[RevisionSummary]:
    return await reports.revisions(user.id, report_id)


@router.get("/{report_id}/revisions/{version}", response_model=RevisionDetail,
            summary="One revision's content and claims")
async def get_revision(report_id: uuid.UUID, version: Version, user: CurrentUser,
                       reports: ReportServiceDep) -> RevisionDetail:
    return await reports.revision(user.id, report_id, version)


@router.get("/{report_id}/citations", response_model=list[CitationOut],
            summary="Citations of the current revision")
async def current_citations(report_id: uuid.UUID, user: CurrentUser,
                            reports: ReportServiceDep) -> list[CitationOut]:
    return await reports.citations(user.id, report_id, None)


@router.get("/{report_id}/revisions/{version}/citations", response_model=list[CitationOut],
            summary="Citations of one revision",
            description="The immutable citation snapshot (source URL, title, domain, dates, "
                        "provenance) with the cited passage and an integrity flag.")
async def revision_citations(report_id: uuid.UUID, version: Version, user: CurrentUser,
                             reports: ReportServiceDep) -> list[CitationOut]:
    return await reports.citations(user.id, report_id, version)


@router.get("/{report_id}/review", response_model=ReviewResponse,
            summary="Critic review of the current revision")
async def current_review(report_id: uuid.UUID, user: CurrentUser,
                         reports: ReportServiceDep) -> ReviewResponse:
    return await reports.review(user.id, report_id, None)


@router.get("/{report_id}/revisions/{version}/review", response_model=ReviewResponse,
            summary="Critic review of one revision",
            description="Decision, score, issues (conflicts included), conflict coverage and "
                        "structured feedback. ``reviewed=false`` before the Critic ran.")
async def revision_review(report_id: uuid.UUID, version: Version, user: CurrentUser,
                          reports: ReportServiceDep) -> ReviewResponse:
    return await reports.review(user.id, report_id, version)
