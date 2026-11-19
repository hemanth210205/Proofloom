from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from proofloom import __version__
from proofloom.api.deps import LLMDep, get_database
from proofloom.database.session import Database

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/health", tags=["health"])

_DB_CHECK_TIMEOUT_SECONDS = 3.0


@router.get("/live")
async def live() -> dict[str, str]:
    """Process is up. Does not touch dependencies."""
    return {"status": "ok", "version": __version__}


@router.get("/ready")
async def ready(db: Database = Depends(get_database)) -> JSONResponse:  # noqa: B008
    """Dependencies are reachable. 503 if not (details are logged, not returned)."""
    checks: dict[str, str] = {}
    try:
        await asyncio.wait_for(db.ping(), timeout=_DB_CHECK_TIMEOUT_SECONDS)
        checks["database"] = "ok"
    except Exception as exc:  # report, never swallow silently
        logger.warning("readiness: database check failed", extra={"error": repr(exc)})
        checks["database"] = "unavailable"
    ok = all(v == "ok" for v in checks.values())
    return JSONResponse(
        status_code=200 if ok else 503,
        content={"status": "ready" if ok else "not_ready", "checks": checks},
    )


@router.get("/llm")
async def llm_health(llm: LLMDep) -> JSONResponse:
    """LLM provider state, independent of /ready. Never loads the model.

    status: unavailable | model_not_installed (503) | installed | loaded (200).
    Deliberately minimal: no base URL, no error text (details are logged server-side).
    """
    health = await llm.health()
    return JSONResponse(
        status_code=200 if health.status.usable else 503,
        content={
            "status": health.status.value,
            "provider": health.provider,
            "model": {"name": health.model, "installed": health.installed,
                      "loaded": health.loaded},
            "version": health.version,
        },
    )
