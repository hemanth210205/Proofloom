from fastapi import APIRouter

from proofloom.api.v1 import auth, health, jobs, reports

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(health.router)
api_router.include_router(auth.router)
api_router.include_router(jobs.router)
api_router.include_router(reports.router)
