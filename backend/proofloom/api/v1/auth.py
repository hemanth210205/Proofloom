from __future__ import annotations

from fastapi import APIRouter, Request, status

from proofloom.api.deps import AuthServiceDep, CurrentUser, client_ip
from proofloom.schemas.auth import (
    AuthProvidersResponse,
    GoogleAuthRequest,
    LoginRequest,
    RegisterRequest,
    TokenResponse,
    UserResponse,
)
from proofloom.schemas.common import ERROR_RESPONSES

router = APIRouter(prefix="/auth", tags=["auth"], responses=ERROR_RESPONSES)


@router.post("/register", status_code=status.HTTP_201_CREATED, response_model=UserResponse)
async def register(body: RegisterRequest, request: Request, auth: AuthServiceDep) -> UserResponse:
    user = await auth.register(
        email=body.email, password=body.password, display_name=body.display_name,
        ip=client_ip(request),
    )
    return UserResponse.model_validate(user)


@router.post("/login", response_model=TokenResponse)
async def login(body: LoginRequest, request: Request, auth: AuthServiceDep) -> TokenResponse:
    token = await auth.login(email=body.email, password=body.password, ip=client_ip(request))
    return TokenResponse(access_token=token.token, expires_at=token.expires_at)


@router.get("/providers", response_model=AuthProvidersResponse)
async def providers(auth: AuthServiceDep) -> AuthProvidersResponse:
    return AuthProvidersResponse(google_client_id=auth.settings.google_client_id)


@router.post("/google", response_model=TokenResponse)
async def google_login(
    body: GoogleAuthRequest, request: Request, auth: AuthServiceDep
) -> TokenResponse:
    token = await auth.login_with_google(credential=body.credential, ip=client_ip(request))
    return TokenResponse(access_token=token.token, expires_at=token.expires_at)


@router.get("/me", response_model=UserResponse)
async def me(user: CurrentUser) -> UserResponse:
    return UserResponse.model_validate(user)
