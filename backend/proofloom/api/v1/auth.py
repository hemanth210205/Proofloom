from __future__ import annotations

import sqlalchemy as sa
from fastapi import APIRouter, Request, status

from proofloom.api.deps import AuthServiceDep, CurrentUser, SessionDep, SettingsDep, client_ip
from proofloom.core.byok import decrypt_secret, encrypt_secret, mask_key
from proofloom.database.models.user import User
from proofloom.schemas.auth import (
    AuthProvidersResponse,
    GoogleAuthRequest,
    LlmKeyRequest,
    LlmKeyStatusResponse,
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


def _key_status(user: User, settings: SettingsDep) -> LlmKeyStatusResponse:
    if not user.gemini_api_key_encrypted:
        return LlmKeyStatusResponse(configured=False)
    plaintext = decrypt_secret(user.gemini_api_key_encrypted, settings)
    if not plaintext:
        return LlmKeyStatusResponse(configured=False)
    return LlmKeyStatusResponse(
        configured=True,
        provider="gemini",
        model=user.llm_chat_model or "gemini-3.5-flash-lite",
        key_hint=mask_key(plaintext),
    )


@router.get("/llm-key", response_model=LlmKeyStatusResponse)
async def get_llm_key(user: CurrentUser, settings: SettingsDep) -> LlmKeyStatusResponse:
    return _key_status(user, settings)


@router.put("/llm-key", response_model=LlmKeyStatusResponse)
async def set_llm_key(
    body: LlmKeyRequest,
    user: CurrentUser,
    session: SessionDep,
    settings: SettingsDep,
) -> LlmKeyStatusResponse:
    encrypted = encrypt_secret(body.api_key, settings)
    await session.execute(
        sa.update(User)
        .where(User.id == user.id)
        .values(gemini_api_key_encrypted=encrypted, llm_chat_model=body.model)
    )
    await session.commit()
    return LlmKeyStatusResponse(
        configured=True,
        provider="gemini",
        model=body.model,
        key_hint=mask_key(body.api_key),
    )


@router.delete("/llm-key", status_code=status.HTTP_204_NO_CONTENT)
async def delete_llm_key(user: CurrentUser, session: SessionDep) -> None:
    await session.execute(
        sa.update(User)
        .where(User.id == user.id)
        .values(gemini_api_key_encrypted=None, llm_chat_model=None)
    )
    await session.commit()
