"""Registration, login and token → user resolution."""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from proofloom.core.config import AuthSettings
from proofloom.core.errors import AuthenticationError, ConflictError
from proofloom.core.security import (
    AccessToken,
    InvalidTokenError,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from proofloom.database.models import User
from proofloom.database.repositories.users import AuditLogRepository, UserRepository

logger = logging.getLogger(__name__)

_INVALID_CREDENTIALS = "Invalid email or password"


class AuthService:
    def __init__(self, session: AsyncSession, settings: AuthSettings) -> None:
        self.session = session
        self.settings = settings
        self.users = UserRepository(session)
        self.audit = AuditLogRepository(session)

    async def register(
        self, *, email: str, password: str, display_name: str | None, ip: str | None
    ) -> User:
        if await self.users.get_by_email(email) is not None:
            raise ConflictError("An account with this email already exists")
        user = User(
            email=email,
            password_hash=hash_password(password),
            display_name=display_name,
            is_active=True,
        )
        try:
            await self.users.add(user)
            await self.audit.record(
                "auth.register", actor_user_id=user.id, target_type="user",
                target_id=user.id, ip_address=ip,
            )
            await self.session.commit()
        except IntegrityError as exc:  # concurrent registration with the same email
            await self.session.rollback()
            raise ConflictError("An account with this email already exists") from exc
        await self.session.refresh(user)
        logger.info("user registered", extra={"user_id": str(user.id)})
        return user

    async def login(self, *, email: str, password: str, ip: str | None) -> AccessToken:
        user = await self.users.get_by_email(email)
        # verify_password runs a dummy hash when the user is missing (uniform timing).
        valid = verify_password(password, user.password_hash if user else None)
        if user is None or not valid or not user.is_active:
            await self.audit.record(
                "auth.login_failed",
                actor_user_id=user.id if user else None,
                target_type="user",
                target_id=user.id if user else None,
                ip_address=ip,
            )
            await self.session.commit()
            logger.info("login failed", extra={"known_user": user is not None})
            raise AuthenticationError(_INVALID_CREDENTIALS)

        user.last_login_at = datetime.now(UTC)
        await self.audit.record(
            "auth.login", actor_user_id=user.id, target_type="user", target_id=user.id,
            ip_address=ip,
        )
        await self.session.commit()
        return create_access_token(user.id, self.settings)

    async def resolve_user(self, token: str) -> User:
        try:
            user_id = decode_access_token(token, self.settings)
        except InvalidTokenError as exc:
            raise AuthenticationError("Invalid or expired token") from exc
        user = await self.users.get(user_id)
        if user is None or not user.is_active:
            raise AuthenticationError("Invalid or expired token")
        return user
