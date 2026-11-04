"""Password hashing (Argon2id via pwdlib) and JWT access tokens (PyJWT)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import jwt
from pwdlib import PasswordHash
from pwdlib.hashers.argon2 import Argon2Hasher

from proofloom.core.config import AuthSettings

_password_hash = PasswordHash((Argon2Hasher(),))

# A fixed dummy hash lets login spend the same time verifying when the user does not exist,
# so response timing does not reveal which emails are registered.
_DUMMY_HASH = _password_hash.hash("timing-equaliser-not-a-real-password")


def hash_password(password: str) -> str:
    return _password_hash.hash(password)


def verify_password(password: str, password_hash: str | None) -> bool:
    if password_hash is None:
        _password_hash.verify(password, _DUMMY_HASH)
        return False
    return _password_hash.verify(password, password_hash)


class InvalidTokenError(Exception):
    """Raised when a token is malformed, expired, or has invalid claims."""


@dataclass(frozen=True, slots=True)
class AccessToken:
    token: str
    expires_at: datetime


def create_access_token(user_id: uuid.UUID, settings: AuthSettings) -> AccessToken:
    if settings.jwt_secret is None:
        raise RuntimeError("JWT secret is not configured")
    now = datetime.now(UTC)
    expires_at = now + timedelta(minutes=settings.access_token_minutes)
    claims = {
        "sub": str(user_id),
        "iat": now,
        "exp": expires_at,
        "jti": uuid.uuid4().hex,
        "typ": "access",
    }
    token = jwt.encode(
        claims, settings.jwt_secret.get_secret_value(), algorithm=settings.jwt_algorithm
    )
    return AccessToken(token=token, expires_at=expires_at)


def decode_access_token(token: str, settings: AuthSettings) -> uuid.UUID:
    """Validate a token and return the user id it was issued for."""
    if settings.jwt_secret is None:
        raise RuntimeError("JWT secret is not configured")
    try:
        claims = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=[settings.jwt_algorithm],  # never accept the token's own alg header
            options={"require": ["sub", "exp", "iat", "typ"]},
        )
    except jwt.PyJWTError as exc:
        raise InvalidTokenError(str(exc)) from exc
    if claims.get("typ") != "access":
        raise InvalidTokenError("wrong token type")
    try:
        return uuid.UUID(claims["sub"])
    except (ValueError, TypeError) as exc:
        raise InvalidTokenError("invalid subject") from exc
