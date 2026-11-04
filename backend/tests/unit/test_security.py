import uuid
from datetime import UTC, datetime, timedelta

import jwt
import pytest
from pydantic import SecretStr

from proofloom.core.config import AuthSettings
from proofloom.core.security import (
    InvalidTokenError,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)

SETTINGS = AuthSettings(jwt_secret=SecretStr("s" * 48), access_token_minutes=5)


def test_password_hash_roundtrip() -> None:
    h = hash_password("correct horse battery staple")
    assert h.startswith("$argon2id$")
    assert verify_password("correct horse battery staple", h)
    assert not verify_password("wrong", h)


def test_verify_against_missing_user_returns_false() -> None:
    assert verify_password("anything", None) is False


def test_token_roundtrip() -> None:
    uid = uuid.uuid4()
    tok = create_access_token(uid, SETTINGS)
    assert decode_access_token(tok.token, SETTINGS) == uid
    assert tok.expires_at > datetime.now(UTC)


def test_expired_token_rejected() -> None:
    now = datetime.now(UTC)
    token = jwt.encode(
        {"sub": str(uuid.uuid4()), "iat": now - timedelta(hours=2),
         "exp": now - timedelta(hours=1), "typ": "access"},
        "s" * 48, algorithm="HS256",
    )
    with pytest.raises(InvalidTokenError):
        decode_access_token(token, SETTINGS)


def test_wrong_secret_rejected() -> None:
    other = AuthSettings(jwt_secret=SecretStr("o" * 48))
    tok = create_access_token(uuid.uuid4(), other)
    with pytest.raises(InvalidTokenError):
        decode_access_token(tok.token, SETTINGS)


def test_alg_none_rejected() -> None:
    now = datetime.now(UTC)
    token = jwt.encode(
        {"sub": str(uuid.uuid4()), "iat": now, "exp": now + timedelta(minutes=5),
         "typ": "access"},
        key=None, algorithm="none",
    )
    with pytest.raises(InvalidTokenError):
        decode_access_token(token, SETTINGS)


def test_wrong_token_type_rejected() -> None:
    now = datetime.now(UTC)
    token = jwt.encode(
        {"sub": str(uuid.uuid4()), "iat": now, "exp": now + timedelta(minutes=5),
         "typ": "refresh"},
        "s" * 48, algorithm="HS256",
    )
    with pytest.raises(InvalidTokenError, match="wrong token type"):
        decode_access_token(token, SETTINGS)


def test_garbage_token_rejected() -> None:
    with pytest.raises(InvalidTokenError):
        decode_access_token("not-a-jwt", SETTINGS)
