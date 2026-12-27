"""Unit tests for BYOK Fernet encryption and masking."""

from __future__ import annotations

from pydantic import SecretStr

from proofloom.core.byok import decrypt_secret, encrypt_secret, mask_key
from proofloom.core.config import AuthSettings, Settings


def _settings(secret: str = "test-secret-key-for-byok-unit-tests-123456") -> Settings:
    return Settings(auth=AuthSettings(jwt_secret=SecretStr(secret)))


def test_encrypt_decrypt_roundtrip_and_tamper_resistance() -> None:
    s = _settings()
    raw = "AIzaSyTestExampleKey987654"
    ct = encrypt_secret(raw, s)
    assert raw not in ct
    assert decrypt_secret(ct, s) == raw
    assert decrypt_secret(ct, _settings("different-secret-key-1234567890-abcdef")) is None
    assert decrypt_secret("not-a-valid-token", s) is None


def test_mask_key_hides_prefix() -> None:
    assert mask_key("AIzaSyTestExampleKey9876") == "••••9876"
    assert mask_key("abc") == "••••"
