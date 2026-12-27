"""Symmetric encryption helper for per-user BYOK API keys (Fernet / AES-128-CBC + HMAC)."""

from __future__ import annotations

import base64
import hashlib

from cryptography.fernet import Fernet, InvalidToken

from proofloom.core.config import Settings


def _fernet(settings: Settings) -> Fernet:
    secret = settings.auth.jwt_secret.get_secret_value().encode("utf-8")
    digest = hashlib.sha256(b"proofloom-byok-v1:" + secret).digest()
    return Fernet(base64.urlsafe_b64encode(digest))


def encrypt_secret(plaintext: str, settings: Settings) -> str:
    return _fernet(settings).encrypt(plaintext.encode("utf-8")).decode("ascii")


def decrypt_secret(ciphertext: str, settings: Settings) -> str | None:
    try:
        return _fernet(settings).decrypt(ciphertext.encode("ascii")).decode("utf-8")
    except (InvalidToken, ValueError):
        return None


def mask_key(plaintext: str) -> str:
    cleaned = plaintext.strip()
    if len(cleaned) <= 4:
        return "••••"
    return f"••••{cleaned[-4:]}"
