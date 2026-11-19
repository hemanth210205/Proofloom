"""TLS hostname verification uses the URL's hostname while the guard dials the vetted IP literal.

The test certificate (tests/fixtures/tls) is for ``good.test`` with a DNS SAN only — no IP SAN —
so a successful handshake while dialling 127.0.0.1 can only have verified ``good.test``.
"""

from __future__ import annotations

import ssl

import pytest

from proofloom.tools.fetcher import FetchFailure, FetchFailureReason, FetchResult
from proofloom.tools.net_guard import default_ssl_context
from tests.unit.netfixtures import (
    FakeResolver,
    LocalServer,
    SpyBackend,
    ca_context,
    make_fetcher,
    settings_for,
)

RESOLVER = {"good.test": ["127.0.0.1"], "evil.test": ["127.0.0.1"]}


async def _fetch(host: str, *, ctx: ssl.SSLContext | None) -> tuple[object, SpyBackend]:
    async with LocalServer(tls=True) as srv:
        spy = SpyBackend()
        fetcher = make_fetcher(settings_for(srv.port), resolver=FakeResolver(RESOLVER),
                               ssl_context=ctx, inner=spy)
        try:
            return await fetcher.fetch(srv.url(host)), spy
        finally:
            await fetcher.aclose()


async def test_hostname_verified_while_dialling_the_ip() -> None:
    result, spy = await _fetch("good.test", ctx=ca_context())
    assert isinstance(result, FetchResult) and result.status == 200
    assert [host for host, _ in spy.dials] == ["127.0.0.1"]   # dialled the IP literal


async def test_wrong_hostname_same_ip_fails() -> None:
    result, spy = await _fetch("evil.test", ctx=ca_context())
    assert isinstance(result, FetchFailure) and result.reason is FetchFailureReason.TLS_ERROR
    assert [host for host, _ in spy.dials] == ["127.0.0.1"]


async def test_ip_host_fails_without_ip_san() -> None:
    result, _ = await _fetch("127.0.0.1", ctx=ca_context())
    assert isinstance(result, FetchFailure) and result.reason is FetchFailureReason.TLS_ERROR


async def test_production_context_rejects_test_ca() -> None:
    result, _ = await _fetch("good.test", ctx=None)            # certifi roots only
    assert isinstance(result, FetchFailure) and result.reason is FetchFailureReason.TLS_ERROR


def test_default_context_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SSL_CERT_FILE", "C:/nonexistent/evil.pem")
    monkeypatch.setenv("SSL_CERT_DIR", "C:/nonexistent")
    ctx = default_ssl_context()
    assert ctx.check_hostname is True
    assert ctx.verify_mode is ssl.CERT_REQUIRED
    assert ctx.minimum_version >= ssl.TLSVersion.TLSv1_2
    assert len(ctx.get_ca_certs()) > 50                         # certifi roots, env ignored
