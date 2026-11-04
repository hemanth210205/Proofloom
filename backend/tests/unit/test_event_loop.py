"""Regression: the server must run on a loop psycopg's async mode supports.

uvicorn on Windows defaults to ProactorEventLoop, which psycopg rejects at the first query
("Psycopg cannot use the 'ProactorEventLoop'"). The launcher pins our selector factory.
"""

import asyncio
import sys

import uvicorn

from proofloom.database.session import selector_loop_factory

LOOP_SPEC = "proofloom.database.session:selector_loop_factory"


def test_selector_loop_factory_never_returns_proactor() -> None:
    loop = selector_loop_factory()
    try:
        assert not type(loop).__name__.startswith("Proactor")
        if sys.platform == "win32":
            assert isinstance(loop, asyncio.SelectorEventLoop)
    finally:
        loop.close()


def test_uvicorn_resolves_launcher_loop_spec() -> None:
    config = uvicorn.Config("proofloom.main:app", loop=LOOP_SPEC)
    assert config.get_loop_factory() is selector_loop_factory


def test_launcher_uses_selector_loop(monkeypatch) -> None:  # noqa: ANN001
    import proofloom.__main__ as launcher

    captured: dict[str, object] = {}
    monkeypatch.setattr(launcher.uvicorn, "run", lambda *a, **kw: captured.update(kw))
    monkeypatch.setattr(sys, "argv", ["proofloom"])
    launcher.main()
    assert captured["loop"] == LOOP_SPEC
