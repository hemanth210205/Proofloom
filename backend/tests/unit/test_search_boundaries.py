"""Static and runtime guards for the search boundary: providers discover URLs only.

* Import allowlist per module (AST): no other HTTP client, no sockets, no fetcher/transport, and
  ``httpx`` only in the SearXNG adapter. ``ddgs`` is never imported statically.
* The ddgs adapter calls exactly one method on the client: ``text``.
* No module in the package calls a download/extract/crawl style API.
* The provider protocol is implemented by both adapters.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import proofloom.search as search_pkg
from proofloom.core.config import SearchSettings
from proofloom.search.base import SearchProvider
from proofloom.search.ddgs_provider import DdgsProvider
from proofloom.search.searxng import SearxngProvider

PKG = Path(search_pkg.__file__).resolve().parent
MODULES = sorted(PKG.glob("*.py"))

STDLIB_OK = {
    "__future__", "asyncio", "collections", "collections.abc", "concurrent.futures",
    "dataclasses", "hashlib", "importlib", "importlib.metadata", "importlib.util", "ipaddress",
    "json", "logging", "os", "re", "time", "typing",   # os: ddgs_provider reads os.environ only
}
PROJECT_OK = {
    "proofloom.core.config", "proofloom.tools.urls", "proofloom.tools.text",
    "proofloom.tools.net_guard",   # is_public_address only (checked below)
}
HTTPX_ALLOWED_IN = {"searxng.py"}
FORBIDDEN_ROOTS = {"socket", "ssl", "urllib", "http", "requests", "aiohttp", "primp", "curl_cffi",
                   "httpcore", "ddgs", "duckduckgo_search", "trafilatura", "subprocess"}


def _imports(path: Path) -> list[tuple[str, list[str]]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: list[tuple[str, list[str]]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.extend((alias.name, []) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.append((node.module, [a.name for a in node.names]))
    return out


def test_package_has_the_expected_modules() -> None:
    assert {p.name for p in MODULES} == {
        "__init__.py", "base.py", "errors.py", "types.py", "normalize.py", "service.py",
        "factory.py", "searxng.py", "ddgs_provider.py"}


@pytest.mark.parametrize("path", MODULES, ids=lambda p: p.name)
def test_import_allowlist(path: Path) -> None:
    for module, names in _imports(path):
        root = module.split(".")[0]
        assert root not in FORBIDDEN_ROOTS, f"{path.name} imports {module}"
        if module.startswith("proofloom.search"):
            continue
        if module == "httpx":
            assert path.name in HTTPX_ALLOWED_IN, f"{path.name} imports httpx"
            continue
        if module == "proofloom.tools.net_guard":
            assert names == ["is_public_address"], names
            continue
        assert module in STDLIB_OK | PROJECT_OK, f"{path.name} imports {module}"


def test_no_fetcher_or_transport_reference_anywhere() -> None:
    for path in MODULES:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        used = names | attrs
        for banned in ("SafeFetcher", "SafeTransport", "fetch_chain", "urlopen", "getaddrinfo",
                       "create_connection", "extract", "download", "crawl", "images", "news",
                       "videos", "books", "follow_redirects_true"):
            assert banned not in used, f"{path.name} uses {banned}"


def _ddgs_tree() -> ast.Module:
    return ast.parse((PKG / "ddgs_provider.py").read_text(encoding="utf-8"))


def test_ddgs_client_only_pinned_methods_are_called() -> None:
    """On the DDGS client only ``_get_engines`` and ``text`` are ever CALLED, and the client is
    constructed in exactly one place with proxy=None, verify=True."""
    tree = _ddgs_tree()

    def on_client(node: ast.AST) -> bool:
        return ((isinstance(node, ast.Name) and node.id == "client")
                or (isinstance(node, ast.Attribute) and node.attr == "client"
                    and isinstance(node.value, ast.Name) and node.value.id == "hardened"))

    called = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call)
              and isinstance(n.func, ast.Attribute) and on_client(n.func.value)}
    assert called == {"_get_engines", "text"}
    ctors = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and n.func.attr == "ddgs_cls"]
    assert len(ctors) == 1
    kwargs = {k.arg: ast.literal_eval(k.value) if isinstance(k.value, ast.Constant) else "expr"
              for k in ctors[0].keywords}
    assert kwargs == {"proxy": None, "timeout": "expr", "verify": True}


def test_ddgs_hardening_assignments_are_present() -> None:
    tree = _ddgs_tree()
    assigned = {(t.value.id, t.attr, ast.literal_eval(n.value))
                for n in ast.walk(tree) if isinstance(n, ast.Assign)
                for t in n.targets if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name)
                and isinstance(n.value, ast.Constant)}
    assert ("primp_client", "proxy", None) in assigned
    assert ("primp_client", "follow_redirects", False) in assigned


def test_ddgs_import_is_lazy_and_confined() -> None:
    tree = _ddgs_tree()
    loader = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "load_ddgs_binding")
    everywhere = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                  and isinstance(n.func, ast.Attribute) and n.func.attr == "import_module"]
    inside = [n for n in ast.walk(loader) if isinstance(n, ast.Call)
              and isinstance(n.func, ast.Attribute) and n.func.attr == "import_module"]
    assert everywhere == inside                        # only in load_ddgs_binding
    assert sorted(ast.literal_eval(n.args[0]) for n in inside) == ["ddgs.ddgs",
                                                                   "ddgs.http_client"]
    for path in MODULES:
        if path.name != "ddgs_provider.py":
            assert "import_module" not in path.read_text(encoding="utf-8")


def test_searxng_client_is_constructed_locked_down() -> None:
    tree = ast.parse((PKG / "searxng.py").read_text(encoding="utf-8"))
    ctors = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and n.func.attr == "AsyncClient"]
    assert len(ctors) == 1
    kw = {k.arg: k.value for k in ctors[0].keywords}
    assert isinstance(kw["trust_env"], ast.Constant) and kw["trust_env"].value is False
    assert (isinstance(kw["follow_redirects"], ast.Constant)
            and kw["follow_redirects"].value is False)
    streams = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
               and isinstance(n.func, ast.Attribute) and n.func.attr in
               ("get", "post", "stream", "request", "send")
               and isinstance(n.func.value, ast.Attribute) and n.func.value.attr == "_client"]
    assert len(streams) == 1                     # one request site, to self.endpoint
    args = streams[0].args
    assert isinstance(args[1], ast.Attribute) and args[1].attr == "endpoint"


async def test_both_adapters_satisfy_the_protocol() -> None:
    sx = SearxngProvider(SearchSettings(provider="searxng", searxng_url="http://127.0.0.1:8888"),
                         user_agent="ua")
    dd = DdgsProvider(SearchSettings())                # the real, audited package
    assert isinstance(sx, SearchProvider) and isinstance(dd, SearchProvider)
    await sx.aclose()
    await dd.aclose()
