"""URL rules: rejection, the request form (what is sent) vs the canonical form (hashing only)."""

from __future__ import annotations

import pytest

from proofloom.tools.urls import (
    UnsafeURLError,
    canonical_url,
    host_header,
    parse_fetchable,
    redact_url,
    request_url,
    url_hash,
)

PORTS = [80, 443]


@pytest.mark.parametrize(("url", "reason"), [
    ("ftp://example.com/x", "unsupported_scheme"),
    ("file:///etc/passwd", "unsupported_scheme"),
    ("javascript:alert(1)", "unsupported_scheme"),
    ("data:text/html,hi", "unsupported_scheme"),
    ("gopher://example.com/", "unsupported_scheme"),
    ("http://user:pw@example.com/", "credentials_in_url"),
    ("http://user@example.com/", "credentials_in_url"),
    ("http:///nohost", "invalid_url"),
    ("http://example.com/" + "a" * 2100, "invalid_url"),
    ("http://[fe80::1%25eth0]/", "invalid_url"),
    ("http://2130706433/", "noncanonical_ip"),
    ("http://0x7f000001/", "noncanonical_ip"),
    ("http://0x7f.1/", "noncanonical_ip"),
    ("http://127.1/", "noncanonical_ip"),
    ("http://017700000001/", "noncanonical_ip"),
    ("http://127.0.0.1./", "noncanonical_ip"),
    ("http://0177.0.0.1/", "invalid_url"),            # rejected by httpx itself
    ("http://１２７.０.０.１/", "invalid_url"),  # fullwidth digits
    ("http://localhost/", "blocked_host"),
    ("http://localhost./", "blocked_host"),
    ("http://x.localhost/", "blocked_host"),
    ("http://printer.local/", "blocked_host"),
    ("http://db.internal/", "blocked_host"),
    ("http://router.home.arpa/", "blocked_host"),
    ("http://intranet/", "blocked_host"),             # single label
    ("http://example.com:8080/", "port_not_allowed"),
    ("https://example.com:22/", "port_not_allowed"),
])
def test_rejected(url: str, reason: str) -> None:
    with pytest.raises(UnsafeURLError) as info:
        parse_fetchable(url, PORTS)
    assert info.value.reason == reason
    assert url not in str(info.value)  # never echoes the URL


@pytest.mark.parametrize("url", [
    "http://127.0.0.1/", "http://[::1]/", "http://[::ffff:127.0.0.1]/", "http://8.8.8.8/",
    "https://example.com/", "http://example.com:80/", "https://bücher.example/",
])
def test_canonical_ip_literals_and_names_pass_url_layer(url: str) -> None:
    parse_fetchable(url, PORTS)  # IP literals are judged at connect time, not here


@pytest.mark.parametrize(("given", "raw_path"), [
    ("http://h.example/a%2Fb", b"/a%2Fb"),
    ("http://h.example/a%2fb", b"/a%2fb"),
    ("http://h.example/p?x=%2F", b"/p?x=%2F"),
    ("http://h.example/p?x=%2f", b"/p?x=%2f"),
    ("http://h.example/p?q=a%20b", b"/p?q=a%20b"),
    ("http://h.example/p?q=a b", b"/p?q=a%20b"),
    ("http://h.example/p?q=a+b", b"/p?q=a+b"),
    ("http://h.example/p?x=a%26b&y=c", b"/p?x=a%26b&y=c"),
    ("http://h.example/p?x=a/b?c", b"/p?x=a/b?c"),
    ("http://h.example/p?x=é", b"/p?x=%C3%A9"),
    ("http://h.example/p?x=%C3%A9", b"/p?x=%C3%A9"),
    ("http://h.example/p?x=%zz", b"/p?x=%zz"),
    ("http://h.example/p?x=%", b"/p?x=%"),
    ("http://h.example/p?", b"/p?"),
    ("http://h.example/p", b"/p"),
    ("http://h.example/p?a=2&a=1", b"/p?a=2&a=1"),
    ("http://h.example/p?a=1&a=2", b"/p?a=1&a=2"),
    ("http://h.example/p?a&b", b"/p?a&b"),
    ("http://h.example/p?a=1&&b", b"/p?a=1&&b"),
    ("http://h.example/p?a=&b=", b"/p?a=&b="),
    ("http://h.example/p?utm_source=x&id=5", b"/p?utm_source=x&id=5"),
    ("http://h.example/A/%7Euser/", b"/A/%7Euser/"),
    ("http://h.example/../a/./b", b"/a/b"),             # httpx removes dot segments
    ("http://h.example/p?x=1#frag", b"/p?x=1"),
])
def test_request_url_preserves_target(given: str, raw_path: bytes) -> None:
    assert request_url(given).raw_path == raw_path


def test_request_url_only_rfc_equivalent_changes() -> None:
    assert str(request_url("HTTP://EXAMPLE.com:80/A?b=1#x")) == "http://example.com/A?b=1"
    assert str(request_url("HTTPS://Ex.COM:443/p")) == "https://ex.com/p"   # explicit default port
    assert request_url("http://bücher.example/").raw_host == b"xn--bcher-kva.example"
    assert request_url("http://h.example:8080/").port == 8080


def test_host_header() -> None:
    assert host_header(request_url("http://Example.com/")) == b"example.com"
    assert host_header(request_url("http://example.com:8080/")) == b"example.com:8080"
    assert host_header(request_url("http://[::1]:8080/")) == b"[::1]:8080"


@pytest.mark.parametrize(("a", "b"), [
    ("http://h.example/p?b=2&a=1", "http://h.example/p?a=1&b=2"),
    ("http://h.example/p?id=5&utm_source=x", "http://h.example/p?id=5"),
    ("http://h.example/p?gclid=1&id=5", "http://h.example/p?id=5"),
    ("http://h.example/a%2fb", "http://h.example/a%2Fb"),
    ("http://h.example/%7Euser", "http://h.example/~user"),
    ("HTTP://H.EXAMPLE:80/x", "http://h.example/x"),
    ("http://h.example", "http://h.example/"),
    ("http://h.example/p#a", "http://h.example/p#b"),
])
def test_canonical_equivalences(a: str, b: str) -> None:
    assert canonical_url(a) == canonical_url(b)
    assert url_hash(a) == url_hash(b)


@pytest.mark.parametrize(("a", "b"), [
    ("http://h.example/p?a=2&a=1", "http://h.example/p?a=1&a=2"),   # duplicate order is kept
    ("http://h.example/p?a=", "http://h.example/p?a"),
    ("http://h.example/p?", "http://h.example/p"),
    ("http://h.example/A", "http://h.example/a"),
    ("http://h.example/p/", "http://h.example/p"),
    ("http://h.example:8080/", "http://h.example/"),
    ("https://h.example/", "http://h.example/"),
])
def test_canonical_distinctions(a: str, b: str) -> None:
    assert url_hash(a) != url_hash(b)


def test_canonical_is_never_the_request_form() -> None:
    url = "http://h.example/p?utm_source=x&b=2&a=1"
    assert request_url(url).raw_path == b"/p?utm_source=x&b=2&a=1"
    assert canonical_url(url) == "http://h.example/p?a=1&b=2"


@pytest.mark.parametrize(("url", "redacted"), [
    ("https://user:pw@secret.example/path/token?key=SECRET#f", "https://secret.example"),
    ("http://example.com:8080/a?b=c", "http://example.com:8080"),
    ("http://[::1]/x", "http://[::1]"),
    ("not a url \x00", "<unparseable-url>"),
])
def test_redact_url(url: str, redacted: str) -> None:
    assert redact_url(url) == redacted


@pytest.mark.parametrize(("location", "expected"), [
    ("/n%2fx?", "http://h.test:81/n%2fx?"),          # empty query kept (httpx would drop it)
    ("?", "http://h.test:81/go?"),
    ("http://o.test/p?", "http://o.test/p?"),
    ("/next?z=1&a=2&a=1", "http://h.test:81/next?z=1&a=2&a=1"),
    ("../c?x=1", "http://h.test:81/c?x=1"),
    ("//o.test/q?a=2&a=1", "http://o.test/q?a=2&a=1"),
    ("/p#frag", "http://h.test:81/p"),
    ("/p?#frag", "http://h.test:81/p?"),
])
def test_resolve_reference(location: str, expected: str) -> None:
    import httpx

    from proofloom.tools.urls import resolve_reference

    assert resolve_reference(httpx.URL("http://h.test:81/go"), location) == expected
