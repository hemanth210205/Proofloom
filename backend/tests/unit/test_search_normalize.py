"""Query normalisation, result validation, deduplication, ranking and merging (pure, no I/O)."""

from __future__ import annotations

import pytest

from proofloom.search.errors import SearchQueryError
from proofloom.search.normalize import (
    MAX_RAW_HITS,
    MAX_SNIPPET_CHARS,
    MAX_TITLE_CHARS,
    clean_text,
    merge_responses,
    normalize_hits,
    normalize_query,
    validate_hit_url,
)
from proofloom.search.types import RawHit, SearchResponse
from proofloom.tools.fetcher import FetchFailureReason
from proofloom.tools.urls import MAX_URL_LENGTH, url_hash
from tests.unit.search_fakes import hits, no_external_dns  # noqa: F401  (fixture)

pytestmark = pytest.mark.usefixtures("no_external_dns")

PORTS = frozenset({80, 443})


def norm(raw: list[RawHit], *, max_results: int = 10, internal: frozenset[str] = frozenset()):
    return normalize_hits(raw, provider="fake", max_results=max_results, allowed_ports=PORTS,
                          internal_hosts=internal)


# ---------------------------------------------------------------- queries


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  solar   panel\tefficiency\n ", "solar panel efficiency"),
        ("!g solar panels", "solar panels"),
        ("solar !!w panels", "solar panels"),
        (":en solar", "solar"),
        (":de-CH solar", "solar"),
        ("\\solar panels", "solar panels"),
        ("C++: a guide", "C++: a guide"),
        ("what is 2+2?", "what is 2+2?"),
        ("\u202Esolar\u2066 panels", "solar panels"),
        ("café", "café"),                      # NFC
        ("so​lar", "solar"),                    # zero-width removed
        ("site:example.org solar", "site:example.org solar"),
    ],
)
def test_query_normalised(raw: str, expected: str) -> None:
    assert normalize_query(raw, max_chars=400) == expected


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        ("", "empty_query"),
        ("   \n\t ", "empty_query"),
        ("!g", "empty_query"),
        ("!g :en \\", "empty_query"),
        ("solar\x00panels", "invalid_query"),
        ("solar\x1bpanels", "invalid_query"),
        ("solar\x85panels", "invalid_query"),
        (None, "invalid_query"),
        (b"solar", "invalid_query"),
        (42, "invalid_query"),
        ("x" * 401, "query_too_long"),
    ],
)
def test_query_rejected(raw: object, reason: str) -> None:
    with pytest.raises(SearchQueryError) as info:
        normalize_query(raw, max_chars=400)
    assert info.value.reason == reason
    assert not info.value.retryable
    assert str(info.value) == reason                 # message never echoes the query


def test_query_length_counted_after_normalisation() -> None:
    assert normalize_query("  " + "x" * 10 + "  ", max_chars=10) == "x" * 10


# ---------------------------------------------------------------- per-hit URL validation


@pytest.mark.parametrize(
    ("url", "reason"),
    [
        (None, "malformed_hit"),
        (123, "malformed_hit"),
        (["https://a.example/"], "malformed_hit"),
        ("", "malformed_hit"),
        ("   ", "malformed_hit"),
        ("https://a.example/x y", "invalid_url"),
        ("https://a.example/\x00", "invalid_url"),
        ("https://a.example/\u202E", "invalid_url"),
        ("https://a.example/" + "a" * MAX_URL_LENGTH, "invalid_url"),
        ("file:///etc/passwd", FetchFailureReason.UNSUPPORTED_SCHEME),
        ("javascript:alert(1)", FetchFailureReason.UNSUPPORTED_SCHEME),
        ("ftp://a.example/", FetchFailureReason.UNSUPPORTED_SCHEME),
        ("//a.example/path", FetchFailureReason.UNSUPPORTED_SCHEME),
        ("/relative/path", FetchFailureReason.UNSUPPORTED_SCHEME),
        ("https://user:pw@a.example/", FetchFailureReason.CREDENTIALS_IN_URL),
        ("https://a.example:8443/", FetchFailureReason.PORT_NOT_ALLOWED),
        ("http://localhost/", FetchFailureReason.BLOCKED_HOST),
        ("http://intranet.local/", FetchFailureReason.BLOCKED_HOST),
        ("http://singlelabel/", FetchFailureReason.BLOCKED_HOST),
        ("http://2130706433/", FetchFailureReason.NONCANONICAL_IP),
        ("http://0x7f.1/", FetchFailureReason.NONCANONICAL_IP),
        ("http://127.0.0.1/", FetchFailureReason.BLOCKED_ADDRESS),
        ("http://10.0.0.5/", FetchFailureReason.BLOCKED_ADDRESS),
        ("http://169.254.169.254/latest/meta-data/", FetchFailureReason.BLOCKED_ADDRESS),
        ("http://[::1]/", FetchFailureReason.BLOCKED_ADDRESS),
        ("http://[::ffff:127.0.0.1]/", FetchFailureReason.BLOCKED_ADDRESS),
        ("https://engine.example/ad", "provider_internal"),
        ("https://www.engine.example/ad", "provider_internal"),
    ],
)
def test_hit_url_rejected(url: object, reason: str) -> None:
    u, got = validate_hit_url(url, allowed_ports=PORTS,
                              internal_hosts=frozenset({"engine.example"}))
    assert u is None
    assert got == str(reason)


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://a.example/p?q=1", "https://a.example/p?q=1"),
        ("  https://a.example/p  ", "https://a.example/p"),
        ("HTTPS://A.Example:443/p#frag", "https://a.example/p"),
        ("https://bücher.example/", "https://xn--bcher-kva.example/"),
        ("https://8.8.8.8/", "https://8.8.8.8/"),            # public literal; fetcher re-checks
        ("https://notengine.example/", "https://notengine.example/"),
    ],
)
def test_hit_url_accepted_in_request_form(url: str, expected: str) -> None:
    u, reason = validate_hit_url(url, allowed_ports=PORTS,
                                 internal_hosts=frozenset({"engine.example"}))
    assert reason == "" and str(u) == expected


def test_ddg_redirect_wrapper_unwrapped_once_and_revalidated() -> None:
    wrapped = "https://duckduckgo.com/l/?uddg=https%3A%2F%2Fa.example%2Fpage%3Fx%3D1&rut=abc"
    u, reason = validate_hit_url(wrapped, allowed_ports=PORTS)
    assert reason == "" and str(u) == "https://a.example/page?x=1"
    to_private = "https://duckduckgo.com/l/?uddg=http%3A%2F%2F127.0.0.1%2F"
    assert validate_hit_url(to_private, allowed_ports=PORTS) == (None, "blocked_address")
    to_file = "https://duckduckgo.com/l/?uddg=file%3A%2F%2F%2Fetc%2Fpasswd"
    assert validate_hit_url(to_file, allowed_ports=PORTS) == (None, "unsupported_scheme")
    double = ("https://duckduckgo.com/l/?uddg="
              "https%3A%2F%2Fduckduckgo.com%2Fl%2F%3Fuddg%3Dhttps%253A%252F%252Fa.example")
    u, reason = validate_hit_url(double, allowed_ports=PORTS,
                                 internal_hosts=frozenset({"duckduckgo.com"}))
    assert (u, reason) == (None, "provider_internal")          # only ONE level is unwrapped
    scheme_relative = "//duckduckgo.com/l/?uddg=https%3A%2F%2Fa.example%2Fdoc&rut=x"
    u, reason = validate_hit_url(scheme_relative, allowed_ports=PORTS)
    assert reason == "" and str(u) == "https://a.example/doc"
    assert validate_hit_url("//evil.example/x", allowed_ports=PORTS) == (
        None, "unsupported_scheme")                    # only the DDG wrapper gets https:
    assert validate_hit_url("//duckduckgo.com/other", allowed_ports=PORTS) == (
        None, "unsupported_scheme")
    ambiguous = "https://duckduckgo.com/l/?uddg=https%3A%2F%2Fa.example&uddg=https%3A%2F%2Fb.example"
    u, reason = validate_hit_url(ambiguous, allowed_ports=PORTS,
                                 internal_hosts=frozenset({"duckduckgo.com"}))
    assert reason == "provider_internal"                       # not unwrapped when ambiguous


# ---------------------------------------------------------------- whole responses


def test_dedup_by_canonical_hash_first_occurrence_wins_and_ranks_are_dense() -> None:
    raw = hits(
        "https://a.example/p?b=2&a=1",
        "http://127.0.0.1/",                         # rejected
        "https://A.example/p?a=1&b=2&utm_source=x",  # canonical duplicate of #1
        "https://a.example/p?a=1&b=2#frag",          # canonical duplicate of #1
        "https://b.example/",
        "https://b.example/",                        # exact duplicate
        "https://c.example/",
    )
    accepted, rejected = norm(raw)
    assert [h.url for h in accepted] == ["https://a.example/p?b=2&a=1", "https://b.example/",
                                         "https://c.example/"]
    assert [h.rank for h in accepted] == [1, 2, 3]
    assert [h.provider_rank for h in accepted] == [1, 5, 7]
    assert [(r.provider_rank, r.reason) for r in rejected] == [
        (2, "blocked_address"), (3, "duplicate"), (4, "duplicate"), (6, "duplicate")]
    assert accepted[0].url_hash == url_hash("https://a.example/p?a=1&b=2")
    assert all(h.provider == "fake" for h in accepted)


def test_max_results_counts_accepted_hits_and_stops_processing() -> None:
    raw = hits("http://10.0.0.1/", "https://a.example/", "https://a.example/",
               "https://b.example/", "https://c.example/", "ftp://late.example/")
    accepted, rejected = norm(raw, max_results=2)
    assert [h.url for h in accepted] == ["https://a.example/", "https://b.example/"]
    assert [r.reason for r in rejected] == ["blocked_address", "duplicate"]   # #5, #6 unseen


def test_malformed_items_and_optional_fields() -> None:
    raw = [
        "https://not-a-rawhit.example/",                               # type: ignore[list-item]
        RawHit(url="https://a.example/", title=None, snippet=7, engine={"x": 1}),
        RawHit(url="https://b.example/", title=["t"], snippet="  s  ", engine="bing news"),
        RawHit(url="https://c.example/", title="  \u202ET\x00itle  ", snippet="", engine="<b>"),
    ]
    accepted, rejected = norm(raw)  # type: ignore[arg-type]
    assert [(r.provider_rank, r.reason) for r in rejected] == [(1, "malformed_hit")]
    a, b, c = accepted
    assert (a.title, a.snippet, a.engine) == (None, None, None)
    assert (b.title, b.snippet, b.engine) == (None, "s", "bing news")
    assert (c.title, c.snippet, c.engine) == ("Title", None, None)


def test_text_caps() -> None:
    raw = [RawHit(url="https://a.example/", title="T" * 5000, snippet="word " * 1000)]
    (hit,), _ = norm(raw)
    assert hit.title is not None and len(hit.title) == MAX_TITLE_CHARS
    assert hit.snippet is not None and len(hit.snippet) <= MAX_SNIPPET_CHARS
    assert clean_text("a  b", 10) == "a b"


def test_rejected_url_kept_only_when_printable() -> None:
    raw = hits("http://127.0.0.1/admin", "https://a.example/\x00", "x" * (MAX_URL_LENGTH + 5))
    _, rejected = norm(raw)
    assert [r.url for r in rejected] == ["http://127.0.0.1/admin", None, None]


def test_raw_input_is_capped() -> None:
    raw = hits(*[f"http://10.0.0.{i % 250}/" for i in range(MAX_RAW_HITS + 50)])
    _, rejected = norm(raw)
    assert len(rejected) == MAX_RAW_HITS


def test_normalisation_is_deterministic() -> None:
    raw = hits("https://b.example/", "https://a.example/?z=1&a=2", "https://b.example/#x",
               "http://[::1]/", "https://c.example/")
    assert norm(list(raw)) == norm(list(raw))


def test_merge_interleaves_by_rank_then_query_and_dedups() -> None:
    first = SearchResponse("q1", "fake", norm(hits("https://a.example/", "https://b.example/",
                                                   "https://c.example/"))[0])
    second = SearchResponse("q2", "fake", norm(hits("https://b.example/", "https://d.example/"))[0])
    merged = merge_responses([first, second], max_results=10)
    assert [h.url for h in merged] == ["https://a.example/", "https://b.example/",
                                       "https://d.example/", "https://c.example/"]
    assert [h.rank for h in merged] == [1, 2, 3, 4]
    assert merge_responses([first, second], max_results=2) == merged[:2]
    assert merge_responses([first, second], max_results=10) == merged
