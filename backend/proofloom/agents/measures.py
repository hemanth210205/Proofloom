"""Deterministic measurement extraction and comparability for the Critic's independent
numerical-conflict check (Phase 4.8 correction). Pure: no database, network or model.

    ms = measurements(passage)                 # evidence: period may be inherited
    cms = measurements(claim_text, inherit=False)
    compare(a, b).status in {"conflict", "equal", "not_comparable"}

A MEASUREMENT is one figure in one sentence, with the context a string check can establish:

    value       ``Decimal``, figures parsed with the ``agents.grounding`` number rules
                (thousands separators, sign, ``3.1 million`` → 3100000; ambiguous separators
                such as ``9.999`` or ``2,9`` fail closed)
    unit        exact canonical token next to the figure (``% pp eur usd gbp week day month
                year hour minute kg tonne km kwh mwh gwh kw mw gw``) or ``None``
    stat        statistic words in the figure's clause (average, median, per, total, …)
    stage       stage classes named in the clause: ``intent`` (approved, applications,
                planned, budget, …), ``completion`` (completed, installed, paid, …),
                ``cancelled`` (cancelled, withdrawn, rejected, …). The entity nouns
                ``installation(s)`` / ``household(s)`` are not stages.
    descriptor  crude-stemmed content words: up to 4 after the figure and 2 before it,
                inside the clause, stopping at reporting verbs (reported, counted, …)
    subjects    proper nouns of the figure's OWN sentence (capitalised, not sentence-initial,
                ``'s`` stripped; months and units excluded) — never the rest of the passage
    period      sentence-level years / months / quarters / halves / seasons (``explicit``);
                else ``inherited`` only if every period-bearing sentence of the passage has
                the SAME period set; else ``unresolved``. Claims never inherit.
    entity      the COUNTED noun: stem of the last word of the noun run right after the figure
                (unit skipped; a leading stage participle skipped — "980 completed heat pump
                installations" → ``install``; a stage verb after a noun ends the run —
                "1,240 households installed" → ``household``). Stage NOUNS (applications,
                approvals, registrations, …) are entities. ``None`` when there is no run.

Skipped figures (recorded with a reason, never measured): bare years (1900–2100 without
separator or unit), figures adjacent to ``- /`` (ranges, codes), figures after an
approximation or bound qualifier (about, over, up to, at least, between, …), and figures in a
negated clause (``grounding.negated``).

``compare`` returns ``not_comparable(<reason>)`` unless ALL hold: same unit; equal stat sets;
equal stage sets (both empty allowed; one empty → ``stage_unknown``); descriptor Jaccard ≥ 0.5
with ≥ 2 shared stems; both subject sets non-empty with the smaller ⊆ the larger; both periods
resolved and equal. Values are then ``equal``, ``possibly_rounded`` (equal after rounding both
to the coarser precision: 1,200 vs 1,240) — reported as not comparable — or a ``conflict``.

"Not comparable" and "equal" are NOT evidence of agreement: they only mean no conflict was
detected. The heuristics are lexical and conservative; see docs/agents.md for the limits.

Claim anchoring uses ``claim_match(cm, m)`` (claim measurement vs evidence measurement), never
``compare``. ``context_match`` and ``compare`` are unchanged; ``claim_candidate`` is
``context_match`` plus a FALLBACK for verbose claims, and ``claim_match`` adds the stage-noun
ENTITY VETO:

    fallback  only when ``context_match`` fails on the descriptor alone
              (``different_metric``); ALL of these are then re-checked explicitly: same
              unit; equal stat sets; equal NON-EMPTY stage sets; the evidence entity is named
              by the claim (its descriptor or entity); the evidence CORE (descriptor minus
              stage-verb stems, plus its entity; ≥ 2 stems) ⊆ the claim's stems; subjects
              (both non-empty, smaller ⊆ larger); periods resolved and equal.
    veto      if either side's entity is a stage noun (application, approval, …) the other
              side must name it, else ``different_entity`` ("approved installations" never
              anchors "approved applications" or "approvals"). Restricted to stage nouns:
              no other noun is compared.

The 0.5 Jaccard threshold is unchanged. Ambiguity is decided by the caller over the candidate
set (``claim_candidate``) BEFORE the veto, so a veto never resolves an ambiguous anchor.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Literal

from proofloom.agents.grounding import _NUMBER, negated

_DASHES = str.maketrans({"‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-"})
_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})
_NUM = re.compile(_NUMBER.pattern, re.IGNORECASE)
_SENTENCES = re.compile(r"(?<=[.!?;])\s+|\n+")
_ITEM = re.compile(r"[^\W\d_][\w'-]*|[%€$£]|[,;:()]")

BOUNDARY_PUNCT = frozenset(",;:()")
CLAUSE_WORDS = frozenset({"and", "but", "while", "whereas", "which", "who", "that", "although",
                          "though", "because", "whilst"})
REPORTING = frozenset({"reported", "reports", "counted", "counts", "estimated", "estimates",
                       "found", "finds", "recorded", "records", "stated", "states", "said",
                       "says", "showed", "shows", "noted", "notes", "according", "listed",
                       "lists", "published", "publishes"})
STOPWORDS = frozenset({
    "a", "an", "the", "of", "in", "on", "at", "by", "for", "from", "to", "with", "under", "into",
    "during", "since", "after", "before", "across", "as", "its", "it", "their", "his", "her",
    "this", "these", "those", "there", "was", "were", "is", "are", "be", "been", "being", "has",
    "have", "had", "saw", "did", "do", "does", "also", "only", "than", "then", "so", "such",
    "all", "any", "both", "other", "own", "same", "out", "up", "down", "off", "new", "could",
    "would", "should", "can", "will", "may", "might", "must", "s", "we", "they", "our", "via",
    "through", "towards", "toward", "over", "some", "more", "fewer", "less", "least", "most",
    "about", "around", "per", "each"})
QUALIFIERS = frozenset({"about", "around", "approximately", "roughly", "nearly", "almost",
                        "over", "under", "some", "exceeding", "exceeded", "below", "above",
                        "circa", "ca", "approx", "upwards", "just", "between"})
QUALIFIER_PAIRS = frozenset({("more", "than"), ("fewer", "than"), ("less", "than"),
                             ("at", "least"), ("at", "most"), ("up", "to"), ("as", "many"),
                             ("as", "much"), ("upwards", "of"), ("in", "excess")})
STAT = {"average": "average", "averaged": "average", "mean": "mean", "median": "median",
        "maximum": "maximum", "max": "maximum", "minimum": "minimum", "min": "minimum",
        "per": "per", "each": "per", "total": "total", "totalled": "total", "totaled": "total",
        "share": "share", "rate": "rate", "peak": "maximum"}
_STAGE_WORDS = {
    "intent": "approved approve approves approval approvals applied apply applies application "
              "applications applicant applicants requested request requests planned plan plans "
              "planning proposed proposal proposals targeted target targets budgeted budget "
              "budgets allocated allocation allocations pledged pledge pledges awarded award "
              "awards granted eligible ordered expected projected projection projections "
              "forecast forecasts registered registration registrations",
    "completion": "completed complete completes completion completions installed install "
                  "installs delivered deliver delivers deliveries finished commissioned paid "
                  "spent disbursed built connected operational",
    "cancelled": "cancelled canceled cancellation cancellations withdrawn rejected rejection "
                 "rejections refused failed",
}
STAGE = {w: cls for cls, words in _STAGE_WORDS.items() for w in words.split()}
# Stage words that are nouns: they name WHAT is counted (an entity), so "1,500 applications"
# counts applications. Every other stage word is a verb / participle.
STAGE_NOUNS = frozenset((
    "approval approvals application applications applicant applicants request requests "
    "plan plans proposal proposals target targets budget budgets allocation allocations "
    "pledge pledges award awards projection projections forecast forecasts registration "
    "registrations completion completions deliveries cancellation cancellations rejection "
    "rejections").split())
_STAGE_VERBS = frozenset(STAGE) - STAGE_NOUNS
UNITS = {"%": "%", "percent": "%", "pct": "%", "euro": "eur", "euros": "eur", "eur": "eur",
         "€": "eur", "dollar": "usd", "dollars": "usd", "usd": "usd", "$": "usd",
         "pound": "gbp", "pounds": "gbp", "gbp": "gbp", "£": "gbp",
         "week": "week", "weeks": "week", "day": "day", "days": "day", "month": "month",
         "months": "month", "year": "year", "years": "year", "hour": "hour", "hours": "hour",
         "minute": "minute", "minutes": "minute", "kg": "kg", "kilogram": "kg",
         "kilograms": "kg", "tonne": "tonne", "tonnes": "tonne", "ton": "tonne",
         "tons": "tonne", "km": "km", "kilometre": "km", "kilometres": "km",
         "kilometer": "km", "kilometers": "km", "kwh": "kwh", "mwh": "mwh", "gwh": "gwh",
         "kw": "kw", "mw": "mw", "gw": "gw"}
PREFIX_UNITS = frozenset({"€", "$", "£", "eur", "usd", "gbp"})
MONTHS = {m: m[:3] for m in ("january february march april june july august september "
                             "october november december").split()}
MONTHS.update({"jan": "jan", "feb": "feb", "mar": "mar", "apr": "apr", "jun": "jun",
               "jul": "jul", "aug": "aug", "sep": "sep", "sept": "sep", "oct": "oct",
               "nov": "nov", "dec": "dec"})
SEASONS = frozenset({"spring", "summer", "autumn", "winter"})
_PERIOD_CODE = re.compile(r"^(q[1-4]|h[12])$")
_SUFFIXES = ("ation", "ion", "ing", "ed", "er")

Status = Literal["conflict", "equal", "not_comparable"]
PeriodSource = Literal["explicit", "inherited", "unresolved"]


def _clean(text: str) -> str:
    return unicodedata.normalize("NFKC", text).translate(_DASHES).translate(_QUOTES)


def stem(word: str) -> str:
    """Crude, deterministic suffix stripping: ``installations`` / ``installed`` / ``installs``
    / ``installers`` → ``install``; ``programme(s)`` → ``programm``; ``subsidy`` /
    ``subsidies`` → ``subsidi``. Only used to compare descriptors with each other."""
    w = word.lower()
    for tail in ("'s", "'"):
        if w.endswith(tail):
            w = w[: -len(tail)]
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "i"
    elif w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        w = w[:-1]
    for suffix in _SUFFIXES:
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            w = w[: -len(suffix)]
            break
    if w.endswith("y") and len(w) > 3:
        w = w[:-1] + "i"
    if w.endswith("e") and len(w) > 3:
        w = w[:-1]
    return w


STAGE_VERB_STEMS = frozenset(stem(w) for w in _STAGE_VERBS)
STAGE_NOUN_STEMS = frozenset(stem(w) for w in STAGE_NOUNS)


@dataclass(frozen=True, slots=True)
class Measurement:
    value: Decimal
    unit: str | None
    stat: frozenset[str]
    stage: frozenset[str]
    descriptor: frozenset[str]
    subjects: frozenset[str]
    period: frozenset[str] | None          # None = unresolved
    period_source: PeriodSource
    sentence: int
    entity: str | None = None


@dataclass(frozen=True, slots=True)
class Comparison:
    status: Status
    reason: str | None = None


@dataclass
class Extraction:
    measurements: list[Measurement] = field(default_factory=list)
    skipped: Counter[str] = field(default_factory=Counter)


@dataclass(frozen=True, slots=True)
class _Item:
    kind: Literal["word", "sym", "punct", "num"]
    text: str                      # original text (words keep case)
    start: int
    end: int
    match: re.Match[str] | None = None


def _items(sentence: str) -> list[_Item]:
    nums = list(_NUM.finditer(sentence))
    spans = [(m.start("whole"), m.end()) for m in nums]
    out = [_Item("num", m.group(), s, e, m) for m, (s, e) in zip(nums, spans, strict=True)]
    for t in _ITEM.finditer(sentence):
        if any(s <= t.start() < e for s, e in spans):
            continue                                          # scale word inside a number
        text = t.group()
        kind: Literal["word", "sym", "punct"] = (
            "punct" if text in BOUNDARY_PUNCT else "sym" if text in "%€$£" else "word")
        out.append(_Item(kind, text, t.start(), t.end()))
    return sorted(out, key=lambda i: i.start)


def _value(m: re.Match[str]) -> Decimal | None:
    whole, frac = m["whole"].replace(",", "").replace(" ", ""), m["frac"]
    try:
        value = Decimal(f"{whole}.{frac}" if frac else whole)
    except InvalidOperation:                                   # pragma: no cover
        return None
    if m["sign"]:
        value = -value
    if m["scale"]:
        value *= {"thousand": 1_000, "million": 1_000_000,
                  "billion": 1_000_000_000}[m["scale"].lower()]
    return value.normalize()


def _stated(m: re.Match[str]) -> Decimal | None:
    """The figure as written: sign kept, scale word NOT applied ("3.1 million" → 3.1)."""
    whole, frac = m["whole"].replace(",", "").replace(" ", ""), m["frac"]
    try:
        value = Decimal(f"{whole}.{frac}" if frac else whole)
    except InvalidOperation:                                   # pragma: no cover
        return None
    return (-value if m["sign"] else value).normalize()


@dataclass(frozen=True, slots=True)
class Figure:
    """One number of a text under the SHARED grammar (``grounding._NUMBER`` rules, D7)."""

    value: Decimal                 # signed, scale applied: "3.1 million" → 3100000
    stated: Decimal                # signed, as written: "3.1 million" → 3.1
    unit: str | None               # canonical unit token next to it (``UNITS``), or None


def parse_figures(text: str) -> list[Figure]:
    """Every number of ``text`` with the one number grammar shared by grounding, measurement
    extraction and the conflict checks (D7). Thousands separators are ``,`` and the spaces
    NFKC folds NBSP / narrow NBSP / thin space into; a group must have exactly three digits;
    a leading minus is kept; a scale word (thousand / million / billion) is applied. Ambiguous
    forms FAIL CLOSED and yield no figure: ``2,9`` (European decimal), ``9.999.999``, ``1,24``.
    Unlike ``measurements`` nothing is skipped (years, ranges, qualified or negated figures are
    all returned); the unit is the exact token next to the figure. Never raises."""
    out: list[Figure] = []
    if not isinstance(text, str) or not text:
        return out
    for sentence in _SENTENCES.split(_clean(text)):
        items = _items(sentence)
        for i, it in enumerate(items):
            if it.kind != "num" or it.match is None:
                continue
            value, stated = _value(it.match), _stated(it.match)
            if value is None or stated is None:                 # pragma: no cover
                continue
            unit, _ = _unit_at(items, i)
            out.append(Figure(value, stated, unit))
    return out


def figures(text: str, *, source: bool = True) -> frozenset[Decimal]:
    """The values of ``parse_figures``. A SOURCE (passage, conflict description) also offers the
    stated value of a scaled figure ("3.1 million" → {3.1, 3100000}); a claim or a Limitations
    entry offers only the scaled one, so "3.1 billion" never matches "3.1 million"."""
    out: set[Decimal] = set()
    for f in parse_figures(text):
        out.add(f.value)
        if source:
            out.add(f.stated)
    return frozenset(out)


def figure_units(text: str) -> frozenset[tuple[Decimal, str | None]]:
    """``(value, unit)`` of every figure: ``21%`` → (21, "%"), ``21 households`` → (21, None),
    ``€1,240`` → (1240, "eur")."""
    return frozenset((f.value, f.unit) for f in parse_figures(text))


def _is_year(m: re.Match[str]) -> bool:
    whole = m["whole"]
    return (whole.isdigit() and len(whole) == 4 and not m["frac"] and not m["scale"]
            and not m["sign"] and 1900 <= int(whole) <= 2100)


def _boundary(item: _Item) -> bool:
    return item.kind == "punct" or (item.kind == "word" and item.text.lower() in CLAUSE_WORDS)


def _unit_at(items: list[_Item], i: int) -> tuple[str | None, set[int]]:
    """(canonical unit, indices of the unit tokens) adjacent to the number at ``i``."""
    used: set[int] = set()
    unit = None
    nxt = items[i + 1] if i + 1 < len(items) else None
    if nxt is not None and nxt.kind in ("word", "sym"):
        low = nxt.text.lower()
        after = items[i + 2].text.lower() if i + 2 < len(items) else ""
        if low == "per" and after == "cent":
            unit, used = "%", {i + 1, i + 2}
        elif low == "percentage" and after in ("point", "points"):
            unit, used = "pp", {i + 1, i + 2}
        elif low in UNITS:
            unit, used = UNITS[low], {i + 1}
    prev = items[i - 1] if i > 0 else None
    if unit is None and prev is not None and prev.kind in ("word", "sym") \
            and prev.text.lower() in PREFIX_UNITS and prev.end >= items[i].start - 1:
        unit, used = UNITS[prev.text.lower()], {i - 1}
    return unit, used


def _qualified(items: list[_Item], i: int, clause_start: int) -> bool:
    words = [it.text.lower() for it in items[clause_start:i] if it.kind == "word"]
    if words and words[-1] in QUALIFIERS:
        return True
    if len(words) >= 2 and (words[-2], words[-1]) in QUALIFIER_PAIRS:
        return True
    if "between" in words[-3:]:
        return True
    # the upper bound of "between 900 and 980" sits in the next "clause" (``and`` is a clause
    # boundary), so look across it
    return (i >= 3 and items[i - 1].text.lower() == "and" and items[i - 2].kind == "num"
            and items[i - 3].text.lower() == "between")


def _period_tokens(items: list[_Item]) -> frozenset[str]:
    out: set[str] = set()
    for n, it in enumerate(items):
        low = it.text.lower()
        if it.kind == "num" and it.match is not None and _is_year(it.match):
            out.add(f"y{it.match['whole']}")
        elif it.kind == "word":
            if low in MONTHS and (low != "may" and (len(low) > 3 or it.text[0].isupper())):
                out.add(MONTHS[low])
            elif it.text == "May" and n > 0:
                out.add("may")
            elif low in SEASONS:
                out.add(low)
            elif _PERIOD_CODE.match(low):
                out.add(low)
            elif low == "half" and n > 0 and items[n - 1].text.lower() in ("first", "second"):
                out.add("h1" if items[n - 1].text.lower() == "first" else "h2")
    return frozenset(out)


def _subjects(items: list[_Item]) -> frozenset[str]:
    out: set[str] = set()
    words = [it for it in items if it.kind == "word"]
    for n, it in enumerate(words):
        if n == 0 or not it.text[0].isupper():
            continue
        name = it.text
        for tail in ("'s", "'"):
            if name.endswith(tail):
                name = name[: -len(tail)]
        low = name.lower()
        if not name or low in MONTHS or low in UNITS or low in SEASONS or low in STOPWORDS \
                or _PERIOD_CODE.match(low) or low in CLAUSE_WORDS:
            continue
        out.add(low)
    return frozenset(out)


def _content(it: _Item) -> str | None:
    if it.kind != "word":
        return None
    low = it.text.lower()
    if (low in STOPWORDS or low in QUALIFIERS or low in UNITS or low in MONTHS
            or low in SEASONS or low in STAT or _PERIOD_CODE.match(low) or low in CLAUSE_WORDS
            or it.text[0].isupper() and it.start > 0):
        return None
    return stem(low)


def _sentence_measurements(sentence: str, index: int, inherited: frozenset[str] | None,
                           out: Extraction) -> None:
    items = _items(sentence)
    sentence_period = _period_tokens(items)
    if sentence_period:
        period, source = sentence_period, "explicit"
    elif inherited is not None:
        period, source = inherited, "inherited"
    else:
        period, source = None, "unresolved"
    subjects = _subjects(items)
    for i, it in enumerate(items):
        if it.kind != "num" or it.match is None:
            continue
        m = it.match
        unit, unit_idx = _unit_at(items, i)
        if _is_year(m) and unit is None:
            out.skipped["year"] += 1
            continue
        before = sentence[it.start - 1] if it.start > 0 else ""
        after = sentence[it.end] if it.end < len(sentence) else ""
        if (before in "-/" and before and not m["sign"]) or after in ("-", "/"):
            out.skipped["range_or_code"] += 1
            continue
        lo = i
        while lo > 0 and not _boundary(items[lo - 1]):
            lo -= 1
        hi = i
        while hi + 1 < len(items) and not _boundary(items[hi + 1]):
            hi += 1
        if _qualified(items, i, lo):
            out.skipped["qualified"] += 1
            continue
        clause = items[lo:hi + 1]
        if negated(" ".join(c.text.lower() for c in clause)):
            out.skipped["negated"] += 1
            continue
        value = _value(m)
        if value is None:                                       # pragma: no cover
            out.skipped["unparsable"] += 1
            continue
        words = [c.text.lower() for c in clause if c.kind == "word"]
        stat = frozenset(STAT[w] for n, w in enumerate(words) if w in STAT
                         and not (w == "per" and n + 1 < len(words) and words[n + 1] == "cent"))
        stage = frozenset(STAGE[w] for w in words if w in STAGE)
        run: list[str] = []                                     # the counted noun run
        for j in range(i + 1, hi + 1):
            if j in unit_idx:
                continue
            cur = items[j]
            if cur.kind != "word" or cur.text.lower() in REPORTING:
                break
            if cur.text.lower() in _STAGE_VERBS:
                if run:
                    break                       # "households installed": the verb ends it
                continue                        # "completed installations": participle
            if (s := _content(cur)) is None:
                break
            run.append(s)
        entity = run[-1] if run else None
        desc: list[str] = []
        j = i + 1
        while j <= hi and len(desc) < 4:
            if j not in unit_idx:
                cur = items[j]
                if cur.kind == "word" and cur.text.lower() in REPORTING:
                    break
                if cur.kind != "num" and (s := _content(cur)):
                    desc.append(s)
            j += 1
        back: list[str] = []
        j = i - 1
        while j >= lo and len(back) < 2:
            if j not in unit_idx:
                cur = items[j]
                if cur.kind == "word" and cur.text.lower() in REPORTING:
                    break
                if cur.kind != "num" and (s := _content(cur)):
                    back.append(s)
            j -= 1
        out.measurements.append(Measurement(
            value, unit, stat, stage, frozenset(desc + back), subjects, period, source, index,
            entity))


def measurements(text: str, *, inherit: bool = True) -> Extraction:
    """Every measurable figure of ``text`` (an evidence passage, or a claim with
    ``inherit=False``). Never raises on arbitrary text."""
    out = Extraction()
    if not isinstance(text, str) or not text.strip():
        return out
    sentences = [s for s in (x.strip() for x in _SENTENCES.split(_clean(text))) if s]
    periods = {p for p in (_period_tokens(_items(s)) for s in sentences) if p}
    inherited = next(iter(periods)) if inherit and len(periods) == 1 else None
    for index, sentence in enumerate(sentences):
        _sentence_measurements(sentence, index, inherited, out)
    return out


def context_match(a: Measurement, b: Measurement) -> str | None:
    """None if ``a`` and ``b`` measure the same metric of the same subject in the same period;
    else the first failing reason."""
    if a.unit != b.unit:
        return "different_unit"
    if a.stat != b.stat:
        return "different_stat"
    if bool(a.stage) != bool(b.stage):
        return "stage_unknown"
    if a.stage != b.stage:
        return "different_stage"
    shared = a.descriptor & b.descriptor
    union = a.descriptor | b.descriptor
    if len(shared) < 2 or 2 * len(shared) < len(union):
        return "different_metric"
    if not a.subjects or not b.subjects:
        return "subject_unknown"
    small, large = sorted((a.subjects, b.subjects), key=len)
    if not small <= large:
        return "different_subject"
    if a.period is None or b.period is None:
        return "period_unknown"
    if a.period != b.period:
        return "different_period"
    return None


def _claim_terms(cm: Measurement) -> frozenset[str]:
    return cm.descriptor | ({cm.entity} if cm.entity else frozenset())


def claim_candidate(cm: Measurement, m: Measurement) -> str | None:
    """None if evidence measurement ``m`` is a CANDIDATE for claim measurement ``cm``:
    ``context_match`` holds, or — only when that fails on the descriptor alone — the verbose-
    claim fallback holds with every other rule re-checked explicitly. No entity veto here."""
    reason = context_match(cm, m)
    if reason != "different_metric":
        return reason
    if cm.unit != m.unit:
        return "different_unit"
    if cm.stat != m.stat:
        return "different_stat"
    if not cm.stage or not m.stage:
        return "stage_unknown"
    if cm.stage != m.stage:
        return "different_stage"
    terms = _claim_terms(cm)
    if m.entity is None or m.entity not in terms:
        return "different_metric"
    core = (m.descriptor - STAGE_VERB_STEMS) | {m.entity}
    if len(core) < 2 or not core <= terms:
        return "different_metric"
    if not cm.subjects or not m.subjects:
        return "subject_unknown"
    small, large = sorted((cm.subjects, m.subjects), key=len)
    if not small <= large:
        return "different_subject"
    if cm.period is None or m.period is None:
        return "period_unknown"
    if cm.period != m.period:
        return "different_period"
    return None


def entity_vetoed(cm: Measurement, m: Measurement) -> bool:
    """A stage-noun entity on either side (applications, approvals, …) must be named by the
    other side (its descriptor or entity). Symmetric: both sides use the same term set, so
    ``entity_vetoed(a, b) == entity_vetoed(b, a)``; used for claim anchoring AND for evidence
    pairs (``conflicts.independent_conflicts``). Only stage nouns are checked; other nouns are
    never compared."""
    if m.entity in STAGE_NOUN_STEMS and m.entity not in _claim_terms(cm):
        return True
    evidence_terms = m.descriptor | ({m.entity} if m.entity else frozenset())
    return cm.entity in STAGE_NOUN_STEMS and cm.entity not in evidence_terms


def claim_match(cm: Measurement, m: Measurement) -> str | None:
    """None if ``m`` is aligned with ``cm`` (candidate and not vetoed), else the reason."""
    reason = claim_candidate(cm, m)
    if reason is not None:
        return reason
    return "different_entity" if entity_vetoed(cm, m) else None


def _exponent(value: Decimal) -> int:
    if value == 0:
        return 0
    exp = value.normalize().as_tuple().exponent
    return exp if isinstance(exp, int) else 0


def compare(a: Measurement, b: Measurement) -> Comparison:
    reason = context_match(a, b)
    if reason is not None:
        return Comparison("not_comparable", reason)
    if a.value == b.value:
        return Comparison("equal")
    quantum = Decimal(1).scaleb(max(_exponent(a.value), _exponent(b.value)))
    if a.value.quantize(quantum, ROUND_HALF_UP) == b.value.quantize(quantum, ROUND_HALF_UP):
        return Comparison("not_comparable", "possibly_rounded")
    return Comparison("conflict")
