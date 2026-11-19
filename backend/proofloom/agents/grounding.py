"""Deterministic grounding of Synthesizer output in its cited evidence (Phase 4.8 correction).
Pure: no database, network or model.

    supported("1,240 households installed a heat pump.", [source(passage)], polarity=True)

A claim is checked TERM BY TERM. Terms are the parts a model can fabricate or copy from an
injected passage and that a string check can verify:

    figure   a number, normalised to ``Decimal``: thousands separators (``,`` and the spaces
             NFKC folds NBSP / narrow NBSP / thin space into) dropped, so ``9,999`` = ``9999``;
             ``980.0`` = ``980``; a leading minus (``-`` or U+2212 at the start, after
             whitespace or ``(``) is kept, so ``-3.5`` ≠ ``3.5`` while ``2024-2025`` and
             ``PL-CANARY-7`` carry no sign; with a scale word (thousand / million / billion) a
             SOURCE offers the stated and the scaled value, a CLAIM only the scaled one
             (``3.1 million`` = ``3,100,000``; ``3.1 billion`` ≠ ``3.1 million``).
             Ambiguous separators FAIL CLOSED: ``9.999`` is 9.999, never 9999, and a European
             ``2,9`` is not a figure at all (it is checked literally, below).
    literal  every other token that contains a digit: codes (``PL-CANARY-7``), ``5k``,
             ``20th``, ``2,9`` — compared literally (NFKC, casefolded, dashes unified), so no
             digit in a claim escapes the check. Task-local refs (``E1``, ``T1-E2``) are
             ignored.

A term is SUPPORTED iff some sentence of the given sources contains it (a figure: any
alternative among that sentence's figures). With ``polarity=True`` that sentence must also
have the same polarity as the claim sentence stating the term, so "did not install 9,999
units" does not support "installed 9,999 units" (nor the reverse). Polarity is a sentence-level
cue (not, n't, no, never, none, neither, nor, cannot, denied, false, incorrect, untrue;
"no fewer/less/more than" is not a negation), not a semantic check.

A claim without figures or digits is trivially supported: wording is not verified. Units are
not compared (``21%`` and ``21 households`` share the figure 21).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

_DASHES = str.maketrans({"‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-"})
_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})
# NFKC already folds NBSP, narrow NBSP and thin space into a plain space.
_NUMBER = re.compile(
    r"(?P<sign>(?<![^\s(\[])[-−])?"
    r"(?<![\w.,])(?P<whole>\d{1,3}(?:[, ]\d{3})+(?!\d)|\d+)(?:\.(?P<frac>\d+))?"
    r"(?![\w]|[.,]\d)"
    r"(?:\s*(?P<scale>thousand|million|billion)\b)?")
_SEPARATORS = str.maketrans("", "", ", ")
_SCALE = {"thousand": Decimal(1_000), "million": Decimal(1_000_000),
          "billion": Decimal(1_000_000_000)}
_TOKEN = re.compile(r"\S+")
_EDGE = "\"'()[]{}<>.,;:!?*"
_REF = re.compile(r"^(?:t\d+-)?e\d+$")
_SENTENCES = re.compile(r"(?<=[.!?;])\s+|\n+")
_NOT_NEGATION = re.compile(r"\bno\s+(?:fewer|less|more)\s+than\b")
_NEGATION = re.compile(r"\b(?:not|no|never|none|neither|nor|cannot|denied|denies|deny|false|"
                       r"incorrect|untrue)\b|n't\b")


def normalise(text: str) -> str:
    return unicodedata.normalize("NFKC", text).translate(_DASHES).translate(_QUOTES).casefold()


def _figure(m: re.Match[str], *, claim: bool) -> frozenset[Decimal] | None:
    """A source offers both the stated and the scaled value of "3.1 million"; a CLAIM with a
    scale word is only its scaled value, so "3.1 billion" never matches "3.1 million"."""
    whole, frac, scale = m["whole"].translate(_SEPARATORS), m["frac"], m["scale"]
    try:
        value = Decimal(f"{whole}.{frac}" if frac else whole)
    except InvalidOperation:                                  # pragma: no cover - regex-bound
        return None
    if m["sign"]:
        value = -value
    if not scale:
        return frozenset({value.normalize()})
    scaled = (value * _SCALE[scale]).normalize()
    return frozenset({scaled} if claim else {value.normalize(), scaled})


def terms(sentence: str, *, claim: bool = True) -> tuple[list[frozenset[Decimal]], list[str]]:
    """(figures as alternative sets, literal digit tokens) of one NORMALISED sentence."""
    figures: list[frozenset[Decimal]] = []
    covered: set[int] = set()
    for m in _NUMBER.finditer(sentence):
        alts = _figure(m, claim=claim)
        if alts is not None:
            figures.append(alts)
            covered.update(range(m.start("whole"), m.end("frac") if m["frac"] else
                                 m.end("whole")))
    literals: list[str] = []
    for t in _TOKEN.finditer(sentence):
        token, start = t.group(), t.start()
        lead = len(token) - len(token.lstrip(_EDGE))
        token = token.strip(_EDGE)
        if not token or _REF.match(token):
            continue
        digits = [start + lead + i for i, ch in enumerate(token) if ch.isdigit()]
        if not digits:
            continue
        if any(ch.isalpha() for ch in token) or not set(digits) <= covered:
            literals.append(token)
    return figures, literals


def negated(sentence: str) -> bool:
    return bool(_NEGATION.search(_NOT_NEGATION.sub(" ", sentence)))


@dataclass(frozen=True, slots=True)
class _Sentence:
    text: str
    negated: bool
    figures: frozenset[Decimal]


@dataclass(frozen=True, slots=True)
class Source:
    """One piece of evidence (or context), split into normalised sentences."""

    sentences: tuple[_Sentence, ...]


def _split(text: str) -> list[str]:
    return [s for s in (x.strip() for x in _SENTENCES.split(normalise(text))) if s]


def source(text: str) -> Source:
    out = []
    for s in _split(text):
        figures, _ = terms(s, claim=False)
        out.append(_Sentence(s, negated(s), frozenset().union(*figures) if figures else
                             frozenset()))
    return Source(tuple(out))


def _has_literal(text: str, literal: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(literal)}(?![\w-])", text) is not None


def supported(claim: str, sources: Iterable[Source], *, polarity: bool) -> bool:
    """Every figure and digit token of ``claim`` occurs in some source sentence (of the same
    polarity as the claim sentence stating it, when ``polarity``)."""
    pool = [s for src in sources for s in src.sentences]
    for sentence in _split(claim):
        neg = negated(sentence)
        candidates = [s for s in pool if not polarity or s.negated == neg]
        figures, literals = terms(sentence)
        for alts in figures:
            if not any(alts & s.figures for s in candidates):
                return False
        for literal in literals:
            if not any(_has_literal(s.text, literal) for s in candidates):
                return False
    return True
