"""Lexical ranking of a task's chunks with Okapi BM25 (Phase 3 Stage 3c).

Tokeniser (matching only; stored text is never changed):

* NFKC + casefold, then ``\\w+`` (Unicode word characters).
* Single-character tokens are dropped unless they are digits; a small English stopword list is
  removed. No stemming.
* Limitation: scripts written without spaces (CJK) produce one token per unbroken run, so BM25 is
  weak for them.

Scoring (standard defaults, not tuned):

    idf(t)   = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))                 (Lucene, never negative)
    score(d) = Σ_t idf(t) · tf(t,d) · (k1 + 1) / (tf(t,d) + k1 · (1 - b + b · |d| / avgdl))
    k1 = 1.2, b = 0.75

Each indexed document is ONE token list (``index_tokens``): the chunk text tokens followed by the
heading-context tokens. ``tf``, ``|d|``, ``avgdl`` and ``df`` are all computed from that same list,
so heading terms count exactly like body terms. A heading is counted once per chunk: when the
chunk itself begins with its heading (``Chunk.heading_in_text``), that heading is not added again
from ``heading_path``.

Raw scores are NOT probabilities and are comparable only within one index (one task).
Results are ordered deterministically by (-score, key). Query terms are de-duplicated and summed
in sorted order, so the same query in any word order gives bit-identical scores.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from proofloom.tools.chunking import Chunk

K1 = 1.2
B = 0.75
RANKING_METHOD = "bm25-v1"

_TOKEN = re.compile(r"\w+")

STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further had
has have having he her here hers herself him himself his how i if in into is it its itself just
me more most my myself no nor not now of off on once only or other our ours ourselves out over
own same she should so some such than that the their theirs them themselves then there these
they this those through to too under until up very was we were what when where which while who
whom why will with would you your yours yourself yourselves also may might must shall via per
""".split())


def tokenize(text: str) -> list[str]:
    folded = unicodedata.normalize("NFKC", text).casefold()
    return [t for t in _TOKEN.findall(folded)
            if (len(t) > 1 or t.isdigit()) and t not in STOPWORDS]


def query_terms(*texts: str | None) -> tuple[str, ...]:
    """De-duplicated, sorted query terms from e.g. the task question and the search query."""
    terms: set[str] = set()
    for text in texts:
        if text:
            terms.update(tokenize(text))
    return tuple(sorted(terms))


def heading_context(chunk: Chunk) -> tuple[str, ...]:
    """Headings that apply to the chunk but are not already part of its text."""
    path = chunk.heading_path
    return path[:-1] if chunk.heading_in_text and path else path


def index_tokens(chunk: Chunk) -> list[str]:
    tokens = tokenize(chunk.text)
    for heading in heading_context(chunk):
        tokens.extend(tokenize(heading))
    return tokens


@dataclass(frozen=True, slots=True)
class Hit:
    key: tuple[int, ...]
    score: float                      # raw BM25, >= 0, not a probability
    matched_terms: tuple[str, ...]


class BM25Index:
    """In-memory BM25 over ``(key, tokens)`` documents. Keys must be unique and orderable."""

    def __init__(self, documents: Iterable[tuple[tuple[int, ...], Sequence[str]]],
                 *, k1: float = K1, b: float = B) -> None:
        self.k1, self.b = k1, b
        self._keys: list[tuple[int, ...]] = []
        self._tf: list[Counter[str]] = []
        self._len: list[int] = []
        self._df: Counter[str] = Counter()
        for key, tokens in documents:
            tf = Counter(tokens)
            self._keys.append(key)
            self._tf.append(tf)
            self._len.append(len(tokens))
            self._df.update(tf.keys())
        if len(set(self._keys)) != len(self._keys):
            raise ValueError("duplicate document key")
        self.n = len(self._keys)
        self.avgdl = sum(self._len) / self.n if self.n else 0.0

    def df(self, term: str) -> int:
        return self._df.get(term, 0)

    def idf(self, term: str) -> float:
        df = self.df(term)
        return math.log(1.0 + (self.n - df + 0.5) / (df + 0.5))

    def doc_length(self, key: tuple[int, ...]) -> int:
        return self._len[self._keys.index(key)]

    def search(self, terms: Iterable[str], *, top_k: int | None = None) -> list[Hit]:
        """Documents with score > 0, ordered by (-score, key)."""
        qs = sorted(set(terms))
        if not qs or not self.n or self.avgdl == 0:
            return []
        idf = {t: self.idf(t) for t in qs if self._df.get(t)}
        hits: list[Hit] = []
        for key, tf, dl in zip(self._keys, self._tf, self._len, strict=True):
            score = 0.0
            matched: list[str] = []
            norm = self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
            for t in qs:
                f = tf.get(t, 0)
                if f:
                    score += idf[t] * f * (self.k1 + 1.0) / (f + norm)
                    matched.append(t)
            if score > 0.0:
                hits.append(Hit(key, score, tuple(matched)))
        hits.sort(key=lambda h: (-h.score, h.key))
        return hits if top_k is None else hits[:top_k]
