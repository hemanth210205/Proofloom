"""Complete pre-flight context budget for one structured LLM request (plan v6 §2, C5).

The check is computed over the EXACT messages the service will send. It uses the service's own
public functions, so packing and ``LLMService`` can never disagree:

    request = estimate_prompt_tokens(with_schema_instruction(messages, schema_json))
    fits   :=  request + reserve_correction + cap + context_safety_margin_tokens <= num_ctx

* ``with_schema_instruction`` embeds the full compact JSON schema, including dynamic ``Literal``
  ref enums, in the system message. That text is counted.
* ``reserve_correction`` makes room for the corrective message the service appends on a retry.
  ``build_correction`` hard-caps that WHOLE message (preamble included) at
  ``MAX_CORRECTION_CHARS``. Its text consists of fixed English templates, schema field names and
  schema values, so for an ASCII-only schema it is at most 1 byte/char; otherwise 4 bytes/char
  is assumed.
* Packing keeps the LONGEST FITTING PREFIX of the candidates (in the caller's deterministic
  order). Candidates are dropped whole and reported, never truncated. Instructions and schema
  are never altered to make a request fit. If not even ``min_items`` fit, the request fails as
  ``LLMContextOverflowError(reason="pre_call_budget")`` (``error_summary`` → ``input_too_large``)
  before any provider call.
* The service re-checks every attempt itself (defence in depth).
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from proofloom.core.config import LLMSettings
from proofloom.llm.errors import LLMContextOverflowError
from proofloom.llm.service import (
    BYTES_PER_TOKEN_ESTIMATE,
    MAX_CORRECTION_CHARS,
    PER_MESSAGE_OVERHEAD_TOKENS,
    estimate_prompt_tokens,
    with_schema_instruction,
)
from proofloom.llm.types import ChatMessage


def schema_json(schema: type[BaseModel]) -> dict[str, Any]:
    return schema.model_json_schema()


def reserve_correction_tokens(schema: type[BaseModel]) -> int:
    compact = json.dumps(schema_json(schema), separators=(",", ":"), ensure_ascii=False)
    bytes_per_char = 1 if compact.isascii() else 4
    return PER_MESSAGE_OVERHEAD_TOKENS + math.ceil(
        MAX_CORRECTION_CHARS * bytes_per_char / BYTES_PER_TOKEN_ESTIMATE)


def request_tokens(messages: Sequence[ChatMessage], schema: type[BaseModel]) -> int:
    """The service's own estimate for the first attempt's final messages."""
    return estimate_prompt_tokens(with_schema_instruction(messages, schema_json(schema)))


@dataclass(frozen=True, slots=True)
class Budget:
    request_tokens: int
    reserve_tokens: int
    output_cap: int
    margin_tokens: int
    num_ctx: int

    @property
    def total(self) -> int:
        return self.request_tokens + self.reserve_tokens + self.output_cap + self.margin_tokens

    @property
    def fits(self) -> bool:
        return self.total <= self.num_ctx

    def as_summary(self) -> dict[str, int]:
        return {"request_tokens": self.request_tokens, "reserve_tokens": self.reserve_tokens,
                "output_cap": self.output_cap, "margin_tokens": self.margin_tokens,
                "num_ctx": self.num_ctx}


def measure(messages: Sequence[ChatMessage], schema: type[BaseModel], *, cap: int,
            llm: LLMSettings) -> Budget:
    return Budget(request_tokens(messages, schema), reserve_correction_tokens(schema), cap,
                  llm.context_safety_margin_tokens, llm.num_ctx)


def require_fit(messages: Sequence[ChatMessage], schema: type[BaseModel], *, cap: int,
                llm: LLMSettings) -> Budget:
    budget = measure(messages, schema, cap=cap, llm=llm)
    if not budget.fits:
        raise LLMContextOverflowError(
            f"Request (~{budget.request_tokens} tokens, heuristic) + correction reserve "
            f"({budget.reserve_tokens}) + output cap ({cap}) + margin exceeds the "
            f"{llm.num_ctx}-token context window", reason="pre_call_budget")
    return budget


@dataclass(frozen=True, slots=True)
class Packed[T]:
    items: tuple[T, ...]
    dropped: tuple[T, ...]
    messages: tuple[ChatMessage, ...]
    schema: type[BaseModel]
    budget: Budget


Build = Callable[[Sequence[Any]], tuple[Sequence[ChatMessage], type[BaseModel]]]


def pack[T](candidates: Sequence[T], build: Callable[[Sequence[T]],
            tuple[Sequence[ChatMessage], type[BaseModel]]], *, cap: int, llm: LLMSettings,
            min_items: int = 1, max_items: int | None = None) -> Packed[T]:
    """Longest fitting prefix of ``candidates``. ``build(prefix)`` must render the COMPLETE
    request (fixed instructions + those candidates) and the matching per-call schema."""
    limit = len(candidates) if max_items is None else min(max_items, len(candidates))
    if limit < min_items:
        raise LLMContextOverflowError("Not enough candidates for a request",
                                      reason="pre_call_budget")
    best: Packed[T] | None = None
    for n in range(min_items, limit + 1):
        messages, schema = build(candidates[:n])
        budget = measure(messages, schema, cap=cap, llm=llm)
        if not budget.fits:
            break                          # growth is monotone: a longer prefix cannot fit
        best = Packed(tuple(candidates[:n]), tuple(candidates[n:]), tuple(messages), schema,
                      budget)
    if best is None:
        messages, schema = build(candidates[:min_items])
        require_fit(messages, schema, cap=cap, llm=llm)   # raises with the real numbers
        raise AssertionError("unreachable")               # pragma: no cover
    return best
