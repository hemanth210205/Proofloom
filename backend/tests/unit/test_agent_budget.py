"""Pre-flight context budget (plan v6 §2): exact agreement with LLMService's own accounting,
enum and escaping growth counted, longest-prefix packing, no call when nothing fits."""

from __future__ import annotations

import logging
from typing import Any

import pytest
from pydantic import BaseModel, create_model

from proofloom.agents.budget import (
    measure,
    pack,
    request_tokens,
    require_fit,
    reserve_correction_tokens,
)
from proofloom.agents.prompting import DATA_RULE, evidence_block
from proofloom.agents.refs import ref_literal
from proofloom.llm.errors import LLMContextOverflowError, error_summary
from proofloom.llm.service import MAX_CORRECTION_CHARS, PER_MESSAGE_OVERHEAD_TOKENS
from proofloom.llm.types import ChatMessage
from tests.unit.agents_fakes import llm_service, llm_settings

SYSTEM = "You synthesise findings. " + DATA_RULE


class Answer(BaseModel):
    answer: str


def refs_model(n: int) -> type[BaseModel]:
    return create_model("Findings", refs=(list[ref_literal([f"E{i}" for i in range(1, n + 1)])],
                                          ...))


def messages_with(passages: list[str]) -> list[ChatMessage]:
    blocks = "\n".join(evidence_block(f"E{i}", p) for i, p in enumerate(passages, start=1))
    return [ChatMessage("system", SYSTEM), ChatMessage("user", f"Question: why?\n{blocks}")]


def test_reserve_matches_the_correction_cap() -> None:
    expected = PER_MESSAGE_OVERHEAD_TOKENS + MAX_CORRECTION_CHARS // 3
    assert reserve_correction_tokens(Answer) == expected
    non_ascii = create_model("Ü", größe=(str, ...))
    assert reserve_correction_tokens(non_ascii) == (
        PER_MESSAGE_OVERHEAD_TOKENS + (MAX_CORRECTION_CHARS * 4 + 2) // 3)


async def test_request_tokens_equal_the_services_own_estimate(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="proofloom.llm.service")
    service, _ = llm_service(['{"answer": "ok"}'])
    msgs = messages_with(["Solar panels reached 24 percent efficiency."] * 3)
    await service.generate_structured(msgs, Answer)
    (record,) = [r for r in caplog.records if r.getMessage() == "llm attempt"]
    assert record.estimated_prompt_tokens == request_tokens(msgs, Answer)


def test_dynamic_enum_and_escaping_are_counted() -> None:
    msgs = messages_with(["x"])
    assert request_tokens(msgs, refs_model(50)) > request_tokens(msgs, refs_model(2))
    plain = messages_with(["a b c d"])
    escaped = messages_with(["<<<>>>&&&"])
    assert "&lt;&lt;&lt;&gt;&gt;&gt;&amp;&amp;&amp;" in escaped[1].content
    assert request_tokens(escaped, Answer) > request_tokens(plain, Answer)


@pytest.mark.parametrize("chars", [100, 2_000, 6_000, 8_000, 9_000, 10_000, 12_000, 20_000])
async def test_agreement_with_the_service_decision(chars: int) -> None:
    llm = llm_settings()
    msgs = messages_with(["w" * chars])
    cap = 512
    ours = measure(msgs, Answer, cap=cap, llm=llm)
    service, provider = llm_service(['{"answer": "ok"}'])
    service_refuses = (request_tokens(msgs, Answer) + cap + llm.context_safety_margin_tokens
                       > llm.num_ctx)
    if service_refuses:
        with pytest.raises(LLMContextOverflowError) as info:
            await service.generate_structured(msgs, Answer, max_output_tokens=cap)
        assert info.value.reason == "pre_call_budget" and provider.calls == []
        assert not ours.fits                       # ours is never laxer than the service
    else:
        await service.generate_structured(msgs, Answer, max_output_tokens=cap)
        assert len(provider.calls) == 1
    if ours.fits:                                  # our fit ⇒ the service never refuses
        assert not service_refuses


def test_require_fit_raises_input_too_large_without_any_call() -> None:
    llm = llm_settings()
    msgs = messages_with(["w" * 30_000])
    with pytest.raises(LLMContextOverflowError) as info:
        require_fit(msgs, Answer, cap=512, llm=llm)
    assert error_summary(info.value)["code"] == "input_too_large"
    assert info.value.reason == "pre_call_budget"


def test_pack_keeps_the_longest_fitting_prefix_and_records_drops() -> None:
    llm = llm_settings()
    passages = [f"passage {i} " + "word " * 300 for i in range(1, 11)]

    def build(prefix: Any) -> tuple[list[ChatMessage], type[BaseModel]]:
        return messages_with(list(prefix)), refs_model(max(1, len(prefix)))

    packed = pack(passages, build, cap=768, llm=llm)
    assert 1 <= len(packed.items) < len(passages)
    assert packed.items == tuple(passages[:len(packed.items)])
    assert packed.dropped == tuple(passages[len(packed.items):])
    assert packed.budget.fits
    nxt, nxt_schema = build(passages[:len(packed.items) + 1])
    assert not measure(nxt, nxt_schema, cap=768, llm=llm).fits    # truly the longest
    assert packed.messages[0].content == SYSTEM                    # instructions intact
    again = pack(passages, build, cap=768, llm=llm)                # deterministic
    assert (again.items, again.dropped, again.messages, again.budget) == (
        packed.items, packed.dropped, packed.messages, packed.budget)
    assert again.schema.model_json_schema() == packed.schema.model_json_schema()


def test_pack_never_truncates_and_fails_when_the_first_item_cannot_fit() -> None:
    llm = llm_settings()
    huge = ["w" * 40_000, "small"]

    def build(prefix: Any) -> tuple[list[ChatMessage], type[BaseModel]]:
        return messages_with(list(prefix)), refs_model(max(1, len(prefix)))

    with pytest.raises(LLMContextOverflowError) as info:
        pack(huge, build, cap=512, llm=llm)
    assert info.value.reason == "pre_call_budget"


def test_pack_respects_max_items_and_min_items_zero() -> None:
    llm = llm_settings()
    items = ["a", "b", "c", "d"]

    def build(prefix: Any) -> tuple[list[ChatMessage], type[BaseModel]]:
        return messages_with(list(prefix) or ["(none)"]), Answer

    assert pack(items, build, cap=256, llm=llm, max_items=2).items == ("a", "b")
    assert pack([], build, cap=256, llm=llm, min_items=0).items == ()
    with pytest.raises(LLMContextOverflowError):
        pack([], build, cap=256, llm=llm, min_items=1)


def test_fixed_part_too_large_fails_before_any_call() -> None:
    llm = llm_settings()

    def build(prefix: Any) -> tuple[list[ChatMessage], type[BaseModel]]:
        return [ChatMessage("system", SYSTEM + " " + "rule " * 3_000),
                ChatMessage("user", "q")], Answer

    with pytest.raises(LLMContextOverflowError):
        pack(["a"], build, cap=256, llm=llm)
