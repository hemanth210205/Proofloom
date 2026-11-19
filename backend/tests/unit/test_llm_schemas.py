"""Nested JSON Schema coverage (H4) and strict JSON / Pydantic validation (L4).

Grammar support facts come from llama.cpp b11963 (the version Ollama v0.40.14 builds against):
``common/json-schema.cpp`` parses the schema and ``common/json-schema-to-grammar.cpp`` turns it
into a grammar. Whether the installed server accepts a schema is confirmed only by the opt-in
live test; these tests pin down what we send and how output is validated.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

import pytest
from pydantic import BaseModel, Field

from proofloom.llm import ChatMessage, LLMOutputValidationError
from proofloom.llm.ollama import OllamaProvider
from proofloom.llm.service import (
    LLMService,
    StrictJSONError,
    parse_strict_json,
    safe_loc,
    schema_names,
)
from tests.unit.llm_fakes import FakeOllama, ok, settings
from tests.unit.test_llm_service import ScriptedProvider, resp, service

MESSAGES = [ChatMessage("system", "You verify claims."), ChatMessage("user", "Verify.")]


class Stance(StrEnum):
    SUPPORTS = "supports"
    REFUTES = "refutes"


class Source(BaseModel):
    url: str = Field(min_length=8)
    title: str | None = None
    stance: Stance


class Verdict(BaseModel):
    label: Literal["supported", "refuted", "unclear"]
    confidence: float = Field(ge=0, le=1)
    sources: list[Source] = Field(min_length=1)
    note: str | None = None
    tags: list[str] = []


VALID = ('{"label": "supported", "confidence": 0.8, "sources": [{"url": "https://a.example",'
         ' "title": null, "stance": "supports"}], "note": null}')

# Keywords llama.cpp b11963 common/json-schema.cpp interprets for grammar construction.
GRAMMAR_KEYWORDS = {
    "$defs", "$ref", "type", "properties", "required", "additionalProperties", "items",
    "prefixItems", "anyOf", "oneOf", "allOf", "enum", "const", "minItems", "maxItems",
    "minLength", "maxLength", "pattern", "format", "minimum", "maximum", "exclusiveMinimum",
    "exclusiveMaximum",
}
# Annotations it ignores (harmless). Anything outside both sets would be silently unenforced
# by the grammar (Pydantic still validates) and must be a conscious decision.
IGNORED_ANNOTATIONS = {"title", "description", "default", "examples"}


def _keywords(node: Any, found: set[str]) -> set[str]:
    if isinstance(node, dict):
        for key, value in node.items():
            found.add(key)
            if key in ("properties", "$defs") and isinstance(value, dict):
                for sub in value.values():  # property / definition NAMES are not keywords
                    _keywords(sub, found)
            else:
                _keywords(value, found)
    elif isinstance(node, list):
        for value in node:
            _keywords(value, found)
    return found


# ---------------------------------------------------------------- H4: generated schema

def test_nested_schema_uses_defs_refs_optional_enum_and_object_lists() -> None:
    schema = Verdict.model_json_schema()
    assert set(schema["$defs"]) == {"Source", "Stance"}
    props = schema["properties"]
    assert props["label"]["enum"] == ["supported", "refuted", "unclear"]
    assert props["sources"]["items"] == {"$ref": "#/$defs/Source"}
    assert props["sources"]["minItems"] == 1
    assert {"type": "null"} in props["note"]["anyOf"]
    source = schema["$defs"]["Source"]
    assert source["properties"]["stance"] == {"$ref": "#/$defs/Stance"}
    assert schema["$defs"]["Stance"]["enum"] == ["supports", "refutes"]
    assert set(schema["required"]) == {"label", "confidence", "sources"}


def test_nested_schema_only_uses_keywords_the_grammar_converter_understands() -> None:
    used = _keywords(Verdict.model_json_schema(), set())
    assert used <= GRAMMAR_KEYWORDS | IGNORED_ANNOTATIONS, used - GRAMMAR_KEYWORDS


def test_refs_are_same_document_pointers() -> None:
    # b11963 build_ref: only "#/..." references are supported.
    refs: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if "$ref" in node:
                refs.append(node["$ref"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(Verdict.model_json_schema())
    assert refs and all(r.startswith("#/$defs/") for r in refs)


async def test_nested_schema_sent_to_ollama_unchanged_and_output_validated() -> None:
    fake = FakeOllama(chat=ok(VALID))
    svc = LLMService(OllamaProvider(settings(), transport=fake.transport), settings())
    result = await svc.generate_structured(MESSAGES, Verdict)
    assert fake.chat_requests[0]["format"] == Verdict.model_json_schema()
    assert result.value.sources[0].stance is Stance.SUPPORTS
    assert result.value.note is None and result.value.tags == []
    await svc.aclose()


async def test_optional_fields_may_be_omitted() -> None:
    minimal = ('{"label": "unclear", "confidence": 0, "sources": '
               '[{"url": "https://b.example", "stance": "refutes"}]}')
    result = await service(ScriptedProvider([resp(minimal)])).generate_structured(
        MESSAGES, Verdict)
    assert result.value.sources[0].title is None


async def test_nested_violations_report_schema_paths() -> None:
    bad = ('{"label": "maybe", "confidence": 2, "sources": [{"url": "short", '
           '"stance": "neutral"}]}')
    p = ScriptedProvider([resp(bad)] * 3)
    with pytest.raises(LLMOutputValidationError) as info:
        await service(p).generate_structured(MESSAGES, Verdict)
    locs = {e["loc"]: e["msg"] for e in info.value.errors}
    assert locs["label"].startswith("must be one of")
    assert locs["confidence"] == "must be at most 1.0"  # the schema's own bound, as a float
    assert locs["sources.0.url"] == "must be a string of at least 8 characters"
    assert locs["sources.0.stance"].startswith("must be one of")
    correction = p.calls[1]["messages"][-1].content
    assert "sources.0.url must be a string of at least 8 characters" in correction
    assert "neutral" not in correction and "maybe" not in correction


async def test_empty_object_list_violates_min_items() -> None:
    p = ScriptedProvider([resp('{"label": "unclear", "confidence": 0.1, "sources": []}')] * 3)
    with pytest.raises(LLMOutputValidationError) as info:
        await service(p).generate_structured(MESSAGES, Verdict)
    assert {"loc": "sources", "msg": "must contain at least 1 item(s)",
            "type": "too_short"} in info.value.errors


# ---------------------------------------------------------------- L4: strict JSON parsing

@pytest.mark.parametrize("text", [
    '{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}', '{"a": 1e999}', '{"a": -1e999}',
    '{"a": 1, "a": 2}', '{"o": {"k": 1, "k": 1}}', '[{"x": 1, "x": 2}]',
])
def test_strict_parser_rejects_non_finite_numbers_and_duplicate_keys(text: str) -> None:
    with pytest.raises(StrictJSONError) as info:
        parse_strict_json(text)
    assert '"a"' not in str(info.value) and '"k"' not in str(info.value)


def test_strict_parser_accepts_normal_json() -> None:
    assert parse_strict_json('{"a": 1.5, "b": [1, 2], "c": {"d": null}, "e": -0.0}') == {
        "a": 1.5, "b": [1, 2], "c": {"d": None}, "e": -0.0}


class Scored(BaseModel):
    score: float
    count: int
    when: str | None = None


@pytest.mark.parametrize("text", [
    '{"score": NaN, "count": 1}',
    '{"score": Infinity, "count": 1}',
    '{"score": 1, "count": 1, "count": 2}',
])
async def test_non_finite_or_duplicate_output_is_invalid_json_and_retried(text: str) -> None:
    p = ScriptedProvider([resp(text), resp('{"score": 0.5, "count": 1}')])
    result = await service(p).generate_structured(MESSAGES, Scored)
    assert result.failures == ["invalid_json"] and result.value.score == 0.5
    correction = p.calls[1]["messages"][-1].content
    assert "not valid JSON" in correction and "count" in correction  # required fields listed


@pytest.mark.parametrize(("text", "loc", "kind"), [
    ('{"score": 1.0, "count": "5"}', "count", "int_type"),     # no str -> int coercion
    ('{"score": "0.5", "count": 5}', "score", "float_type"),   # no str -> float coercion
    ('{"score": 1.0, "count": 5.0}', "count", "int_type"),     # no float -> int coercion
    ('{"score": 1.0, "count": true}', "count", "int_type"),    # bool is not an int
])
async def test_strict_validation_rejects_lax_coercions(text: str, loc: str, kind: str) -> None:
    p = ScriptedProvider([resp(text)] * 3)
    with pytest.raises(LLMOutputValidationError) as info:
        await service(p).generate_structured(MESSAGES, Scored)
    assert info.value.reason == "schema_validation"
    assert (loc, kind) in {(e["loc"], e["type"]) for e in info.value.errors}


async def test_strict_json_mode_still_accepts_json_native_forms() -> None:
    # Ints for floats, and JSON strings for enums/Literals, are valid in strict JSON mode.
    r1 = await service(ScriptedProvider([resp('{"score": 1, "count": 2}')])).generate_structured(
        MESSAGES, Scored)
    assert r1.value.score == 1.0
    r2 = await service(ScriptedProvider([resp(VALID)])).generate_structured(MESSAGES, Verdict)
    assert r2.value.label == "supported" and r2.value.sources[0].stance is Stance.SUPPORTS


# ---------------------------------------------------------------- location sanitising

def test_schema_names_cover_nested_properties_and_defs() -> None:
    names = schema_names(Verdict.model_json_schema())
    assert {"label", "sources", "url", "stance", "Source", "Stance", "note"} <= names


@pytest.mark.parametrize(("loc", "expected"), [
    (("sources", 0, "url"), "sources.0.url"),
    (("tags", "INVENTED"), "tags.<key>"),
    (("INVENTED-KEY",), "<key>"),
    ((), "(root)"),
])
def test_safe_loc_replaces_names_not_in_schema(loc: tuple, expected: str) -> None:
    assert safe_loc(loc, schema_names(Verdict.model_json_schema())) == expected


class Index(BaseModel):
    by_source: dict[str, int]


async def test_model_generated_dict_keys_are_not_exposed() -> None:
    p = ScriptedProvider([resp('{"by_source": {"PRIVATE-DOC-TITLE": "x"}}')] * 3)
    with pytest.raises(LLMOutputValidationError) as info:
        await service(p).generate_structured(MESSAGES, Index)
    assert info.value.errors == [{"loc": "by_source.<key>", "msg": "must be an integer",
                                  "type": "int_type"}]
    assert all("PRIVATE-DOC-TITLE" not in c["messages"][-1].content for c in p.calls[1:])
