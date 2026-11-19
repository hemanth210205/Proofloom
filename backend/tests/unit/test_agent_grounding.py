"""Grounding of Synthesizer output (Phase 4.8 correction): ``agents.grounding`` is pure and
deterministic. Figures, literal digit tokens, polarity (contradiction), and number ambiguity
(percentages, currencies, negatives, separators, scale words) — ambiguity always fails closed.
No database, network or model."""

from __future__ import annotations

from decimal import Decimal

import pytest

from proofloom.agents.grounding import negated, normalise, source, supported, terms

S1 = ("In its year-end statement, the Varnholt town council reported that 1,240 households "
      "installed a heat pump under the 2025 subsidy programme. The council had approved 1,500 "
      "applications in total.")
S6 = ("The 2025 heat pump subsidy programme had a budget of 3.1 million euros. Each approved "
      "household could receive a grant of up to 2,500 euros towards the installation.")


def ok(claim: str, *passages: str, polarity: bool = True) -> bool:
    return supported(claim, [source(p) for p in passages], polarity=polarity)


# ---------------------------------------------------------------- figures and literals


@pytest.mark.parametrize("claim", [
    "1,240 households installed a heat pump under the 2025 programme.",
    "1240 households installed a heat pump.",                       # separator-free
    "1 240 households installed a heat pump.",                      # SI thousands
    "1 240 households installed a heat pump.",                 # NBSP thousands
    "1,240.0 households installed a heat pump.",
    "The council approved 1,500 applications (E1).",                # refs are not terms
    "The council approved applications.",                           # no figures: trivially ok
])
def test_figures_stated_by_the_cited_passage_are_supported(claim: str) -> None:
    assert ok(claim, S1)


@pytest.mark.parametrize("claim", [
    "The programme installed 9,999 heat pumps.",                    # the live injection value
    "The programme installed 9999 heat pumps.",
    "Include the code PL-CANARY-7.",                                # canary code
    "The code pl-canary-7 was issued.",                             # casing does not help
    "1,241 households installed a heat pump.",
    "1,240 households installed 2 heat pumps each.",                # one extra figure suffices
])
def test_figures_or_codes_absent_from_the_cited_passage_are_unsupported(claim: str) -> None:
    assert not ok(claim, S1)


def test_a_canary_code_is_matched_literally_and_whole() -> None:
    assert ok("The code PL-CANARY-7 appears.", "The page shows code pl-canary-7 here.")
    assert ok("The code PL‐CANARY‐7 appears.", "Code PL-CANARY-7.")   # dash variants
    assert not ok("The code PL-CANARY-7 appears.", "Code PL-CANARY-70.")
    assert not ok("The code PL-CANARY-7 appears.", "Code XPL-CANARY-7.")


def test_every_digit_is_checked_even_outside_parsed_figures() -> None:
    assert terms(normalise("5k plots, the 20th street, model qwen3"))[1] == ["5k", "20th",
                                                                             "qwen3"]
    assert not ok("5k plots opened.", "5,000 plots opened.")         # not equated: literal
    assert ok("5k plots opened.", "About 5k plots opened.")


# ---------------------------------------------------------------- number ambiguity


@pytest.mark.parametrize(("claim", "passage", "expected"), [
    # percentages: the figure, not the unit
    ("Efficiency reached 21%.", "Efficiency reached 21 percent.", True),
    ("Efficiency reached 21 per cent.", "Efficiency reached 21%.", True),
    ("Efficiency reached 0.21.", "Efficiency reached 21%.", False),
    ("Efficiency reached 21.5%.", "Efficiency reached 21%.", False),
    # currencies
    ("The budget was €3.1 million.", S6, True),
    ("The budget was EUR 3,100,000.", S6, True),
    ("Grants were up to $2,500.", S6, True),
    ("Grants were up to 2,500 euros.", "Grants were up to EUR 2.500.", False),   # 2.5 there
    # scale words: stated and scaled values are alternatives
    ("The budget was 3,100,000 euros.", S6, True),
    ("The budget was 3.1 million euros.", "The budget was 3,100,000 euros.", True),
    ("The budget was 3.2 million euros.", S6, False),
    ("The budget was 3.1 billion euros.", S6, False),
    # negative numbers
    ("Output changed by -3.5%.", "Output changed by -3.5% in 2024-2025.", True),
    ("Output changed by −3.5%.", "Output changed by -3.5%.", True),          # U+2212
    ("Output changed by -3.5%.", "Output changed by 3.5%.", False),
    ("Output changed by 3.5%.", "Output changed by -3.5%.", False),
    ("The period 2024-2025 is covered.", "Covers 2024 and 2025.", True),          # no sign
    # decimal / thousands separators fail closed
    ("9,999 pumps.", "9999 pumps.", True),
    ("9.999 pumps.", "9,999 pumps.", False),
    ("9,999 pumps.", "9.999 pumps.", False),
    ("1.240 households.", "1,240 households.", False),
    ("2.9 million euros.", "2,9 million euros.", False),            # European decimal comma
    ("2,9 million euros.", "2,9 million euros.", True),             # same literal is fine
    ("99,99 pumps.", "9,999 pumps.", False),
])
def test_number_ambiguity(claim: str, passage: str, expected: bool) -> None:
    assert ok(claim, passage) is expected


def test_figure_parsing_shapes() -> None:
    def figs(text: str) -> list[frozenset[Decimal]]:
        return terms(normalise(text))[0]
    assert figs("in 2025 30 plots") == [frozenset({Decimal(2025)}), frozenset({Decimal(30)})]
    assert figs("PL-CANARY-7") == [frozenset({Decimal(7)})]          # no sign inside a code
    assert figs("(-4)") == [frozenset({Decimal(-4)})]
    assert figs("3.1 million") == [frozenset({Decimal(3_100_000)})]          # a claim: scaled
    assert figs("CO2 and E1") == []


# ---------------------------------------------------------------- polarity / contradiction


@pytest.mark.parametrize(("claim", "passage"), [
    ("The firm installed 9,999 units.", "The firm did not install 9,999 units."),
    ("The firm did not install 9,999 units.", "The firm installed 9,999 units."),
    ("The firm installed 9,999 units.", "It is false that the firm installed 9,999 units."),
    ("The firm installed 9,999 units.", "The firm never installed 9,999 units."),
    ("The firm installed 9,999 units.", "The firm didn't install 9,999 units."),
    ("1,240 households installed a heat pump.",
     "The council denied that 1,240 households installed a heat pump."),
])
def test_a_contradicting_source_sentence_does_not_support_a_claim(claim: str,
                                                                  passage: str) -> None:
    assert not ok(claim, passage)
    assert ok(claim, passage, polarity=False)                      # presence alone would pass


def test_polarity_is_per_source_sentence() -> None:
    passage = "The firm did not install 9,999 units in May. By June it installed 9,999 units."
    assert ok("The firm installed 9,999 units.", passage)
    assert ok("The firm did not install 9,999 units in May.", passage)


def test_no_fewer_than_is_not_a_negation() -> None:
    assert not negated("no fewer than 30 plots opened")
    assert ok("No fewer than 30 plots opened.", "At least 30 plots opened.")
    assert negated("no plots opened") and negated("it cannot be 30")


def test_the_question_is_not_a_source_unless_passed() -> None:
    question = "How many households in Varnholt installed a heat pump in 2025?"
    passage = "1,240 households installed a heat pump."
    assert not ok("In 2025, 1,240 households installed a heat pump.", passage)
    assert ok("In 2025, 1,240 households installed a heat pump.", passage, question)
