"""Evidence and reasoning under the multi-hop protocol, with a scripted model."""

from __future__ import annotations

import json
import time

import pytest
from multihop_helpers import (
    BASE_RENT,
    BASE_RENT_DEFINITION,
    PREMISES_AREA,
    RATE_YEAR_THREE,
    RENT_TABLE,
    extract,
    final,
    load_index,
)
from pydantic import ValidationError
from pydantic_ai.exceptions import ModelHTTPError

from oc_extract.constants import (
    FAILURE_MODE_EVIDENCE_UNVERIFIED,
    NONE_RESULT_AGENT_COMMITTED,
    NONE_RESULT_INVALID_OUTPUT,
    SPAN_LABEL,
)
from oc_extract.evidence import (
    EvidenceClaim,
    ReasoningClaim,
    build_answer_model,
    build_reasoning,
    locate_quote,
    retry_message,
    step_type,
    verify_evidence,
)
from oc_extract.index import DocumentIndex
from oc_extract.layout import LayoutIndex
from oc_extract.models import Column, Document, Evidence, ExtractionStatus

GOOD_EVIDENCE = [
    {"id": "e1", "quote": BASE_RENT_DEFINITION, "role": "definition"},
    {"id": "e2", "quote": RATE_YEAR_THREE, "annotation_id": RENT_TABLE, "role": "schedule"},
    {"quote": PREMISES_AREA},
]
MADE_UP = "The Base Rent for the third Lease Year shall be $431,250 per annum."


async def test_a_completed_record_carries_verified_evidence_and_reasoning():
    index = load_index()
    record, script = await extract(
        index,
        BASE_RENT,
        [
            ("find_definition", {"term": "Base Rent"}),
            ("calculate", {"expression": "12500 * 34.5"}),
            final(
                431250.0,
                GOOD_EVIDENCE,
                [
                    {
                        "statement": "Base Rent is the Rentable Area times the Annual Rate.",
                        "kind": "definition",
                        "evidence": ["e1"],
                    },
                    {
                        "statement": "12,500 square feet at $34.50.",
                        "kind": "computation",
                        "evidence": ["e2", "e3", "e9"],
                        "expression": "12500*34.5",
                        "result": 431250,
                    },
                ],
            ),
        ],
    )
    assert record.status is ExtractionStatus.COMPLETED
    assert record.data == 431250.0 and record.output_type == "float"
    assert record.failure_mode is None and record.usage.requests == 3

    assert [e.id for e in record.evidence] == ["e1", "e2", "e3"]
    assert [e.role for e in record.evidence] == ["definition", "schedule", "value"]
    for entry in record.evidence:
        assert entry.verified and entry.match_type == "exact" and entry.match_quality == 1.0
        assert index.text[entry.char_start : entry.char_end] == entry.quote == entry.matched_text
        # The native location of a plain-text document is a character span.
        assert entry.annotation_type == SPAN_LABEL and entry.page is None
        assert entry.annotation_json == {
            "start": entry.char_start,
            "end": entry.char_end,
            "text": entry.quote,
        }
    assert record.evidence[1].annotation_id == RENT_TABLE
    assert record.evidence[1].annotation_ids[0] == RENT_TABLE
    assert record.evidence[0].annotation_id is None

    definition, computation = record.reasoning
    assert (definition.index, definition.kind, definition.evidence_ids) == (1, "definition", ["e1"])
    assert definition.computation is None
    # The unknown id "e9" is dropped; the expression matches the calculate call.
    assert computation.evidence_ids == ["e2", "e3"]
    assert computation.computation.model_dump() == {
        "expression": "12500*34.5",
        "result": 431250.0,
        "verified": True,
    }
    assert record.steps == []

    # The record is plain JSON and reads back unchanged.
    line = record.model_dump_json()
    assert json.loads(line)["evidence"][0]["verified"] is True
    assert type(record).model_validate_json(line) == record

    # The model is shown the evidence fields before the value.
    properties = list(script.info.output_tools[0].parameters_json_schema["properties"])
    assert properties == ["evidence", "reasoning", "response"]
    assert script.info.output_tools[0].parameters_json_schema["required"] == ["response"]


async def test_an_unverifiable_quote_triggers_one_retry_and_a_corrected_quote_verifies():
    record, script = await extract(
        load_index(),
        BASE_RENT,
        [
            final(431250.0, [{"id": "e1", "quote": MADE_UP}, GOOD_EVIDENCE[1]]),
            final(431250.0, [{"id": "e1", "quote": BASE_RENT_DEFINITION}, GOOD_EVIDENCE[1]]),
        ],
    )
    assert record.status is ExtractionStatus.COMPLETED and record.data == 431250.0
    assert record.usage.requests == 2
    assert [e.verified for e in record.evidence] == [True, True]
    [prompt] = script.retry_prompts()
    assert "could not be found in the document" in prompt
    assert MADE_UP in prompt and RATE_YEAR_THREE not in prompt


async def test_evidence_that_stays_unverifiable_is_recorded_not_fatal():
    record, script = await extract(
        load_index(),
        BASE_RENT,
        [final(431250.0, [{"quote": MADE_UP}, GOOD_EVIDENCE[1]])],
    )
    # One retry (the default), then the answer stands with the quote flagged.
    assert record.status is ExtractionStatus.COMPLETED and record.data == 431250.0
    assert record.usage.requests == 2 and len(script.retry_prompts()) == 1
    unverified, verified = record.evidence
    assert unverified.verified is False and unverified.quote == MADE_UP
    assert unverified.char_start is None and unverified.annotation_json is None
    assert verified.verified is True


@pytest.mark.parametrize(
    "config, requests",
    [
        ({"evidence_retries": 0}, 1),  # retries switched off
        ({"output_retries": 0}, 1),  # no output retry to spend on evidence
        ({"request_limit": 1}, 1),  # the retry would exceed the request budget
        ({"evidence_retries": 2}, 3),
    ],
)
async def test_a_cell_that_completes_without_evidence_checks_still_completes(config, requests):
    record, _ = await extract(
        load_index(), BASE_RENT, [final(431250.0, [{"quote": MADE_UP}])], **config
    )
    assert record.status is ExtractionStatus.COMPLETED and record.data == 431250.0
    assert record.failure_mode is None and record.error is None
    assert record.usage.requests == requests
    assert [e.verified for e in record.evidence] == [False]


async def test_an_answer_committed_before_a_failed_retry_is_kept():
    # A good value with a bad quote, then nothing but mistyped values.
    record, _ = await extract(
        load_index(),
        BASE_RENT,
        [final(431250.0, [{"quote": MADE_UP}]), final("not a number")],
        output_retries=2,
    )
    assert record.status is ExtractionStatus.COMPLETED and record.data == 431250.0
    assert [e.verified for e in record.evidence] == [False]


async def test_an_answer_committed_before_the_provider_fails_is_kept():
    def provider_down(messages):
        raise ModelHTTPError(status_code=529, model_name="scripted", body={"error": "overloaded"})

    record, script = await extract(
        load_index(), BASE_RENT, [final(431250.0, [{"quote": MADE_UP}]), provider_down]
    )
    # The evidence retry is what hit the outage; the answer was already in.
    assert record.status is ExtractionStatus.COMPLETED and record.data == 431250.0
    assert record.failure_mode is None and record.error is None
    assert [e.verified for e in record.evidence] == [False]
    assert len(script.requests) == 2 and record.usage.requests == 1

    # With no answer committed, the same outage fails the cell as it always has.
    record, _ = await extract(load_index(), BASE_RENT, [provider_down])
    assert record.status is ExtractionStatus.FAILED and record.failure_mode == "exception"
    assert "ModelHTTPError" in record.error
    # And require_evidence still has the last word on the kept answer.
    record, _ = await extract(
        load_index(),
        BASE_RENT,
        [final(431250.0, [{"quote": MADE_UP}]), provider_down],
        require_evidence=True,
    )
    assert record.failure_mode == FAILURE_MODE_EVIDENCE_UNVERIFIED


async def test_a_value_of_the_wrong_type_fails_as_before():
    record, _ = await extract(load_index(), BASE_RENT, [final("not a number", GOOD_EVIDENCE)])
    assert record.status is ExtractionStatus.FAILED
    assert record.failure_mode == NONE_RESULT_INVALID_OUTPUT
    assert record.evidence == [] and record.reasoning == []


async def test_malformed_evidence_and_reasoning_are_dropped_not_rejected():
    record, script = await extract(
        load_index(),
        BASE_RENT,
        [
            final(
                431250.0,
                [PREMISES_AREA, 7, {"text": RATE_YEAR_THREE, "id": 2, "role": "SCHEDULE"}, {"quote": "  "}, None],
                "Multiplied the area by the rate.",
            )
        ],
    )
    assert record.status is ExtractionStatus.COMPLETED and record.usage.requests == 1
    assert [(e.id, e.quote, e.role, e.verified) for e in record.evidence] == [
        ("e1", PREMISES_AREA, "value", True),
        ("2", RATE_YEAR_THREE, "schedule", True),
    ]
    [step] = record.reasoning
    assert step.statement == "Multiplied the area by the rate." and step.kind == "lookup"

    record, _ = await extract(
        load_index(),
        BASE_RENT,
        [final(431250.0, {"quote": PREMISES_AREA}, [{"expression": "12500*34.5", "result": "$431,250"}, 3, {}])],
    )
    assert [e.verified for e in record.evidence] == [True]
    [step] = record.reasoning
    assert step.kind == "computation" and step.statement == "Computed 12500*34.5."
    assert step.computation.verified and step.computation.result == 431250

    # Numbers no float can hold, and expressions built to be slow, are dropped
    # or refused; they do not fail the cell or stall it.
    started = time.monotonic()
    record, _ = await extract(
        load_index(),
        BASE_RENT,
        [
            final(
                431250.0,
                [PREMISES_AREA],
                [
                    {"statement": "huge", "expression": "1+1", "result": 10**400},
                    {"statement": "nan", "expression": "2+2", "result": float("nan")},
                    {"statement": "slow", "expression": "round(5, -10000000)", "result": 0},
                    {"statement": "modulo", "expression": "48000 * 5% - 100", "result": 0},
                ],
            )
        ],
    )
    assert record.status is ExtractionStatus.COMPLETED and time.monotonic() - started < 5
    huge, nan, slow, modulo = [step.computation for step in record.reasoning]
    assert (huge.result, huge.verified) == (2, True) and (nan.result, nan.verified) == (4, True)
    assert (slow.verified, modulo.verified) == (False, False)


async def test_require_evidence_fails_a_cell_without_verified_evidence():
    record, script = await extract(
        load_index(),
        BASE_RENT,
        [final(431250.0, [{"quote": MADE_UP}])],
        require_evidence=True,
    )
    assert record.status is ExtractionStatus.FAILED
    assert record.failure_mode == FAILURE_MODE_EVIDENCE_UNVERIFIED
    assert record.data is None and "unverified quotes: e1" in record.error
    assert [e.verified for e in record.evidence] == [False]

    record, script = await extract(
        load_index(), BASE_RENT, [final(431250.0)], require_evidence=True
    )
    assert record.failure_mode == FAILURE_MODE_EVIDENCE_UNVERIFIED
    assert "no evidence given" in record.error
    assert "needs evidence" in script.retry_prompts()[0]

    # Evidence supplied on the retry satisfies it.
    record, _ = await extract(
        load_index(),
        BASE_RENT,
        [final(431250.0), final(431250.0, GOOD_EVIDENCE)],
        require_evidence=True,
    )
    assert record.status is ExtractionStatus.COMPLETED
    assert all(e.verified for e in record.evidence)


async def test_a_null_answer_needs_no_evidence_and_keeps_any_given():
    record, script = await extract(
        load_index(), BASE_RENT, [final(None)], require_evidence=True
    )
    assert record.status is ExtractionStatus.NOT_FOUND
    assert record.failure_mode == NONE_RESULT_AGENT_COMMITTED
    assert record.evidence == [] and script.retry_prompts() == []

    record, _ = await extract(
        load_index(),
        BASE_RENT,
        [final(None, [{"quote": PREMISES_AREA, "role": "condition"}], ["Nothing fixes it."])],
    )
    assert record.status is ExtractionStatus.NOT_FOUND
    assert record.evidence[0].verified and record.reasoning[0].statement == "Nothing fixes it."


async def test_every_calculation_is_recorded_in_the_reasoning():
    record, _ = await extract(
        load_index(),
        BASE_RENT,
        [
            ("calculate", {"expression": "12500 * 34.5"}),
            ("calculate", {"expression": "431250 / 12"}),
            ("calculate", {"expression": "12500 * 34.5"}),
            ("calculate", {"expression": "1 / 0"}),
            final(431250.0, GOOD_EVIDENCE, [{"statement": "Area times rate.", "expression": "12500 * 34.5"}]),
        ],
    )
    mentioned, appended = record.reasoning
    assert mentioned.computation.verified and mentioned.computation.result == 431250.0
    # The calculation the agent did not mention is appended, once.
    assert appended.kind == "computation" and appended.index == 2
    assert appended.statement == "Calculated 431250 / 12 = 35937.5."
    assert appended.computation.model_dump() == {
        "expression": "431250 / 12",
        "result": 35937.5,
        "verified": True,
    }


def test_computations_are_checked_against_the_tool_or_re_evaluated():
    def claim(**fields):
        return ReasoningClaim(statement="s", **fields)

    steps = build_reasoning(
        [
            claim(expression="2 + 2", result=4),  # not run, but right
            claim(expression="2 + 2", result=5),  # not run, and wrong
            claim(expression="0.5 * 49440 * 18"),  # not run, no result claimed
            claim(expression="twelve times three", result=36),  # not arithmetic
            claim(expression="3*3", result=10),  # the tool's result wins
            claim(kind="", evidence=["e1", "e1", "zz"]),
        ],
        ["e1"],
        [("3 * 3", 9)],
    )
    assert [(s.computation.result, s.computation.verified) for s in steps[:5]] == [
        (4, True),
        (5, False),
        (444960.0, True),
        (36, False),
        (9, True),
    ]
    assert steps[5].computation is None and steps[5].evidence_ids == ["e1"]
    assert steps[5].kind == "lookup"
    assert [s.index for s in steps] == [1, 2, 3, 4, 5, 6]


def test_quotes_are_located_exactly_then_normalised_then_fuzzily():
    index = load_index()
    exact = locate_quote(index, PREMISES_AREA)
    assert exact.match_type.value == "exact"
    spaced = locate_quote(index, "1.3  RENTABLE area of the\nPremises.   12,500 rentable square feet.")
    assert spaced.match_type.value == "normalized"
    assert (spaced.char_start, spaced.char_end) == (exact.char_start, exact.char_end)
    # Curly quotes where the document has straight ones: close enough.
    fuzzy = locate_quote(index, BASE_RENT_DEFINITION.replace('"', "“", 1).replace('"', "”", 1))
    assert fuzzy.match_type.value == "fuzzy" and fuzzy.match_quality >= 0.9
    # A paraphrase is not the document's wording.
    assert locate_quote(index, "Base Rent is the area of the premises times the yearly rate.") is None
    assert locate_quote(index, "ab") is None and locate_quote(index, "   ") is None
    assert locate_quote(DocumentIndex(Document(id="empty"), []), PREMISES_AREA) is None


def test_a_very_short_quote_counts_only_inside_the_annotation_it_cites():
    index = load_index()
    cited, uncited, wrong_place = verify_evidence(
        index,
        [
            EvidenceClaim(quote="3 |", annotation_id=RENT_TABLE),
            EvidenceClaim(quote="3 |"),
            EvidenceClaim(quote="3 |", annotation_id="lease-001"),
        ],
    )
    assert cited.verified and index.text[cited.char_start : cited.char_end] == "3 |"
    assert index.most_specific(cited.char_start, cited.char_end) == RENT_TABLE
    # Three characters could be anywhere: not searched for across the document.
    assert not uncited.verified and not wrong_place.verified
    # Reading the table makes it a place to look.
    [read] = verify_evidence(index, [EvidenceClaim(quote="3 |")], [RENT_TABLE])
    assert read.verified


def test_checking_stops_scanning_once_its_time_is_up(monkeypatch):
    index = load_index()
    curly = BASE_RENT_DEFINITION.replace('"', "\u201c", 1).replace('"', "\u201d", 1)
    monkeypatch.setattr("oc_extract.evidence.EVIDENCE_VERIFY_BUDGET_SECONDS", 0.0)
    near_miss, verbatim = verify_evidence(
        index, [EvidenceClaim(quote=curly), EvidenceClaim(quote=PREMISES_AREA)]
    )
    assert near_miss.verified is False and verbatim.verified is True
    # Many annotations read does not mean many scans: only the first few
    # segments, then the document once.
    monkeypatch.setattr("oc_extract.evidence.EVIDENCE_VERIFY_BUDGET_SECONDS", 10.0)
    started = time.monotonic()
    read = [a.id for a in index.annotations]
    [entry] = verify_evidence(index, [EvidenceClaim(quote=curly)], read)
    assert entry.verified and entry.match_type == "fuzzy" and time.monotonic() - started < 5
    # A normalised match inside a cited annotation is still found there.
    last = index.text.rindex("Monthly Base Rent")
    holder = index.most_specific(last, last + 17)
    spaced = locate_quote(index, "monthly  BASE rent", [holder])
    assert spaced.match_type.value == "normalized" and spaced.char_start == last


def test_a_repeated_quote_is_placed_in_the_annotation_the_agent_cited():
    index = load_index()
    first = index.text.index("Monthly Base Rent")
    last = index.text.rindex("Monthly Base Rent")
    holder = index.most_specific(last, last + len("Monthly Base Rent"))
    cited = locate_quote(index, "Monthly Base Rent", [holder])
    assert cited.char_start > first
    assert index.most_specific(cited.char_start, cited.char_end) == holder
    assert locate_quote(index, "Monthly Base Rent").char_start == first
    # An unknown annotation id is ignored rather than trusted.
    [entry] = verify_evidence(index, [EvidenceClaim(quote=PREMISES_AREA, annotation_id="nope")])
    assert entry.verified and entry.annotation_id is None


def test_only_the_first_few_missing_quotes_get_a_fuzzy_search(monkeypatch):
    index = load_index()
    curly = BASE_RENT_DEFINITION.replace('"', "\u201c", 1).replace('"', "\u201d", 1)
    claims = [EvidenceClaim(quote=curly), EvidenceClaim(quote=curly), EvidenceClaim(quote=PREMISES_AREA)]
    monkeypatch.setattr("oc_extract.evidence.MAX_EVIDENCE_FUZZY_LOOKUPS", 1)
    first, second, verbatim = verify_evidence(index, claims)
    assert (first.verified, first.match_type) == (True, "fuzzy")
    assert second.verified is False  # past the budget: verbatim checks only
    assert verbatim.verified is True
    assert locate_quote(index, curly, fuzzy=False) is None


def test_evidence_ids_are_made_unique():
    index = load_index()
    evidence = verify_evidence(
        index,
        [EvidenceClaim(id="e1", quote=PREMISES_AREA), EvidenceClaim(id="e1", quote=RATE_YEAR_THREE), EvidenceClaim(quote=MADE_UP)],
    )
    assert [e.id for e in evidence] == ["e1", "e1'", "e3"]
    message = retry_message([e for e in evidence if not e.verified], missing=False)
    assert f'- e3: "{MADE_UP}"' in message


async def test_evidence_in_a_pdf_carries_token_bounds():
    # A PAWLS-backed index: one page, one token per word.
    words = "The Term is five years from the Effective Date".split()
    tokens = [
        {"x": 50 + 40 * i, "y": 100, "width": 35, "height": 10, "text": word}
        for i, word in enumerate(words)
    ]
    layout = LayoutIndex.from_pawls([{"page": {"width": 612, "height": 792, "index": 0}, "tokens": tokens}])
    index = DocumentIndex(Document(id="pdf", file_type="application/pdf"), [], layout=layout)
    record, _ = await extract(
        index,
        Column(id="c", name="Term", query="How long is the Term?", output_type="str"),
        [final("five years", [{"quote": "five years from the Effective Date"}])],
    )
    [entry] = record.evidence
    assert entry.verified and entry.annotation_type == "TOKEN_LABEL" and entry.page == 0
    page = entry.annotation_json["0"]
    assert [t["tokenIndex"] for t in page["tokensJsons"]] == [3, 4, 5, 6, 7, 8]
    assert page["bounds"]["left"] < 170 < page["bounds"]["right"]
    assert entry.page_sizes == {"0": {"width": 612.0, "height": 792.0}}


def test_the_answer_model_keeps_the_column_type_and_rejects_bad_steps():
    model = build_answer_model(int, Column(id="c", name="n", query="q", output_type="int"))
    assert model(response=5).response == 5
    with pytest.raises(ValidationError):
        model(response="five")
    with pytest.raises(ValueError, match="Unsupported step type"):
        step_type("Decimal")
    with pytest.raises(ValueError, match="primitive or a list"):
        step_type("name: str\nparty: str")
    assert step_type("list[int]") == list[int]
    with pytest.raises(ValueError, match="Step 1 has no question"):
        build_answer_model(
            int, Column(id="c", name="n", query="q", steps=[{"question": " "}])
        )


def test_evidence_model_defaults():
    entry = Evidence(id="e1", quote="q")
    assert (entry.role, entry.verified, entry.annotation_ids) == ("value", False, [])
