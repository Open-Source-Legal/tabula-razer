"""Scoring, the benchmark adapters, the checked-in multi-hop benchmark and the
``eval`` / ``convert`` commands."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
from conftest import TESTS_DIR
from multihop_helpers import MULTIHOP_BUNDLE, MULTIHOP_DIR, MULTIHOP_GOLD, MULTIHOP_STEPS_BUNDLE
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from oc_extract import BundleSource, EngineConfig, run_extraction
from oc_extract.cli import EXIT_ERROR, EXIT_OK, main
from oc_extract.evals import GoldFile, convert_docmath, convert_legalbench_rag, load_records, score_run
from oc_extract.evals.adapters import AdapterError, write_conversion
from oc_extract.evals.scoring import (
    Prices,
    Tally,
    answers_match,
    format_report,
    merge_spans,
    normalize_answer,
    overlap_length,
    predicted_evidence,
    span_length,
    to_bool,
    to_number,
)
from oc_extract.sources.bundle import Bundle

LEGALBENCH = TESTS_DIR / "fixtures" / "legalbench_rag"
DOCMATH = TESTS_DIR / "fixtures" / "docmath" / "complong_testmini.json"

# ----------------------------------------------------------------------
# Answers
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "predicted, expected, answer_type, extra, correct",
    [
        (431250.0, 431250.0, "number", {}, True),
        ("$431,250.00", 431250.0, "number", {}, True),
        (57421.875, 57421.88, "number", {"tolerance": 0.0005}, True),
        (57000, 57421.88, "number", {"tolerance": 0.0005}, False),
        (2.13, 2.125, "number", {}, False),
        (2.13, 2.125, "number", {"tolerance": 0.01}, True),
        ("about twelve", 12, "number", {}, False),
        (True, 1, "number", {}, False),
        (0.0, 0, "number", {}, True),
        (True, True, "bool", {}, True),
        ("Yes.", True, "bool", {}, True),
        ("no", True, "bool", {}, False),
        ("perhaps", True, "bool", {}, False),
        (" March 14, 2029. ", "March 14, 2029", "string", {}, True),
        ("2029-03-14", "March 14, 2029", "string", {"aliases": ["2029-03-14"]}, True),
        ("March 15, 2029", "March 14, 2029", "string", {}, False),
        (["Globex LLC", "acme corp"], ["Acme Corp", "Globex LLC"], "list", {}, True),
        (["Acme Corp"], ["Acme Corp", "Globex LLC"], "list", {}, False),
        ("Acme Corp", ["Acme Corp"], "list", {}, True),
        (None, "anything", "string", {}, False),
        ("anything", None, "string", {}, False),
    ],
)
def test_answers_match_by_type(predicted, expected, answer_type, extra, correct):
    assert answers_match(predicted, expected, answer_type, **extra) is correct


def test_span_answers_match_when_drawn_from_the_gold_passage():
    gold = ["This Agreement shall be governed by the laws of the State of Ohio, without regard to conflicts rules."]
    assert answers_match(gold[0], gold, "span")
    assert answers_match("Section 3. " + gold[0] + " (emphasis added)", gold, "span")
    assert answers_match("the laws of the State of Ohio", gold, "span")  # inside the passage
    # Fragments of it are not: part of a word, or a word or two.
    assert not answers_match("verned by the la", gold, "span")
    assert not answers_match("Ohio", gold, "span") and not answers_match("the State", gold, "span")
    # A section that holds the clause is an answer; the clause buried in
    # everything else the document says is not.
    assert answers_match("Section 12. Miscellaneous. " * 20 + gold[0], gold, "span")
    assert not answers_match("Recitals. " * 200 + gold[0], gold, "span")
    assert not answers_match("...", gold, "span") and not answers_match(gold[0], ["..."], "span")
    assert answers_match("shall be governed by laws of the State of Ohio without regard", gold, "span")  # F1
    assert not answers_match("The laws of the State of New York govern.", gold, "span")
    assert not answers_match("of", gold, "span")
    assert not answers_match("", gold, "span") and not answers_match("Ohio", [], "span")
    # Several gold passages: one of them, or all of them together.
    two = ["Neither party may assign this Agreement.", "Any attempted assignment shall be void."]
    assert answers_match(two[1], two, "span")
    assert answers_match({"clause": " ".join(two)}, two, "span")


def test_answer_helpers():
    assert to_number("USD 1,250.50 per month") == 1250.5 and to_number("-3e2") == -300.0
    assert to_number(".5") == 0.5 and to_number("(1,250)") == -1250.0 and to_number("(0)") == 0.0
    assert to_number("Section 5 (2 years)") == 5.0
    assert to_number([1]) is None and to_number(False) is None
    assert to_bool("Y") is True and to_bool("N.") is False and to_bool(3) is None
    assert normalize_answer("  The  State\nof Ohio. ") == "the state of ohio"
    tally = Tally()
    assert tally.accuracy is None
    tally.add(True), tally.add(False)
    assert tally.accuracy == 0.5


# ----------------------------------------------------------------------
# Evidence
# ----------------------------------------------------------------------


def test_span_arithmetic():
    assert merge_spans([(10, 20), (0, 5), (15, 30), (5, 5), (40, 30)]) == [(0, 5), (10, 30)]
    assert span_length([(0, 5), (10, 30)]) == 25
    assert overlap_length([(0, 5), (10, 30)], [(3, 12), (25, 100)]) == 2 + 2 + 5
    assert overlap_length([], [(0, 5)]) == 0


def test_predicted_evidence_prefers_verified_evidence_over_grounding():
    record = {
        "evidence": [
            {"verified": True, "char_start": 10, "char_end": 20},
            {"verified": True, "char_start": 15, "char_end": 30},
            {"verified": False, "char_start": 50, "char_end": 60},
            {"verified": True, "char_start": None, "char_end": None},
            "junk",
        ],
        "grounding": [{"char_start": 100, "char_end": 110}],
    }
    assert predicted_evidence(record) == ([(10, 30)], "evidence")
    assert predicted_evidence(record, "grounding") == ([(100, 110)], "grounding")
    assert predicted_evidence(record, "union") == ([(10, 30), (100, 110)], "union")
    assert predicted_evidence(record, "evidence") == ([(10, 30)], "evidence")
    # A record from an earlier version, or under the legacy protocol.
    assert predicted_evidence({"grounding": record["grounding"]}) == ([(100, 110)], "grounding")
    assert predicted_evidence({"evidence": [], "grounding": []}) == ([], "none")
    assert predicted_evidence(None) == ([], "none")


# ----------------------------------------------------------------------
# Scoring a run
# ----------------------------------------------------------------------


def gold_file() -> GoldFile:
    return GoldFile.model_validate(
        {
            "name": "toy",
            "items": [
                {
                    "id": "rent",
                    "document_id": "d1",
                    "column_id": "rent",
                    "answer": 431250.0,
                    "answer_type": "number",
                    "evidence": [{"start": 100, "end": 200}, {"start": 300, "end": 400}],
                    "steps": [
                        {"question": "rate?", "output_type": "float", "answer": 34.5},
                        {"question": "schedule?", "output_type": "str", "answer": "Schedule 1"},
                    ],
                },
                {
                    "id": "law",
                    "document_id": "d1",
                    "column_id": "law",
                    "answer": "Ohio",
                    "answer_type": "string",
                    "evidence": [{"start": 500, "end": 600}],
                },
                {"id": "parking", "document_id": "d1", "column_id": "parking", "answer": None, "answer_type": "null"},
                {"id": "assign", "document_id": "d1", "column_id": "assign", "answer": True, "answer_type": "bool", "evidence": [{"start": 700, "end": 800}]},
                {"id": "term", "document_id": "d2", "column_id": "term", "answer": 5, "answer_type": "number", "evidence": [{"start": 0, "end": 50}]},
                {"id": "fee", "document_id": "d2", "column_id": "fee", "answer": None, "answer_type": "null"},
            ],
        }
    )


def record(column_id: str, status: str, data: Any = None, document_id: str = "d1", **extra: Any) -> dict[str, Any]:
    return {
        "document_id": document_id,
        "column_id": column_id,
        "status": status,
        "data": data,
        "usage": {"requests": 2, "input_tokens": 1000, "output_tokens": 100},
        **extra,
    }


def records() -> dict[tuple[str, str], dict[str, Any]]:
    rows = [
        record(
            "rent",
            "completed",
            431250.0,
            evidence=[
                {"verified": True, "char_start": 100, "char_end": 200},
                {"verified": True, "char_start": 350, "char_end": 450},
            ],
            steps=[{"value": 34.5}, {"value": "Schedule 2"}],
            usage={"requests": 3, "input_tokens": 10_000, "output_tokens": 500, "cache_read_tokens": 6_000, "cache_write_tokens": 2_000},
        ),
        record("law", "completed", "Texas", grounding=[{"char_start": 900, "char_end": 950}]),
        record("parking", "not_found", failure_mode="agent_committed_none"),
        record("assign", "not_found", failure_mode="agent_committed_none"),
        record("term", "failed", document_id="d2", failure_mode="usage_limit_exceeded"),
        record("fee", "completed", 75.0, document_id="d2"),
        record("extra", "completed", "ignored"),
    ]
    return {(row["document_id"], row["column_id"]): row for row in rows}


def test_score_run_reports_accuracy_evidence_abstention_and_usage():
    report = score_run(
        gold_file(),
        records(),
        prices=Prices(input=2.0, output=10.0, cache_read=0.1, cache_write=2.5),
    )
    assert report.items == 6
    assert report.statuses == {"completed": 3, "not_found": 2, "failed": 1}
    assert report.failure_modes == {"usage_limit_exceeded": 1}
    # rent and parking are right; law, assign, term and fee are wrong.
    assert (report.answer_accuracy.correct, report.answer_accuracy.total) == (2, 6)
    by_type = {name: (t.correct, t.total) for name, t in report.answer_accuracy_by_type.items()}
    assert by_type == {"number": (1, 2), "string": (0, 1), "null": (1, 2), "bool": (0, 1)}

    evidence = report.evidence
    # Four questions have gold evidence. rent: 150 of 200 predicted characters
    # are gold, covering 150 of 200 gold characters; the other three overlap nothing.
    assert evidence.scored_items == 4
    assert evidence.precision_macro == pytest.approx(0.75 / 4)
    assert evidence.recall_macro == pytest.approx(0.75 / 4)
    assert (evidence.predicted_chars, evidence.gold_chars, evidence.overlap_chars) == (250, 450, 150)
    assert evidence.precision_micro == pytest.approx(150 / 250)
    assert evidence.recall_micro == pytest.approx(150 / 450)
    assert evidence.sources == {"evidence": 1, "grounding": 1, "none": 2}

    abstention = report.abstention
    # Right to answer: rent, law. Right to decline: parking. Wrong: assign
    # (declined), term (failed), fee (answered an unanswerable question).
    assert (abstention.correct, abstention.total, abstention.accuracy) == (3, 6, 0.5)
    assert (abstention.gold_absent, abstention.predicted_absent) == (2, 2)
    assert (abstention.correct_abstentions, abstention.wrong_abstentions, abstention.missed_abstentions) == (1, 1, 1)

    assert (report.steps.correct, report.steps.total) == (1, 2)
    usage = report.usage
    assert (usage.cells, usage.requests) == (6, 13)
    assert (usage.input_tokens, usage.output_tokens) == (15_000, 1_000)
    assert (usage.cache_read_tokens, usage.cache_write_tokens) == (6_000, 2_000)
    assert usage.mean_requests == pytest.approx(13 / 6)
    # 7,000 plain input, 6,000 cache reads, 2,000 cache writes, 1,000 output.
    assert usage.estimated_cost == pytest.approx((7000 * 2 + 6000 * 0.1 + 2000 * 2.5 + 1000 * 10) / 1e6, abs=1e-4)

    rent = report.per_item[0]
    assert (rent.correct, rent.evidence_precision, rent.evidence_recall) == (True, 0.75, 0.75)
    assert (rent.steps_correct, rent.steps_total, rent.requests) == (1, 2, 3)

    text = format_report(report)
    assert "answer accuracy: 33.3% (2/6)" in text
    assert "precision 18.8% / recall 18.8% per question" in text
    assert "abstention accuracy: 50.0% (3/6); 1/2 unanswerable question(s) declined" in text
    assert "declared-hop accuracy: 50.0% (1/2)" in text
    assert "failure modes: usage_limit_exceeded=1" in text
    assert "estimated cost: $0.03" in text
    data = report.to_json()
    assert data["answer_accuracy"]["accuracy"] == pytest.approx(1 / 3)
    assert data["answer_accuracy_by_type"]["null"]["accuracy"] == 0.5
    json.dumps(data)


def test_missing_records_count_against_the_run_and_sources_can_be_forced():
    gold = gold_file()
    report = score_run(gold, {})
    assert report.statuses == {"missing": 6}
    assert report.answer_accuracy.correct == 0 and report.usage.cells == 0
    assert report.evidence.precision_macro == 0.0 and report.evidence.precision_micro == 0.0
    assert report.usage.estimated_cost is None
    assert "usage over 0 cell(s)" in format_report(report)

    grounding_only = score_run(gold, records(), evidence_source="grounding")
    # The failed cell offers no evidence, whatever source is asked for.
    assert grounding_only.evidence.sources == {"grounding": 3, "none": 1}
    assert grounding_only.evidence.overlap_chars == 0
    # A completed record whose data is null also counts as declining.
    declined = {("d1", "parking"): record("parking", "completed", None)}
    assert score_run(gold, declined).abstention.correct_abstentions == 1
    assert score_run(GoldFile(), {}).abstention.accuracy is None
    # Prices without cache prices bill cached tokens as plain input.
    assert Prices(input=2.0, output=10.0).cost({"input_tokens": 1_000_000, "cache_read_tokens": 400_000}) == 2.0


def test_a_failed_cell_earns_nothing_and_a_null_hop_can_be_right():
    gold = GoldFile.model_validate(
        {
            "items": [
                {
                    "id": "rent",
                    "document_id": "d1",
                    "column_id": "rent",
                    "answer": 5.0,
                    "answer_type": "number",
                    "evidence": [{"start": 0, "end": 100}],
                    "steps": [
                        {"question": "rate?", "output_type": "float", "answer": 2.5},
                        {"question": "discount?", "output_type": "float", "answer": None},
                    ],
                }
            ]
        }
    )
    gathered = {
        "evidence": [{"verified": True, "char_start": 0, "char_end": 100}],
        "grounding": [{"char_start": 0, "char_end": 100}],
        "steps": [{"value": 2.5}, {"value": None}],
    }
    completed = score_run(gold, {("d1", "rent"): record("rent", "completed", 5.0, **gathered)})
    assert completed.evidence.recall_macro == 1.0
    # The hop with no answer in the document is right when the record has none.
    assert (completed.steps.correct, completed.steps.total) == (2, 2)
    answered = {**gathered, "steps": [{"value": 2.5}, {"value": 0.1}]}
    assert score_run(gold, {("d1", "rent"): record("rent", "completed", 5.0, **answered)}).steps.correct == 1
    # The same evidence and steps on a failed cell count for nothing.
    for source in ("auto", "evidence", "grounding", "union"):
        failed = score_run(
            gold, {("d1", "rent"): record("rent", "failed", **gathered)}, evidence_source=source
        )
        assert failed.evidence.recall_macro == 0.0 and failed.evidence.sources == {"none": 1}
        assert (failed.steps.correct, failed.steps.total) == (0, 2)
    assert score_run(gold, {("d1", "rent"): record("rent", "completed", 5.0)}).steps.correct == 0


def test_load_records_reads_recursively_and_keeps_the_latest_line(tmp_path):
    (tmp_path / "ex-a").mkdir()
    (tmp_path / "ex-a" / "rent.jsonl").write_text(
        json.dumps(record("rent", "failed"))
        + "\n\nnot json\n"
        + json.dumps({"no": "ids"})
        + "\n"
        + json.dumps(record("rent", "completed", 1.0))
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / "law.jsonl").write_text(json.dumps(record("law", "completed", "Ohio")) + "\n", encoding="utf-8")
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    loaded = load_records(tmp_path)
    assert set(loaded) == {("d1", "rent"), ("d1", "law")}
    assert loaded[("d1", "rent")]["status"] == "completed"
    with pytest.raises(ValueError, match="is not a directory"):
        load_records(tmp_path / "missing")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="No .jsonl files"):
        load_records(tmp_path / "empty")


def test_gold_files_are_validated(tmp_path):
    gold = GoldFile.from_path(MULTIHOP_GOLD)
    assert gold.items[0].expects_answer
    path = tmp_path / "gold.json"
    path.write_text('{"items": [{"id": "x", "document_id": "d", "column_id": "c", "answer_type": "guess"}]}')
    with pytest.raises(ValueError, match="Cannot load gold file"):
        GoldFile.from_path(path)
    with pytest.raises(ValueError, match="Cannot load gold file"):
        GoldFile.from_path(tmp_path / "missing.json")


# ----------------------------------------------------------------------
# The checked-in multi-hop benchmark
# ----------------------------------------------------------------------


def load_builder():
    spec = importlib.util.spec_from_file_location("multihop_build", MULTIHOP_DIR / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_multi_hop_benchmark_is_what_its_sources_build():
    bundle, steps_bundle, gold = load_builder().build()
    assert json.loads(MULTIHOP_BUNDLE.read_text(encoding="utf-8")) == bundle
    assert json.loads(MULTIHOP_STEPS_BUNDLE.read_text(encoding="utf-8")) == steps_bundle
    assert json.loads(MULTIHOP_GOLD.read_text(encoding="utf-8")) == gold


def test_the_multi_hop_benchmark_has_gold_answers_and_evidence():
    bundle = Bundle.model_validate_json(MULTIHOP_BUNDLE.read_text(encoding="utf-8"))
    gold = GoldFile.from_path(MULTIHOP_GOLD)
    texts = {document.id: document.text for document in bundle.documents}
    columns = {column.id: column for fieldset in bundle.fieldsets for column in fieldset.columns}
    extract_documents = {e.fieldset_id: e.document_ids for e in bundle.extracts}
    assert len(bundle.documents) == 3 and len(gold.items) == len(columns) == 23

    answerable = [item for item in gold.items if item.expects_answer]
    assert len(answerable) >= 10 and len(gold.items) - len(answerable) == 3
    kinds_needed = {"definition", "schedule"}
    for item in gold.items:
        assert item.column_id in columns and item.document_id in texts
        fieldset = next(f for f in bundle.fieldsets if item.column_id in {c.id for c in f.columns})
        assert extract_documents[fieldset.id] == [item.document_id]
        for evidence in item.evidence:
            assert texts[item.document_id][evidence.start : evidence.end] == evidence.text
        if item.expects_answer:
            # A definition, then a schedule or clause it points at.
            assert len(item.evidence) >= 2
            assert {e.role for e in item.evidence} & kinds_needed
        else:
            assert item.evidence == [] and item.answer_type == "null"
    # Most questions end in a computation over a schedule's figures.
    computed = [i for i in answerable if i.answer_type == "number" and {"definition", "schedule"} <= {e.role for e in i.evidence}]
    assert len(computed) >= 10
    # Every annotation sits exactly where it says, and the long contract is
    # too long to ride along in the prompt.
    for document in bundle.documents:
        for annotation in document.annotations:
            assert document.text[annotation.char_start : annotation.char_end] == annotation.raw_text
    assert max(len(text) for text in texts.values()) > EngineConfig().full_text_char_limit
    # The steps variant differs only by the declared hops.
    stepped = Bundle.model_validate_json(MULTIHOP_STEPS_BUNDLE.read_text(encoding="utf-8"))
    assert sum(bool(c.steps) for f in stepped.fieldsets for c in f.columns) == 20
    assert all(not c.steps for c in columns.values())


class Oracle:
    """A model that answers each question from the gold file, with its evidence."""

    def __init__(self, gold: GoldFile, *, wrong: bool = False) -> None:
        self.by_question = {item.question: item for item in gold.items}
        self.wrong = wrong

    def model(self) -> FunctionModel:
        return FunctionModel(self._respond, model_name="oracle")

    def _respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        question = next(
            part.content
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, UserPromptPart) and isinstance(part.content, str)
        )
        item = self.by_question[question.split("\n\nWork through")[0]]
        if self.wrong:
            answer = {"number": -1.0, "bool": False, "string": "unknown", "null": 1.0}[item.answer_type]
            args: dict[str, Any] = {"response": answer}
        else:
            args = {
                "response": item.answer,
                "evidence": [{"quote": e.text, "role": e.role} for e in item.evidence],
            }
        if "steps" in info.output_tools[0].parameters_json_schema["properties"]:
            args["steps"] = {
                f"step_{n}": {"value": None if self.wrong else step.answer}
                for n, step in enumerate(item.steps, start=1)
            }
        return ModelResponse(parts=[ToolCallPart("final_result", args)])


async def run_all_extracts(bundle: Path, output_dir: Path, model: FunctionModel) -> None:
    source = BundleSource.from_path(bundle)
    for extract_id in await source.list_extract_ids():
        await run_extraction(
            source,
            extract_id=extract_id,
            output_dir=output_dir / extract_id,
            config=EngineConfig(model=model),
        )


def test_a_run_that_answers_from_the_gold_scores_perfectly(tmp_path, capsys):
    gold = GoldFile.from_path(MULTIHOP_GOLD)
    # Not an async test: the command below starts its own event loop.
    asyncio.run(run_all_extracts(MULTIHOP_STEPS_BUNDLE, tmp_path / "run", Oracle(gold).model()))
    report = score_run(gold, load_records(tmp_path / "run"))
    assert report.statuses == {"completed": 20, "not_found": 3}
    assert report.answer_accuracy.accuracy == 1.0
    assert {name: t.accuracy for name, t in report.answer_accuracy_by_type.items()} == {
        "number": 1.0,
        "string": 1.0,
        "bool": 1.0,
        "null": 1.0,
    }
    assert report.evidence.precision_macro == report.evidence.recall_macro == 1.0
    assert report.evidence.precision_micro == report.evidence.recall_micro == 1.0
    assert report.evidence.sources == {"evidence": 20}
    assert report.abstention.accuracy == 1.0 and report.abstention.correct_abstentions == 3
    assert report.steps.accuracy == 1.0 and report.steps.total == 37
    assert report.usage.requests == 23

    # The command prints the same report and can write it as JSON.
    code = main(
        [
            "eval",
            "--gold",
            str(MULTIHOP_GOLD),
            "--run-dir",
            str(tmp_path / "run"),
            "--report",
            str(tmp_path / "reports" / "report.json"),
            "--input-price",
            "2",
            "--output-price",
            "10",
        ]
    )
    assert code == EXIT_OK
    out = capsys.readouterr().out
    assert out.strip() == format_report(
        score_run(gold, load_records(tmp_path / "run"), prices=Prices(input=2, output=10))
    )
    assert "answer accuracy: 100.0% (23/23)" in out and "estimated cost: $" in out
    saved = json.loads((tmp_path / "reports" / "report.json").read_text(encoding="utf-8"))
    assert saved["answer_accuracy"]["accuracy"] == 1.0 and len(saved["per_item"]) == 23


async def test_a_run_that_answers_wrongly_scores_zero(tmp_path):
    gold = GoldFile.from_path(MULTIHOP_GOLD)
    await run_all_extracts(MULTIHOP_BUNDLE, tmp_path, Oracle(gold, wrong=True).model())
    report = score_run(gold, load_records(tmp_path))
    assert report.answer_accuracy.correct == 0
    assert report.abstention.missed_abstentions == 3
    assert report.evidence.overlap_chars == 0 and report.evidence.precision_macro == 0.0
    assert report.steps.total == 37 and report.steps.correct == 0


# ----------------------------------------------------------------------
# Adapters
# ----------------------------------------------------------------------


def test_legalbench_rag_converts_tests_into_per_document_fieldsets():
    bundle, gold = convert_legalbench_rag(LEGALBENCH)
    Bundle.model_validate(bundle)
    parsed = GoldFile.model_validate(gold)
    # Eight tests: one spans two files, one names a missing file, one span
    # runs past its document. Five remain, over three documents.
    assert len(parsed.items) == 5 and len(bundle["documents"]) == 3
    assert "5 of 5 eligible tests (of 8)" in gold["description"]
    assert [len(f["columns"]) for f in bundle["fieldsets"]] == [3, 1, 1]
    assert [e["document_ids"] for e in bundle["extracts"]] == [[d["id"]] for d in bundle["documents"]]
    assert {d["corpus_ids"][0] for d in bundle["documents"]} == {"legalbench-rag-cuad"}

    acme = bundle["documents"][0]
    assert acme["title"] == "AcmeCorp_20200101_10-K_EX-10.1_Supply Agreement"
    assert acme["text"].startswith("Exhibit 10.1") and "annotations" not in acme
    law = bundle["fieldsets"][0]["columns"][0]
    assert law["id"] == "lbr-cuad-00000" and law["output_type"] == "str"
    assert law["name"] == "00000 What is the governing law for this contract?"
    assert law["query"].startswith("Consider the Supply Agreement between Acme Corp")
    assert "word for word" in law["instructions"]

    item = parsed.items[0]
    assert (item.document_id, item.column_id, item.answer_type) == (acme["id"], "lbr-cuad-00000", "span")
    [evidence] = item.evidence
    assert acme["text"][evidence.start : evidence.end] == evidence.text == item.answer[0]
    assert "laws of the State of Ohio" in evidence.text
    # Two snippets become two evidence spans, in document order.
    assignment = parsed.items[2]
    assert [e.text for e in assignment.evidence] == assignment.answer
    assert assignment.evidence[0].start < assignment.evidence[1].start


def test_legalbench_rag_sampling_is_fixed_by_the_seed():
    first = convert_legalbench_rag(LEGALBENCH, sample=3, seed=7)
    again = convert_legalbench_rag(LEGALBENCH, sample=3, seed=7)
    other = convert_legalbench_rag(LEGALBENCH, sample=3, seed=8)
    assert first == again and len(first[1]["items"]) == 3
    assert [i["id"] for i in first[1]["items"]] != [i["id"] for i in other[1]["items"]]
    assert (
        convert_legalbench_rag(LEGALBENCH, sample=50)[1]["items"]
        == convert_legalbench_rag(LEGALBENCH)[1]["items"]
    )
    # The long services agreement is left out by a length cap.
    capped_bundle, capped_gold = convert_legalbench_rag(LEGALBENCH, max_document_chars=1000)
    assert len(capped_gold["items"]) == 4 and len(capped_bundle["documents"]) == 2
    assert "max_document_chars=1000" in capped_gold["description"]


def test_legalbench_rag_rejects_malformed_input(tmp_path):
    with pytest.raises(AdapterError, match="Cannot read"):
        convert_legalbench_rag(tmp_path)
    with pytest.raises(AdapterError, match="Cannot read"):
        convert_legalbench_rag(LEGALBENCH, benchmark="maud")
    (tmp_path / "benchmarks").mkdir()
    benchmark = tmp_path / "benchmarks" / "cuad.json"
    benchmark.write_text("[]")
    with pytest.raises(AdapterError, match="no 'tests' list"):
        convert_legalbench_rag(tmp_path)
    benchmark.write_text('{"tests": [{"query": "q"}]}')
    with pytest.raises(AdapterError, match="Test 0 of cuad.json is malformed"):
        convert_legalbench_rag(tmp_path)
    with pytest.raises(AdapterError, match="sample must be at least 1"):
        convert_legalbench_rag(LEGALBENCH, sample=0)


def test_docmath_converts_items_into_documents_with_paragraph_annotations(tmp_path):
    bundle, gold = convert_docmath(DOCMATH)
    Bundle.model_validate(bundle)
    parsed = GoldFile.model_validate(gold)
    # The item without a numeric ground truth is left out.
    assert [i.id for i in parsed.items] == ["docmath-complong-testmini-0", "docmath-complong-testmini-1"]
    assert "2 of 2 items with a numeric ground truth" in gold["description"]

    document = bundle["documents"][0]
    assert document["id"] == "docmath-complong-testmini-0"
    labels = [a["label"] for a in document["annotations"]]
    assert labels == ["Paragraph", "Table", "Paragraph"]  # the empty paragraph has none
    for annotation in document["annotations"]:
        assert document["text"][annotation["char_start"] : annotation["char_end"]] == annotation["raw_text"]
    [column] = bundle["fieldsets"][0]["columns"]
    assert column["output_type"] == "float" and column["query"].startswith("What is the percentage change")
    assert bundle["extracts"][0]["document_ids"] == [document["id"]]

    item = parsed.items[0]
    assert (item.answer, item.answer_type, item.tolerance) == (25.0, "number", 0.002)
    # Text evidence (paragraph 0) and table evidence (paragraph 1).
    assert [e.text[:11] for e in item.evidence] == ["The Company", "| Fiscal Ye"]
    assert all(document["text"][e.start : e.end] == e.text for e in item.evidence)
    # An integer ground truth becomes a float; an out-of-range index is dropped.
    assert parsed.items[1].answer == 550.0 and len(parsed.items[1].evidence) == 2

    lines = tmp_path / "complong.jsonl"
    lines.write_text(
        "\n".join(json.dumps(item) for item in json.loads(DOCMATH.read_text(encoding="utf-8"))) + "\n\n",
        encoding="utf-8",
    )
    assert convert_docmath(lines)[1]["items"] == gold["items"]
    assert len(convert_docmath(DOCMATH, sample=1, seed=3)[1]["items"]) == 1


def test_docmath_rejects_malformed_input(tmp_path):
    path = tmp_path / "items.json"
    path.write_text('{"not": "a list"}')
    with pytest.raises(AdapterError, match="not a list"):
        convert_docmath(path)
    path.write_text('[{"question_id": "q"}]')
    with pytest.raises(AdapterError, match="Item 0"):
        convert_docmath(path)
    path.write_text('[{"question_id": "q", "question": "?", "paragraphs": "one string", "ground_truth": 1}]')
    with pytest.raises(AdapterError, match="Item 0"):
        convert_docmath(path)
    with pytest.raises(AdapterError, match="Cannot read"):
        convert_docmath(tmp_path / "missing.json")
    broken = tmp_path / "broken.jsonl"
    broken.write_text("{not json}\n")
    with pytest.raises(AdapterError, match="Cannot read"):
        convert_docmath(broken)


# ----------------------------------------------------------------------
# Commands
# ----------------------------------------------------------------------


def test_convert_run_all_extracts_and_eval_work_together(tmp_path, capsys):
    bundle_path, gold_path = tmp_path / "data" / "bundle.json", tmp_path / "data" / "gold.json"
    code = main(
        [
            "convert",
            "--format",
            "legalbench-rag",
            "--input",
            str(LEGALBENCH),
            "--bundle-out",
            str(bundle_path),
            "--gold-out",
            str(gold_path),
            "--sample",
            "4",
            "--seed",
            "1",
            "--max-document-chars",
            "100000",
        ]
    )
    captured = capsys.readouterr()
    assert code == EXIT_OK
    assert captured.out.split() == [str(bundle_path), str(gold_path)]
    assert "LegalBench-RAG cuad: 4 question(s) over" in captured.err
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))

    run_dir = tmp_path / "run"
    code = main(["run", "--bundle", str(bundle_path), "--all-extracts", "--output-dir", str(run_dir), "--model", "test"])
    captured = capsys.readouterr()
    assert code == EXIT_OK
    # One directory per extract, each with its manifest and column files.
    assert sorted(p.name for p in run_dir.iterdir()) == sorted(e["id"] for e in bundle["extracts"])
    assert len(captured.out.split("\n")) - 1 == 4
    assert len(load_records(run_dir)) == 4

    code = main(["eval", "--gold", str(gold_path), "--run-dir", str(run_dir), "--evidence-source", "union"])
    out = capsys.readouterr().out
    assert code == EXIT_OK and "LegalBench-RAG cuad: 4 question(s)" in out
    assert "answer accuracy:" in out and "span:" in out and "estimated cost" not in out

    code = main(
        ["convert", "--format", "docmath", "--input", str(DOCMATH), "--bundle-out", str(bundle_path), "--gold-out", str(gold_path)]
    )
    assert code == EXIT_OK and "DocMath-Eval: 2 question(s) over 2 document(s)" in capsys.readouterr().err
    Bundle.model_validate_json(bundle_path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "args, message",
    [
        (["eval", "--gold", "missing.json", "--run-dir", "."], "Cannot load gold file"),
        (["eval", "--gold", str(MULTIHOP_GOLD), "--run-dir", "no-such-dir"], "is not a directory"),
        (["eval", "--gold", str(MULTIHOP_GOLD), "--run-dir", ".", "--input-price", "2"], "go together"),
        (["convert", "--format", "docmath", "--input", "missing.json", "--bundle-out", "b", "--gold-out", "g"], "Cannot read"),
        (["run", "--bundle", str(MULTIHOP_BUNDLE), "--all-extracts", "--extract", "ex-lease", "--output-dir", "o"], "--all-extracts cannot be combined"),
        (["run", "--bundle", str(TESTS_DIR / "fixtures" / "legalbench_rag" / "benchmarks" / "cuad.json"), "--all-extracts", "--output-dir", "o"], "Cannot load bundle"),
    ],
)
def test_command_errors(args, message, capsys):
    assert main(args) == EXIT_ERROR
    assert message in capsys.readouterr().err


def test_all_extracts_needs_a_source_that_lists_them(tmp_path, capsys):
    bundle = tmp_path / "bundle.json"
    bundle.write_text('{"documents": [], "fieldsets": []}')
    assert main(["run", "--bundle", str(bundle), "--all-extracts", "--output-dir", str(tmp_path / "o")]) == EXIT_ERROR
    assert "needs a source that lists its extracts" in capsys.readouterr().err


def test_extracts_whose_ids_slug_alike_get_their_own_directories(tmp_path, capsys):
    from oc_extract.cli import _extract_directories

    assert _extract_directories(["Ex 1", "ex-1", "EX_1", "Ex 1", "???"]) == {
        "Ex 1": "ex-1",
        "ex-1": "ex-1-2",
        "EX_1": "ex-1-3",
        "???": "extract",
    }
    bundle = json.loads(MULTIHOP_BUNDLE.read_text(encoding="utf-8"))
    bundle["extracts"] = [
        {**bundle["extracts"][2], "id": "Lease 1"},
        {**bundle["extracts"][2], "id": "lease-1"},
    ]
    path = tmp_path / "bundle.json"
    path.write_text(json.dumps(bundle), encoding="utf-8")
    run_dir = tmp_path / "run"
    assert main(["run", "--bundle", str(path), "--all-extracts", "--output-dir", str(run_dir), "--model", "test"]) == EXIT_OK
    capsys.readouterr()
    assert sorted(p.name for p in run_dir.iterdir()) == ["lease-1", "lease-1-2"]
    assert all((run_dir / name / "manifest.json").exists() for name in ("lease-1", "lease-1-2"))


def test_write_conversion_creates_directories(tmp_path):
    bundle, gold = convert_docmath(DOCMATH)
    write_conversion(bundle, gold, tmp_path / "a" / "bundle.json", tmp_path / "b" / "gold.json")
    assert json.loads((tmp_path / "a" / "bundle.json").read_text(encoding="utf-8")) == bundle
    assert GoldFile.from_path(tmp_path / "b" / "gold.json").name == "DocMath-Eval"
