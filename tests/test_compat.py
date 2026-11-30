"""The 0.1.0b2 surface is still there, and what 0.1.0b2 wrote still loads.

The expectations here were read off the 0.1.0b2 release, not off the
current code: a name, type or default that changes makes one of them fail.
``fixtures/records_0_1_0b2.jsonl`` holds three records that release wrote
(completed, not found and failed) and ``fixtures/nda_bundle.json`` is its
bundle fixture, unchanged.
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
from datetime import datetime
from pathlib import Path

import pytest
from conftest import BUNDLE_PATH, TESTS_DIR

import oc_extract
from oc_extract import (
    BundleSource,
    DocumentContext,
    DocumentSource,
    EngineConfig,
    ExtractionRecord,
    ExtractionStatus,
    extract_column,
    run_extraction,
)
from oc_extract import cli, constants
from oc_extract.models import Column, ColumnStep, GroundedSpan, TokenUsage
from oc_extract.prompts import build_extraction_prompt, build_system_prompt
from oc_extract.runner import _fieldset_fingerprint
from oc_extract.sources.bundle import Bundle
from oc_extract.tools import build_tools
from oc_extract.writer import JsonlWriters, column_filenames

RECORDS = TESTS_DIR / "fixtures" / "records_0_1_0b2.jsonl"

EXPORTS = [
    "Annotation", "BundleSource", "Column", "ConfigurationError", "Document",
    "DocumentContext", "DocumentIndex", "DocumentSelection", "DocumentSource",
    "EngineConfig", "ExtractionRecord", "ExtractionStatus", "Fieldset", "LayoutIndex",
    "NotFoundError", "OpenContractsExportSource", "OpenContractsGraphQLSource",
    "RunResult", "SourceError", "__version__", "extract_column", "run_extraction",
]  # fmt: skip
RUN_FLAGS = {
    "--api-url", "--auth-scheme", "--bundle", "--concurrency", "--corpus", "--document",
    "--extract", "--fieldset", "--fieldsets", "--full-text-char-limit", "--help",
    "--hierarchy-label", "--include-llm-log", "--max-tokens", "--model", "--no-grounding",
    "--no-layout", "--no-semantic-search", "--oc-export", "--output-dir", "--request-limit",
    "--resume", "--similarity-top-k", "--strict", "--temperature", "--token", "-h",
}  # fmt: skip
FIELDSET_FLAGS = {
    "--api-url", "--auth-scheme", "--bundle", "--fieldset", "--fieldsets", "--help",
    "--oc-export", "--token", "-h",
}  # fmt: skip
RECORD_FIELDS = {
    "schema_version": "<class 'int'>",
    "fieldset_id": "<class 'str'>",
    "column_id": "<class 'str'>",
    "column_name": "<class 'str'>",
    "document_id": "<class 'str'>",
    "document_title": "str | None",
    "status": "<enum 'ExtractionStatus'>",
    "data": "typing.Any",
    "output_type": "<class 'str'>",
    "extract_is_list": "<class 'bool'>",
    "sources": "list[str]",
    "grounding": "list[oc_extract.models.GroundedSpan]",
    "failure_mode": "str | None",
    "error": "str | None",
    "model": "str | None",
    "usage": "<class 'oc_extract.models.TokenUsage'>",
    "started_at": "<class 'datetime.datetime'>",
    "completed_at": "<class 'datetime.datetime'>",
    "llm_call_log": "list[typing.Any] | None",
}
COLUMN_FIELDS = {
    "id": "<class 'str'>",
    "name": "<class 'str'>",
    "query": "str | None",
    "match_text": "str | None",
    "must_contain_text": "str | None",
    "limit_to_label": "str | None",
    "instructions": "str | None",
    "output_type": "<class 'str'>",
    "extract_is_list": "<class 'bool'>",
    "is_manual_entry": "<class 'bool'>",
    "task_name": "<class 'str'>",
    "display_order": "<class 'int'>",
}
SPAN_FIELDS = [
    "query_text", "matched_text", "char_start", "char_end", "match_type", "match_quality",
    "annotation_ids", "annotation_type", "page", "annotation_json", "page_sizes",
]  # fmt: skip
FAILURE_MODES = {
    "NONE_RESULT_AGENT_COMMITTED": "agent_committed_none",
    "NONE_RESULT_NO_FINAL": "no_final_response",
    "NONE_RESULT_TOOL_LOOP": "tool_loop_no_output",
    "NONE_RESULT_USAGE_LIMIT": "usage_limit_exceeded",
    "NONE_RESULT_UNKNOWN": "unknown",
    "NONE_RESULT_INVALID_OUTPUT": "invalid_output",
    "FAILURE_MODE_EXCEPTION": "exception",
    "FAILURE_MODE_INVALID_COLUMN": "invalid_column",
    "FAILURE_MODE_DOCUMENT_LOAD": "document_load_failed",
    "FAILURE_MODE_INSUFFICIENT_TEXT": "insufficient_document_text",
}
CONFIG_DEFAULTS = {
    "model": "openai:gpt-4o-mini",
    "temperature": None,
    "max_tokens": None,
    "request_limit": 20,
    "output_retries": 3,
    "similarity_top_k": 10,
    "full_text_char_limit": 24000,
    "semantic_search": True,
    "ground_results": True,
    "include_llm_log": False,
    "layout": True,
    "hierarchy_labels": ("OC_PARENT_CHILD",),
}
#: Parameters each callable took, in order, with the default where it had one.
PARAMETERS = {
    build_tools: [("semantic_search", inspect.Parameter.empty), ("relationships", False), ("document_relationships", False)],
    build_extraction_prompt: [("column", inspect.Parameter.empty), ("full_text", ""), ("full_text_char_limit", 24000)],
    build_system_prompt: [
        ("document", inspect.Parameter.empty),
        ("semantic_search", inspect.Parameter.empty),
        ("text_is_synthetic", False),
        ("relationships", False),
        ("document_relationships", False),
    ],
    extract_column: [("context", inspect.Parameter.empty), ("column", inspect.Parameter.empty), ("fieldset_id", inspect.Parameter.empty), ("config", EngineConfig())],
    run_extraction: [
        ("source", inspect.Parameter.empty),
        ("output_dir", inspect.Parameter.empty),
        ("fieldset_id", None),
        ("selection", None),
        ("extract_id", None),
        ("config", EngineConfig()),
        ("concurrency", 4),
        ("resume", False),
        ("on_record", None),
    ],
    DocumentContext.load: [
        ("source", inspect.Parameter.empty),
        ("document", inspect.Parameter.empty),
        ("corpus_id", inspect.Parameter.empty),
        ("semantic_search", True),
        ("layout", True),
        ("hierarchy_labels", ("OC_PARENT_CHILD",)),
    ],
}
MANIFEST_CONFIG_KEYS = [
    "temperature", "max_tokens", "request_limit", "output_retries", "similarity_top_k",
    "full_text_char_limit", "semantic_search", "ground_results", "layout", "hierarchy_labels",
]  # fmt: skip
#: sha256 of the NDA fieldset as 0.1.0b2 fingerprinted it for --resume.
NDA_FIELDSET_FINGERPRINT = "786e897fb7b17fa9d0029242a985e3c0e2c20b9aa7f3c5a76f76a42d2b34e515"


def old_records() -> list[tuple[str, dict]]:
    lines = RECORDS.read_text(encoding="utf-8").splitlines()
    return [(line, json.loads(line)) for line in lines]


def test_the_package_exports_are_unchanged():
    assert oc_extract.__all__ == EXPORTS
    assert all(hasattr(oc_extract, name) for name in EXPORTS)
    assert constants.RECORD_SCHEMA_VERSION == 1
    assert [status.value for status in ExtractionStatus] == ["completed", "not_found", "failed"]


def test_every_failure_mode_string_is_unchanged():
    for name, value in FAILURE_MODES.items():
        assert getattr(constants, name) == value
    # The one addition can only be produced with require_evidence.
    current = {
        name: value
        for name, value in vars(constants).items()
        if name.startswith(("NONE_RESULT_", "FAILURE_MODE_"))
    }
    assert current == {**FAILURE_MODES, "FAILURE_MODE_EVIDENCE_UNVERIFIED": "evidence_unverified"}
    assert EngineConfig().require_evidence is False


def test_every_cli_flag_is_still_accepted():
    subcommands = next(
        action for action in cli._build_parser()._actions if hasattr(action, "choices") and action.choices
    ).choices
    flags = {
        name: {option for action in parser._actions for option in action.option_strings}
        for name, parser in subcommands.items()
    }
    assert RUN_FLAGS <= flags["run"] and FIELDSET_FLAGS == flags["fieldset"]
    # What was added is optional.
    assert flags["run"] - RUN_FLAGS == {
        "--all-extracts",
        "--legacy-protocol",
        "--require-evidence",
        "--evidence-retries",
        "--reasoning-effort",
        "--no-prompt-cache",
    }
    required = {a.dest for a in subcommands["run"]._actions if a.required}
    assert required == {"output_dir"}
    args = cli._build_parser().parse_args(["run", "--output-dir", "out"])
    assert (args.legacy_protocol, args.require_evidence, args.reasoning_effort) == (False, False, None)
    assert (args.all_extracts, args.no_prompt_cache, args.evidence_retries) == (False, False, 1)


def test_record_and_column_fields_keep_their_names_types_and_order():
    fields = ExtractionRecord.model_fields
    assert list(fields)[: len(RECORD_FIELDS)] == list(RECORD_FIELDS)
    assert {name: str(fields[name].annotation) for name in RECORD_FIELDS} == RECORD_FIELDS
    # Everything new has a default, so nothing new is required to build a record.
    assert list(fields)[len(RECORD_FIELDS) :] == ["evidence", "reasoning", "steps"]
    assert all(not fields[name].is_required() for name in ("evidence", "reasoning", "steps"))

    column = Column.model_fields
    assert list(column)[: len(COLUMN_FIELDS)] == list(COLUMN_FIELDS)
    assert {name: str(column[name].annotation) for name in COLUMN_FIELDS} == COLUMN_FIELDS
    assert list(column)[len(COLUMN_FIELDS) :] == ["steps"] and Column(id="c", name="n").steps == ()

    assert list(GroundedSpan.model_fields) == SPAN_FIELDS
    assert list(TokenUsage.model_fields)[:3] == ["requests", "input_tokens", "output_tokens"]
    assert TokenUsage().model_dump() == {
        "requests": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
    }


def test_engine_config_keeps_its_fields_and_defaults():
    defaults = {field.name: field.default for field in dataclasses.fields(EngineConfig)}
    assert list(defaults)[: len(CONFIG_DEFAULTS)] == list(CONFIG_DEFAULTS)
    assert {name: defaults[name] for name in CONFIG_DEFAULTS} == CONFIG_DEFAULTS
    # Every addition is optional.
    assert all(
        field.default is not dataclasses.MISSING
        for field in dataclasses.fields(EngineConfig)[len(CONFIG_DEFAULTS) :]
    )
    EngineConfig(**CONFIG_DEFAULTS)


def test_public_callables_keep_their_parameters():
    for function, expected in PARAMETERS.items():
        parameters = [p for p in inspect.signature(function).parameters.values() if p.name != "cls"]
        got = [(p.name, p.default) for p in parameters]
        assert got[: len(expected)] == expected, function.__qualname__
        # Anything added can be left out.
        assert all(p.default is not inspect.Parameter.empty for p in parameters[len(expected) :])


def test_new_document_source_methods_are_not_abstract():
    assert DocumentSource.__abstractmethods__ == frozenset(
        {"get_annotations", "get_document_text", "get_extract", "get_fieldset", "list_documents"}
    )

    class Minimal(DocumentSource):
        async def get_fieldset(self, fieldset_id):  # pragma: no cover - never called
            raise NotImplementedError

        get_extract = list_documents = get_document_text = get_annotations = get_fieldset

    assert asyncio.run(Minimal().list_extract_ids()) == []


def test_records_written_by_0_1_0b2_load_unchanged():
    records = old_records()
    assert [data["status"] for _, data in records] == ["completed", "not_found", "failed"]
    for line, data in records:
        assert set(data) == set(RECORD_FIELDS)
        record = ExtractionRecord.model_validate_json(line)
        assert record.schema_version == 1 and isinstance(record.started_at, datetime)
        # Nothing is lost or altered: the old keys dump back exactly.
        dumped = json.loads(record.model_dump_json())
        assert {key: dumped[key] for key in data if key != "usage"} == {
            key: value for key, value in data.items() if key != "usage"
        }
        assert {key: dumped["usage"][key] for key in data["usage"]} == data["usage"]
        # The new fields are present and empty.
        assert (record.evidence, record.reasoning, record.steps) == ([], [], [])
        assert (record.usage.cache_read_tokens, record.usage.cache_write_tokens) == (0, 0)

    completed = ExtractionRecord.model_validate_json(records[0][0])
    assert completed.status is ExtractionStatus.COMPLETED and completed.data == "March 14, 2029"
    assert completed.output_type == "str" and completed.model == "anthropic:claude-sonnet-5-5"
    [span] = completed.grounding
    assert span.annotation_type == "SPAN_LABEL" and span.annotation_json["start"] == span.char_start
    assert ExtractionRecord.model_validate_json(records[1][0]).failure_mode == "agent_committed_none"
    assert ExtractionRecord.model_validate_json(records[2][0]).failure_mode == "exception"


def test_an_output_directory_written_by_0_1_0b2_resumes(tmp_path):
    lines = [line for line, _ in old_records()]
    columns = [
        Column(id=data["column_id"], name=data["column_name"], query="q", output_type=data["output_type"])
        for _, data in old_records()
    ]
    for column, line in zip(columns, lines):
        (tmp_path / column_filenames([column])[column.id]).write_text(line + "\n", encoding="utf-8")
    writers = JsonlWriters(tmp_path, columns, resume=True)
    writers.close()
    # Settled cells are kept as written; the failed one is dropped for a rerun.
    assert writers.is_settled("credit-maturity-date", "doc-credit-agreement")
    assert writers.is_settled("lease-parking-charge", "doc-office-lease")
    assert not writers.is_settled("lease-security-deposit", "doc-office-lease")
    kept = (tmp_path / "maturity-date.jsonl").read_text(encoding="utf-8")
    assert kept == lines[0] + "\n"


async def test_the_0_1_0b2_bundle_loads_unchanged_and_keeps_its_resume_identity(tmp_path):
    raw = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
    bundle = Bundle.model_validate(raw)
    assert [len(f.columns) for f in bundle.fieldsets] == [8]
    assert all(column.steps == () for column in bundle.fieldsets[0].columns)
    source = BundleSource.from_path(BUNDLE_PATH)
    fieldset = await source.get_fieldset("fs-nda")
    law = fieldset.columns[2]
    assert (law.name, law.limit_to_label, law.output_type) == ("Governing Law", "Governing Law Clause", "str")
    # The same fieldset fingerprints as it did, so --resume accepts old output.
    assert _fieldset_fingerprint(fieldset) == NDA_FIELDSET_FINGERPRINT
    stepped = fieldset.model_copy(
        update={"columns": (law.model_copy(update={"steps": (ColumnStep(question="q"),)}),)}
    )
    assert _fieldset_fingerprint(stepped) != _fieldset_fingerprint(
        fieldset.model_copy(update={"columns": (law,)})
    )
    # Unknown keys are still rejected, as before.
    raw["fieldsets"][0]["columns"][0]["hops"] = []
    with pytest.raises(Exception, match="hops"):
        Bundle.model_validate(raw)


async def test_a_legacy_run_writes_what_0_1_0b2_wrote_plus_empty_additions(tmp_path):
    result = await run_extraction(
        BundleSource.from_path(BUNDLE_PATH),
        output_dir=tmp_path,
        extract_id="ex-1",
        config=EngineConfig(model="test", protocol="legacy"),
    )
    assert result.failed_count == 0
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    assert manifest["run_identity"]["fieldset_definition"] == NDA_FIELDSET_FINGERPRINT
    # The manifest keeps every config key 0.1.0b2 wrote, with the same values.
    assert {key: manifest["config"][key] for key in MANIFEST_CONFIG_KEYS} == {
        key: (list(CONFIG_DEFAULTS[key]) if key == "hierarchy_labels" else CONFIG_DEFAULTS[key])
        for key in MANIFEST_CONFIG_KEYS
    }
    assert manifest["config"]["protocol"] == "legacy"
    line = json.loads(Path(result.files[0]).read_text(encoding="utf-8").splitlines()[0])
    assert list(line)[: len(RECORD_FIELDS)] == list(RECORD_FIELDS)
    assert (line["evidence"], line["reasoning"], line["steps"]) == ([], [], [])
    assert line["schema_version"] == 1

    # The directory resumes under the default protocol too: the protocol is
    # not part of a run's identity, and nothing settled is run again.
    again = await run_extraction(
        BundleSource.from_path(BUNDLE_PATH),
        output_dir=tmp_path,
        extract_id="ex-1",
        config=EngineConfig(model="test"),
        resume=True,
    )
    assert [output.counts for output in again.columns] == [output.counts for output in result.columns]
