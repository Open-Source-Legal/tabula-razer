from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import pytest

from oc_extract.models import Column, ExtractionRecord, ExtractionStatus
from oc_extract.writer import JsonlWriters, column_filenames, slugify

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


def col(id: str, name: str) -> Column:
    return Column(id=id, name=name, query="q")


def record(
    column: Column, document_id: str, status: ExtractionStatus
) -> ExtractionRecord:
    return ExtractionRecord(
        fieldset_id="fs",
        column_id=column.id,
        column_name=column.name,
        document_id=document_id,
        status=status,
        data="v" if status is ExtractionStatus.COMPLETED else None,
        output_type="str",
        started_at=NOW,
        completed_at=NOW,
    )


def test_slugs_are_portable_file_names():
    assert slugify("Term (Years)") == "term-years"
    assert slugify("Ünïcode / CON:AUX*?") == "n-code-con-aux"
    assert slugify("x" * 200) == "x" * 80
    # Windows refuses these device names even with an extension.
    assert slugify("CON") == "con-field"
    assert slugify("Com1") == "com1-field"
    assert slugify("Console") == "console"


def test_file_names_are_unique_and_never_empty():
    columns = [
        col("1", "Parties"),
        col("2", "parties!"),
        col("3", "???"),
        col("4", "Parties"),
    ]
    assert column_filenames(columns) == {
        "1": "parties.jsonl",
        "2": "parties-2.jsonl",
        "3": "column-3.jsonl",
        "4": "parties-3.jsonl",
    }


def test_records_are_appended_one_per_line_with_lf(tmp_path):
    parties = col("1", "Parties")
    writers = JsonlWriters(tmp_path, [parties])
    writers.write(record(parties, "d1", ExtractionStatus.COMPLETED))
    writers.write(record(parties, "d2", ExtractionStatus.FAILED))
    writers.close()
    raw = (tmp_path / "parties.jsonl").read_bytes()
    assert b"\r\n" not in raw
    lines = [json.loads(line) for line in raw.decode().splitlines()]
    assert [line["document_id"] for line in lines] == ["d1", "d2"]
    assert writers.counts["1"] == {"completed": 1, "failed": 1}


def test_fresh_run_truncates_previous_output(tmp_path):
    parties = col("1", "Parties")
    (tmp_path / "parties.jsonl").write_text("stale\n", encoding="utf-8")
    JsonlWriters(tmp_path, [parties]).close()
    assert (tmp_path / "parties.jsonl").read_text(encoding="utf-8") == ""


def test_resume_keeps_settled_lines_and_drops_the_rest(tmp_path):
    parties = col("1", "Parties")
    lines = [
        record(parties, "done", ExtractionStatus.COMPLETED).model_dump_json(),
        record(parties, "absent", ExtractionStatus.NOT_FOUND).model_dump_json(),
        record(parties, "retry", ExtractionStatus.FAILED).model_dump_json(),
        record(parties, "done", ExtractionStatus.COMPLETED).model_dump_json(),
        '{"status": "completed", "column_id": "1"',  # torn final line
    ]
    (tmp_path / "parties.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    writers = JsonlWriters(tmp_path, [parties], resume=True)
    assert writers.is_settled("1", "done") and writers.is_settled("1", "absent")
    assert not writers.is_settled("1", "retry")
    writers.write(record(parties, "retry", ExtractionStatus.COMPLETED))
    writers.close()

    kept = [
        json.loads(line)
        for line in (tmp_path / "parties.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [(r["document_id"], r["status"]) for r in kept] == [
        ("done", "completed"),
        ("absent", "not_found"),
        ("retry", "completed"),
    ]
    assert writers.counts["1"] == {"completed": 2, "not_found": 1}


@pytest.mark.parametrize("tail", [b"", b'{"data":"\xe2\x82'])
def test_resume_uses_lf_and_recovers_before_a_torn_utf8_tail(tmp_path, tail):
    column = col("1", "Parties")
    value = "first\u2028second\u2029third"
    settled = record(column, "done", ExtractionStatus.COMPLETED).model_copy(
        update={"data": value}
    )
    path = tmp_path / "parties.jsonl"
    original = settled.model_dump_json().encode("utf-8") + b"\n"
    assert "\u2028".encode() in original
    path.write_bytes(original + tail)

    writers = JsonlWriters(tmp_path, [column], resume=True)
    try:
        assert writers.is_settled(column.id, "done")
        assert writers.counts[column.id] == {"completed": 1}
    finally:
        writers.close()
    assert path.read_bytes() == original
    assert json.loads(path.read_bytes())["data"] == value


def test_resume_sync_failure_preserves_original_rows(tmp_path, monkeypatch):
    column = col("1", "Parties")
    path = tmp_path / "parties.jsonl"
    lines = [
        record(column, "done", ExtractionStatus.COMPLETED),
        record(column, "retry", ExtractionStatus.FAILED),
    ]
    original = "".join(row.model_dump_json() + "\n" for row in lines).encode()
    path.write_bytes(original)

    def disk_full(fd):
        assert path.read_bytes() == original
        raise OSError("disk full")

    monkeypatch.setattr(os, "fsync", disk_full)
    with pytest.raises(OSError, match="disk full"):
        JsonlWriters(tmp_path, [column], resume=True)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]
