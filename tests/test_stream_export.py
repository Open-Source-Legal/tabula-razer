"""The streaming export loader parses exactly as ``json.loads`` does."""

from __future__ import annotations

import json
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from oc_export_fixture import PAWLS, export_data, write_fieldsets, write_zip

from oc_extract.sources.base import DocumentSelection, SourceError
from oc_extract.sources.oc_export import (
    STREAMED_MEMBERS,
    OpenContractsExportSource,
    _NotAnObject,
    stream_export,
)

_KEYS = st.text(alphabet=st.characters(codec="utf-8"), max_size=6)
_SCALARS = (
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats(allow_nan=False)
    | st.text(alphabet=st.characters(codec="utf-8"), max_size=8)
)
_VALUES = st.recursive(
    _SCALARS,
    lambda inner: st.lists(inner, max_size=4) | st.dictionaries(_KEYS, inner, max_size=4),
    max_leaves=20,
)


@st.composite
def _exports(draw: st.DrawFn) -> dict[str, Any]:
    data: dict[str, Any] = draw(st.dictionaries(_KEYS, _VALUES, max_size=5))
    for member in STREAMED_MEMBERS:
        if draw(st.booleans()):
            data[member] = draw(st.dictionaries(_KEYS, _VALUES, max_size=4))
    return data


def _streamed(raw: bytes) -> dict[str, Any]:
    entries: dict[str, dict[str, Any]] = {}

    def collect(member: str, key: str, value: Any) -> None:
        entries.setdefault(member, {})[key] = value

    rest, streamed = stream_export(raw, collect)
    assert set(entries) <= streamed
    return {**rest, **{m: entries.get(m, {}) for m in streamed}}


@settings(max_examples=300, deadline=None)
@given(
    _exports(),
    st.sampled_from([None, 0, 2]),
    st.sampled_from([(",", ":"), (", ", ": "), (" ,\n", " :\t")]),
    st.sampled_from(["utf-8", "utf-16", "utf-32-le", "utf-8-sig"]),
    st.booleans(),
)
def test_streaming_matches_json_loads(
    data: dict[str, Any],
    indent: int | None,
    separators: tuple[str, str],
    encoding: str,
    ascii_only: bool,
) -> None:
    text = json.dumps(data, indent=indent, separators=separators, ensure_ascii=ascii_only)
    raw = ("\n  " + text + " \n").encode(encoding)
    assert _streamed(raw) == json.loads(raw)


def test_repeated_entries_keep_the_last_like_json_loads() -> None:
    raw = b'{"annotated_docs": {"a": 1, "b": 2, "a": 3}, "x": 1, "x": 2}'
    assert _streamed(raw) == json.loads(raw) == {"annotated_docs": {"a": 3, "b": 2}, "x": 2}


def test_a_streamed_member_replaced_by_a_non_object_is_not_streamed() -> None:
    raw = b'{"annotated_docs": {"a": 1}, "annotated_docs": []}'
    rest, streamed = stream_export(raw, lambda *_: None)
    assert rest == {"annotated_docs": []} and streamed == set()


@pytest.mark.parametrize(
    "raw, error",
    [
        (b'{"annotated_docs": {"a": 1}, "annotated_docs": {"b": 2}}', "Duplicate"),
        (b'{"a": 1,}', "property name"),
        (b'{"a" 1}', "':'"),
        (b'{"a": 1 "b": 2}', "','"),
        (b'{"a": 1} trailing', "Extra data"),
        (b"[1, 2]", "not a JSON object"),
        (b"", "Expecting value"),
        (b"nope", "Expecting value"),
    ],
)
def test_malformed_exports_are_rejected(raw: bytes, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        stream_export(raw, lambda *_: None)
    assert issubclass(_NotAnObject, ValueError)


async def test_a_streamed_load_serves_the_same_export(tmp_path) -> None:
    streamed = OpenContractsExportSource.from_paths(
        write_zip(tmp_path), write_fieldsets(tmp_path)
    )
    in_memory = OpenContractsExportSource(export_data(), [])
    for source in (streamed, in_memory):
        documents = await source.list_documents(DocumentSelection(corpus_id="7"))
        assert [d.id for d in documents] == ["nda.pdf", "notes.txt"]
        [nda] = [d for d in documents if d.id == "nda.pdf"]
        assert await source.get_pawls_pages(nda) == PAWLS
    for name in ("nda.pdf", "notes.txt"):
        [a] = await streamed.list_documents(DocumentSelection(document_ids=(name,)))
        [b] = await in_memory.list_documents(DocumentSelection(document_ids=(name,)))
        assert await streamed.get_annotations(a, None) == await in_memory.get_annotations(b, None)
        assert await streamed.get_relationships(a, None) == await in_memory.get_relationships(b, None)
        assert await streamed.get_document_text(a) == await in_memory.get_document_text(b)


def test_streaming_errors_surface_as_source_errors(tmp_path) -> None:
    fieldsets = write_fieldsets(tmp_path)
    for body, message in [
        ('{"annotated_docs": {"a": {}}, "annotated_docs": {}}', "not valid JSON"),
        ('{"annotated_docs": []}', "no annotated_docs object"),
        ("[]", "not a JSON object"),
    ]:
        path = tmp_path / "data.json"
        path.write_text(body, encoding="utf-8")
        with pytest.raises(SourceError, match=message):
            OpenContractsExportSource.from_paths(path, fieldsets)
