"""The OpenContracts wire types come from ``contract-data-model``.

``oc_extract.layout`` used to declare its own copies of the PAWLS and token
annotation shapes. It now imports them, and these tests hold what the
package reads and writes against the JSON Schema that package ships: the
layers it expands, the annotation JSON it projects for a grounded value,
and the export fixture every native-source test reads.
"""

from __future__ import annotations

import json
from typing import Any

import contract_data_model
import pytest
from contract_data_model.validation import DataModelValidationError, validate, validate_archive, violations
from oc_export_fixture import (
    CORPUS_ID,
    NOTES_SPAN,
    PAWLS,
    export_data,
    write_fieldsets,
    write_zip,
)

from oc_extract import layout
from oc_extract.engine import DocumentContext
from oc_extract.grounding import ground_value
from oc_extract.layout import LayoutIndex, expand_pawls_pages
from oc_extract.sources.base import DocumentSelection
from oc_extract.sources.oc_export import OpenContractsExportSource

#: Compact v2 PAWLS image keys, as the server writes them.
IMAGE_KEYS = {
    "image_path": "p",
    "base64_data": "b64",
    "format": "f",
    "content_hash": "ch",
    "original_width": "ow",
    "original_height": "oh",
    "image_type": "it",
}
IMAGE_TOKEN = {
    "x": 72.0,
    "y": 90.5,
    "width": 200,
    "height": 120,
    "text": "",
    "is_image": True,
    "image_path": "documents/7/images/page_0_img_0.png",
    "format": "png",
    "content_hash": "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
    "original_width": 800,
    "original_height": 480,
    "image_type": "embedded",
}


def compact_layer(pages: list[dict[str, Any]]) -> dict[str, Any]:
    """``pages`` in the server's compact v2 PAWLS layout."""
    out = []
    for page in pages:
        tokens = []
        for token in page["tokens"]:
            values = [token[key] for key in ("x", "y", "width", "height", "text")]
            if token.get("is_image"):
                values.append({IMAGE_KEYS[k]: token[k] for k in IMAGE_KEYS if k in token})
            tokens.append(values)
        out.append({"w": page["page"]["width"], "h": page["page"]["height"], "t": tokens})
    return {"v": 2, "p": out}


def as_json(value: Any) -> Any:
    """``value`` as a JSON reader sees it."""
    return json.loads(json.dumps(value))


async def context(tmp_path, document_id: str) -> DocumentContext:
    source = OpenContractsExportSource.from_paths(
        write_zip(tmp_path), write_fieldsets(tmp_path)
    )
    [document] = await source.list_documents(
        DocumentSelection(document_ids=(document_id,))
    )
    return await DocumentContext.load(source, document, CORPUS_ID)


# ----------------------------------------------------------------------
# One declaration
# ----------------------------------------------------------------------


def test_layout_names_the_shared_types_instead_of_declaring_its_own() -> None:
    shared = {
        name: getattr(contract_data_model, name) for name in contract_data_model.__all__
    }
    used = {name for name in shared if name in vars(layout)}
    assert used == {
        "CompactPawlsType",
        "OpenContractsSinglePageAnnotationType",
        "PawlsPagePythonType",
        "PawlsTokenPythonType",
    }
    for name in used:
        assert getattr(layout, name) is shared[name]


def test_the_aliases_are_built_on_the_shared_types() -> None:
    assert layout.TokenAnnotationJson == dict[
        str, contract_data_model.OpenContractsSinglePageAnnotationType
    ]


# ----------------------------------------------------------------------
# What the layout code builds
# ----------------------------------------------------------------------


def test_a_compact_layer_expands_to_valid_pawls_pages() -> None:
    pages = [
        {**PAWLS[0], "tokens": [*PAWLS[0]["tokens"], IMAGE_TOKEN]},
        PAWLS[1],
    ]
    compact = as_json(compact_layer(pages))
    validate(compact, "CompactPawlsType")
    expanded = expand_pawls_pages(compact)
    assert as_json(expanded) == as_json(pages)
    for page in as_json(expanded):
        validate(page, "PawlsPagePythonType")
    assert expanded[0]["tokens"][-1]["original_width"] == 800


def test_offsets_survive_expansion_without_changing_cross_page_grounding() -> None:
    compact = as_json(compact_layer(PAWLS))
    reference = LayoutIndex.from_pawls(PAWLS)
    assert reference is not None
    cursor = 0
    for page in compact["p"]:
        page["o"] = []
        for token in page["t"]:
            page["o"].append(cursor if token[4] else None)
            cursor += len(token[4]) + 1
    validate(compact, "CompactPawlsType")
    expanded = expand_pawls_pages(compact)
    image = expanded[0]["tokens"][3]
    assert image["is_image"] and "char_start" not in image
    start = reference.text.index("confidential.")
    end = reference.text.index("2. Confidentiality") + len("2. Confidentiality")
    assert expanded[0]["tokens"][-1]["char_start"] == start
    assert expanded[1]["tokens"][1]["char_end"] == end
    for layer in (compact, expanded):
        index = LayoutIndex.from_pawls(layer)
        assert index is not None and index.text == reference.text
        assert index.annotation_json_for_span(start, end) == reference.annotation_json_for_span(start, end)


@pytest.mark.parametrize("offsets", [[7], [False, -1], [None, "7"]])
def test_bad_offsets_do_not_move_tokens(offsets) -> None:
    layer = {"v": 2, "p": [{"t": [None, [1, 2, 3, 4, "ok"]], "o": offsets}]}
    tokens = expand_pawls_pages(layer)[0]["tokens"]
    assert tokens[1]["text"] == "ok"
    assert all("char_start" not in token for token in tokens)


def test_malformed_compact_entries_still_expand_to_valid_pages() -> None:
    layer = {"v": 2, "p": ["corrupt", {"w": 612, "h": 792, "t": [None, [1, 2, 3, 4, "ok"]]}]}
    expanded = expand_pawls_pages(layer)
    assert [len(page["tokens"]) for page in expanded] == [0, 2]
    for page in as_json(expanded):
        validate(page, "PawlsPagePythonType")


@pytest.mark.parametrize("form", ["v1", "compact"])
def test_a_projected_span_is_valid_token_annotation_json(form: str) -> None:
    index = LayoutIndex.from_pawls(PAWLS if form == "v1" else compact_layer(PAWLS))
    assert index is not None
    start = index.text.index("confidential.")
    end = index.text.index("2. Confidentiality") + len("2. Confidentiality")
    pages = as_json(index.annotation_json_for_span(start, end))
    assert list(pages) == ["0", "1"]
    for page in pages.values():
        validate(page, "OpenContractsSinglePageAnnotationType")
    # The image token inside the span is referenced like any other token.
    assert index.annotation_json_for_span(0, len(index.text))["0"]["tokensJsons"][3] == {
        "pageIndex": 0,
        "tokenIndex": 3,
    }


def test_the_schema_rejects_what_the_projection_must_never_write() -> None:
    index = LayoutIndex.from_pawls(PAWLS)
    assert index is not None
    [page] = as_json(index.annotation_json_for_span(0, 6)).values()
    del page["bounds"]["left"]
    page["tokensJsons"][0]["tokenIndex"] = "0"
    found = {(v.path, v.message) for v in violations(page, "OpenContractsSinglePageAnnotationType")}
    assert {path for path, _ in found} == {"/bounds", "/tokensJsons/0/tokenIndex"}
    with pytest.raises(DataModelValidationError):
        validate(page, "OpenContractsSinglePageAnnotationType")


# ----------------------------------------------------------------------
# Through a native export
# ----------------------------------------------------------------------


def test_the_export_fixture_is_an_export_the_server_could_write() -> None:
    data = export_data()
    # This subset includes a relationship between two omitted annotations.
    validate_archive(data, expected_version="2.0")
    with pytest.raises(DataModelValidationError):
        validate_archive(data, expected_version="3.0")
    complete = {**data, "relationships": [data["relationships"][0]]}
    validate_archive(complete, expected_version="2.0", check_relationships=True)
    for document in data["annotated_docs"].values():
        validate(document, "OpenContractDocExport")
    for structural_set in data["structural_annotation_sets"].values():
        validate(structural_set, "StructuralAnnotationSetExport")


async def test_a_value_grounded_in_an_exported_pdf_is_importable_annotation_json(
    tmp_path,
) -> None:
    index = (await context(tmp_path, "nda.pdf")).index
    [span] = ground_value("it's information confidential. 2. Confidentiality", index)
    assert span.annotation_type == "TOKEN_LABEL"
    pages = as_json(span.annotation_json)
    assert list(pages) == ["0", "1"]
    for page in pages.values():
        validate(page, "OpenContractsSinglePageAnnotationType")
    # The whole value is what OpenContracts stores as an annotation's json.
    annotation = {
        "id": None,
        "annotationLabel": "Confidentiality Clause",
        "rawText": " ".join(page["rawText"] for page in pages.values()),
        "page": span.page,
        "annotation_json": pages,
        "parent_id": None,
        "annotation_type": span.annotation_type,
        "structural": False,
    }
    validate(annotation, "OpenContractsAnnotationPythonType")


async def test_a_value_grounded_in_an_exported_text_document_is_a_text_span(
    tmp_path,
) -> None:
    index = (await context(tmp_path, "notes.txt")).index
    [span] = ground_value("Jane Roe", index)
    assert span.annotation_type == "SPAN_LABEL"
    located = as_json(span.annotation_json)
    validate(located, "TextSpanData")
    assert (located["start"], located["end"]) == NOTES_SPAN
