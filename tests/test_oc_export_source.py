"""Reading an OpenContracts corpus export natively, without losing anything."""

from __future__ import annotations

import json

import pytest
from oc_export_fixture import (
    CONTENT,
    CORPUS_ID,
    LABELLED,
    NOTES,
    NOTES_SPAN,
    PAWLS,
    SENTENCE,
    SENTENCE_RAW,
    STRUCTURAL,
    export_data,
    write_fieldsets,
    write_zip,
)

from oc_extract.engine import DocumentContext
from oc_extract.grounding import ground_value
from oc_extract.layout import consolidate_text, iter_token_refs
from oc_extract.sources.base import DocumentSelection, NotFoundError, SourceError
from oc_extract.sources.oc_export import OpenContractsExportSource


@pytest.fixture
def source(tmp_path) -> OpenContractsExportSource:
    return OpenContractsExportSource.from_paths(
        write_zip(tmp_path), write_fieldsets(tmp_path)
    )


async def _nda(source: OpenContractsExportSource, *, layout: bool = True):
    [document] = await source.list_documents(
        DocumentSelection(document_ids=("nda.pdf",))
    )
    return await DocumentContext.load(source, document, CORPUS_ID, layout=layout)


async def test_reads_zip_directory_and_data_json_alike(tmp_path):
    fieldsets = write_fieldsets(tmp_path)
    (tmp_path / "unzipped").mkdir()
    (tmp_path / "unzipped" / "data.json").write_text(json.dumps(export_data()), encoding="utf-8")
    sources = [
        OpenContractsExportSource.from_paths(write_zip(tmp_path), fieldsets),
        OpenContractsExportSource.from_paths(tmp_path / "unzipped", fieldsets),
        OpenContractsExportSource.from_paths(
            tmp_path / "unzipped" / "data.json", fieldsets
        ),
    ]
    identities = {s.checkpoint_identity() for s in sources}
    assert len(identities) == 1 and identities.pop().startswith("oc-export:")
    for source in sources:
        documents = await source.list_documents(DocumentSelection(corpus_id=CORPUS_ID))
        assert [d.id for d in documents] == ["nda.pdf", "notes.txt"]
        assert documents[0].title == "Mutual NDA"
        assert documents[0].file_type == "application/pdf"
        assert documents[0].page_count == 2


async def test_every_annotation_survives_with_its_native_fields(source):
    [document] = await source.list_documents(DocumentSelection(document_ids=("nda.pdf",)))
    annotations = await source.get_annotations(document, CORPUS_ID)
    assert [a.id for a in annotations] == [
        *(raw["id"] for raw in LABELLED),
        *(raw["id"] for raw in STRUCTURAL),
    ]
    by_id = {a.id: a for a in annotations}
    for raw in [*LABELLED, *STRUCTURAL]:
        annotation = by_id[raw["id"]]
        assert annotation.raw_text == raw["rawText"]
        assert annotation.page == raw["page"]
        assert annotation.annotation_json == raw["annotation_json"]  # verbatim
        assert annotation.parent_id == raw["parent_id"]
        assert annotation.structural is raw["structural"]
        assert annotation.annotation_type == "TOKEN_LABEL"
        assert annotation.long_description == raw.get("long_description")
        assert annotation.link_url == raw.get("link_url")
        assert annotation.content_modalities == tuple(raw.get("content_modalities", ()))
    # Labelled annotations name their label by primary key, structural ones
    # by text; both resolve to the label name and type.
    assert by_id["101"].label == "Confidentiality Clause"
    assert by_id["101"].label_type == "TOKEN_LABEL"
    assert by_id["102"].label == "Governing Law Clause"
    assert by_id["s-1"].label == "Section Header"
    assert by_id["s-1"].label_type is None  # not in this corpus's label set
    assert await source.get_document_text(document) == CONTENT
    assert await source.get_pawls_pages(document) == PAWLS


async def test_token_annotations_land_exactly_where_they_point(source):
    context = await _nda(source)
    index = context.index
    assert index.text == CONTENT and not index.text_is_synthetic
    assert index.layout is not None
    assert len(index) == len(LABELLED) + len(STRUCTURAL)  # none dropped
    for annotation in index.annotations:
        start, end = index.span(annotation.id)
        refs = sorted(iter_token_refs(annotation.annotation_json))
        first_page, first_token = refs[0]
        last_page, last_token = refs[-1]
        first_word = PAWLS[first_page]["tokens"][first_token]["text"]
        last_word = PAWLS[last_page]["tokens"][last_token]["text"]
        # Whole words at both ends: nothing clipped.
        assert index.text[start:].startswith(consolidate_text(first_word))
        assert index.text[:end].endswith(consolidate_text(last_word))

    sentence_on_page_0 = CONTENT.index(SENTENCE)
    sentence_on_page_1 = CONTENT.index(SENTENCE, sentence_on_page_0 + 1)
    # 101 marks the second occurrence of a repeated sentence.
    assert index.span("101") == (
        sentence_on_page_1,
        sentence_on_page_1 + len(SENTENCE),
    )
    # 103's OCR'd rawText matches nothing in the text, yet its tokens place it.
    assert index.span("103") == (
        sentence_on_page_0,
        sentence_on_page_0 + len(SENTENCE),
    )
    assert [a.id for a in index.ancestors("s-3-p")] == ["s-3"]
    # The parser's paragraphs keep ´ in rawText; the layer still places them.
    assert SENTENCE_RAW in index.get("s-2-p").raw_text
    start, end = index.span("s-2-p")
    assert index.text[start:end] == consolidate_text(index.get("s-2-p").raw_text)


async def test_without_the_layer_text_search_misplaces_and_loses(source):
    """What the native positions fix: the same export with ``layout=False``."""
    index = (await _nda(source, layout=False)).index
    assert index.layout is None
    sentence_on_page_0 = CONTENT.index(SENTENCE)
    assert index.span("101")[0] == sentence_on_page_0  # the wrong occurrence
    assert index.span("103") is None  # OCR'd rawText: never found
    assert index.span("s-1-p") is None  # rawText keeps ´: never found
    assert index.span("s-2-p") is None


async def test_grounded_values_carry_whole_token_boxes(source):
    index = (await _nda(source)).index
    [span] = ground_value("the State of Delaware", index, ["102"])
    assert span.match_type == "exact"
    assert span.annotation_ids[:2] == ["102", "s-3-p"]
    assert span.annotation_type == "TOKEN_LABEL"
    assert span.page == 1
    [page] = span.annotation_json.values()
    tokens = [PAWLS[1]["tokens"][r["tokenIndex"]] for r in page["tokensJsons"]]
    # "Delaware." is one token: the match ends mid-token, the box does not.
    assert page["rawText"] == "the State of Delaware."
    assert [r["tokenIndex"] for r in page["tokensJsons"]] == [20, 21, 22, 23]
    # PlasmaPDF's box: the tokens' hull plus capped margins on every side.
    top, bottom = min(t["y"] for t in tokens), max(t["y"] + t["height"] for t in tokens)
    left, right = min(t["x"] for t in tokens), max(t["x"] + t["width"] for t in tokens)
    vertical = min(0.1 * (bottom - top) / 2, 1)
    horizontal = min(0.1 * (right - left) / 2, 5)
    assert page["bounds"] == {
        "top": top - vertical,
        "bottom": bottom + vertical,
        "left": left - horizontal,
        "right": right + horizontal,
    }
    assert span.page_sizes == {"1": {"width": 612.0, "height": 792.0}}


async def test_a_value_crossing_pages_keeps_both_pages(source):
    index = (await _nda(source)).index
    value = "it's information confidential. 2. Confidentiality"
    [span] = ground_value(value, index)
    assert span.page == 0
    pages = span.annotation_json
    assert list(pages) == ["0", "1"]
    assert pages["0"]["rawText"] == "it's information confidential."
    assert pages["1"]["rawText"] == "2. Confidentiality"


async def test_text_documents_use_their_character_spans(source):
    [document] = await source.list_documents(
        DocumentSelection(document_ids=("notes.txt",))
    )
    context = await DocumentContext.load(source, document, CORPUS_ID)
    index = context.index
    assert index.layout is None and index.text == NOTES
    assert index.span("201") == NOTES_SPAN
    assert index.get("201").label == "Party"
    [span] = ground_value("Jane Roe", index)
    assert span.annotation_type == "SPAN_LABEL"
    assert span.page is None
    assert span.annotation_json == {
        "start": NOTES_SPAN[0],
        "end": NOTES_SPAN[1],
        "text": "Jane Roe",
    }


async def test_structural_set_supplies_text_and_layer_when_the_document_lacks_them(
    tmp_path,
):
    data = export_data()
    doc = data["annotated_docs"]["nda.pdf"]
    doc["content"] = ""
    doc["pawls_file_content"] = []
    source = OpenContractsExportSource(data, [])
    [document] = await source.list_documents(DocumentSelection(document_ids=("nda.pdf",)))
    assert await source.get_document_text(document) == CONTENT
    assert await source.get_pawls_pages(document) == PAWLS


async def test_selection_and_lookups(source):
    with pytest.raises(NotFoundError, match="holds corpus '7'"):
        await source.list_documents(DocumentSelection(corpus_id="8"))
    with pytest.raises(NotFoundError):
        await source.list_documents(DocumentSelection(document_ids=("missing.pdf",)))
    # The corpus article is skipped by corpus runs but can be named.
    [readme] = await source.list_documents(
        DocumentSelection(corpus_id=CORPUS_ID, document_ids=("Readme.CAML",))
    )
    assert readme.file_type == "text/markdown"
    assert await source.get_pawls_pages(readme) is None
    assert await source.get_annotations(readme, None) == []
    fieldset = await source.get_fieldset("fs-nda")
    assert [c.name for c in fieldset.columns] == ["Governing Law"]
    with pytest.raises(NotFoundError):
        await source.get_fieldset("nope")
    with pytest.raises(NotFoundError, match="carry no extracts"):
        await source.get_extract("1")


def test_minimal_and_malformed_exports(tmp_path):
    source = OpenContractsExportSource(
        {"annotated_docs": {"a.pdf": {"labelled_text": ["junk", {"rawText": "x"}]}}},
        [],
    )
    assert source.corpus_id == "corpus"
    assert source.checkpoint_identity() is None
    with pytest.raises(SourceError, match="annotated_docs"):
        OpenContractsExportSource({"version": "2.0"}, [])

    fieldsets = write_fieldsets(tmp_path)
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{", encoding="utf-8")
    with pytest.raises(SourceError, match="not valid JSON"):
        OpenContractsExportSource.from_paths(bad_json, fieldsets)
    not_object = tmp_path / "list.json"
    not_object.write_text("[]", encoding="utf-8")
    with pytest.raises(SourceError, match="not a JSON object"):
        OpenContractsExportSource.from_paths(not_object, fieldsets)
    empty_zip = tmp_path / "empty.zip"
    import zipfile

    with zipfile.ZipFile(empty_zip, "w") as archive:
        archive.writestr("other.txt", "")
    with pytest.raises(SourceError, match="no data.json"):
        OpenContractsExportSource.from_paths(empty_zip, fieldsets)
    with pytest.raises(SourceError, match="Cannot read export"):
        OpenContractsExportSource.from_paths(tmp_path / "missing", fieldsets)
    with pytest.raises(SourceError, match="Cannot load fieldsets"):
        OpenContractsExportSource.from_paths(write_zip(tmp_path), bad_json)


async def test_annotation_without_id_gets_a_stable_one():
    source = OpenContractsExportSource(
        {
            "annotated_docs": {
                "a.pdf": {
                    "labelled_text": [
                        {"rawText": "x", "page": -1, "content_modalities": "TEXT"}
                    ]
                }
            }
        },
        [],
    )
    [document] = await source.list_documents(DocumentSelection(document_ids=("a.pdf",)))
    [annotation] = await source.get_annotations(document, None)
    assert annotation.id == "a.pdf#labelled-0"
    assert annotation.page == 0 and annotation.content_modalities == ()
    assert annotation.label is None and annotation.annotation_json is None


def test_fieldsets_file_shapes(tmp_path):
    from oc_extract.sources.oc_export import load_fieldsets

    one = FIELDSET = {"id": "f", "name": "F", "columns": []}
    for shape in ({"fieldsets": [one]}, [one], FIELDSET):
        path = write_fieldsets(tmp_path, shape)
        assert [f.id for f in load_fieldsets(path)] == ["f"]


async def test_token_layers_are_held_as_text_until_needed(source):
    # No parsed PAWLS tree is retained: only minified JSON text per layer.
    assert all("pawls_file_content" not in doc for doc in source._docs.values())
    assert all("pawls_file_content" not in s for s in source._sets.values())
    assert all(isinstance(layer, str) for layer in source._layers.values())
    [document] = await source.list_documents(DocumentSelection(document_ids=("nda.pdf",)))
    first, second = await source.get_pawls_pages(document), await source.get_pawls_pages(document)
    assert first == second == PAWLS and first is not second


async def test_a_pdf_takes_the_text_its_tokens_derive_like_the_importer():
    # V1 exports can carry placeholder content for a PDF; the server's
    # importer replaces it with the text derived from the token layer.
    data = export_data()
    data["annotated_docs"]["nda.pdf"]["content"] = "I am not a real doc!"
    source = OpenContractsExportSource(data, [])
    context = await _nda(source)
    assert context.index.text == CONTENT
    assert context.index.layout is not None
    assert context.index.span("101") is not None


async def test_text_layers_from_other_plasmapdf_versions_still_align():
    """Older server text layers fold curly quotes and end with a newline."""
    from oc_extract.index import DocumentIndex
    from oc_extract.layout import LayoutIndex

    data = export_data()
    doc = data["annotated_docs"]["nda.pdf"]
    doc["pawls_file_content"][1]["tokens"][13]["text"] = "Agreement’s"
    source = OpenContractsExportSource(data, [])
    [document] = await source.list_documents(DocumentSelection(document_ids=("nda.pdf",)))
    derived = await source.get_document_text(document)
    stored = derived.replace("’", "'") + "\n"
    layout = LayoutIndex.from_pawls(await source.get_pawls_pages(document))
    annotations = await source.get_annotations(document, None)
    index = DocumentIndex(document, annotations, stored, layout=layout)
    assert index.layout is not None and index.text is stored
    start, end = index.span("102")
    assert "Agreement's" in index.text[start:end]


@pytest.mark.skipif(
    not __import__("os").environ.get("OC_EXPORT_FIXTURE"),
    reason="set OC_EXPORT_FIXTURE to a real OpenContracts corpus export",
)
async def test_a_real_export_round_trips_every_token_annotation(tmp_path):
    """E.g. ``OC_EXPORT_FIXTURE=.../opencontractserver/tests/fixtures/Test_Corpus_EXPORT.zip``."""
    import os

    from oc_extract.layout import expand_pawls_pages

    source = OpenContractsExportSource.from_paths(
        os.environ["OC_EXPORT_FIXTURE"], write_fieldsets(tmp_path, [])
    )
    checked = 0
    for document in await source.list_documents(
        DocumentSelection(corpus_id=source.corpus_id)
    ):
        context = await DocumentContext.load(source, document, None)
        index = context.index
        if index.layout is None:
            continue
        pages = expand_pawls_pages(await source.get_pawls_pages(document))
        for annotation in index.annotations:
            refs = {
                (p, i)
                for p, i in iter_token_refs(annotation.annotation_json)
                if pages[p]["tokens"][i]["text"]
            }
            if not refs:
                continue
            segments = index.segments(annotation.id)
            covered = " ".join(index.text[s:e] for s, e in segments)
            assert " ".join(covered.split()) == " ".join(
                consolidate_text(annotation.raw_text).split()
            )
            start, end = index.span(annotation.id)
            projected = index.native_location(start, end).annotation_json
            back = {
                (r["pageIndex"], r["tokenIndex"])
                for entry in projected.values()
                for r in entry["tokensJsons"]
                if pages[r["pageIndex"]]["tokens"][r["tokenIndex"]]["text"]
            }
            assert back >= refs  # every referenced word comes back
            # and any other word only from the gap of a non-adjacent annotation
            assert len(index.segments(annotation.id)) > 1 or back == refs
            checked += 1
    assert checked
