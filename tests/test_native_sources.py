"""Native layers through every source, the engine, the runner and the CLI."""

from __future__ import annotations

import json
import re
import logging

import httpx
import pytest
from fake_opencontracts import TOKEN, FakeOpenContracts
from oc_export_fixture import (
    CONTENT,
    CORPUS_ID,
    LABELLED,
    PAWLS,
    SENTENCE,
    write_fieldsets,
    write_zip,
)
from scripted_llm import Answer, Call, ScriptedLLM

from oc_extract.cli import EXIT_ERROR, EXIT_OK, main
from oc_extract.engine import DocumentContext, EngineConfig
from oc_extract.models import Document
from oc_extract.runner import run_extraction
from oc_extract.sources import (
    BundleSource,
    DocumentSelection,
    OpenContractsGraphQLSource,
    SourceError,
)
from oc_extract.sources.bundle import Bundle, BundleAnnotation, BundleDocument
from oc_extract.sources.oc_export import OpenContractsExportSource

SECOND_SENTENCE = CONTENT.index(SENTENCE, CONTENT.index(SENTENCE) + 1)


def _bundle(**pdf: object) -> Bundle:
    first = LABELLED[0]
    return Bundle(
        documents=[
            BundleDocument(
                id="nda",
                title="Mutual NDA",
                file_type="application/pdf",
                text=CONTENT,
                corpus_ids=["c"],
                annotations=[
                    BundleAnnotation(
                        id="clause",
                        raw_text=first["rawText"],
                        page=first["page"],
                        label="Confidentiality Clause",
                        annotation_json=first["annotation_json"],
                        content_modalities=("TEXT",),
                        link_url="https://example.com/c",
                    )
                ],
                **({"pawls_file_content": PAWLS} | pdf),  # type: ignore[arg-type]
            ),
            BundleDocument(
                id="notes", file_type="text/plain", text="Plain notes.", corpus_ids=["c"]
            ),
        ]
    )


def _graphql(server: FakeOpenContracts) -> OpenContractsGraphQLSource:
    return OpenContractsGraphQLSource(
        "http://contracts.test",
        token=TOKEN,
        http_client=server.client(),
        media_transport=server.transport(),
        retry_backoff=0,
    )


async def _load(source, document_id: str, **kwargs) -> DocumentContext:
    [document] = await source.list_documents(
        DocumentSelection(document_ids=(document_id,))
    )
    return await DocumentContext.load(source, document, None, **kwargs)


# ----------------------------------------------------------------------
# GraphQL
# ----------------------------------------------------------------------


async def test_graphql_passes_native_fields_through_verbatim():
    server = FakeOpenContracts(_bundle())
    async with _graphql(server) as source:
        [document] = await source.list_documents(DocumentSelection(document_ids=("1",)))
        [annotation] = await source.get_annotations(document, None)
        layer = await source.get_pawls_pages(document)
    assert annotation.annotation_json == LABELLED[0]["annotation_json"]
    assert annotation.content_modalities == ("TEXT",)
    assert annotation.link_url == "https://example.com/c"
    # The server stores PAWLS compacted; the source returns it as stored.
    assert layer["v"] == 2 and len(layer["p"]) == len(PAWLS)


async def test_graphql_layer_places_pdf_annotations_by_token():
    server = FakeOpenContracts(_bundle())
    async with _graphql(server) as source:
        index = (await _load(source, "1")).index
    assert index.layout is not None
    [annotation] = index.annotations
    assert index.span(annotation.id) == (
        SECOND_SENTENCE,
        SECOND_SENTENCE + len(SENTENCE),
    )
    names = [name for name, _ in server.operations]
    assert "OcExtractDocumentPawls" in names


async def test_graphql_fetches_no_layer_for_other_types_or_when_disabled():
    server = FakeOpenContracts(_bundle())
    async with _graphql(server) as source:
        notes = await _load(source, "2")
        assert notes.index.layout is None
        assert "OcExtractDocumentPawls" not in [n for n, _ in server.operations]
        pdf = await _load(source, "1", layout=False)
        assert pdf.index.layout is None
        assert "OcExtractDocumentPawls" not in [n for n, _ in server.operations]


@pytest.mark.parametrize("file_type", ["application/pdf", "pdf", "PDF"])
async def test_graphql_fetches_the_layer_for_either_pdf_file_type(file_type):
    bundle = _bundle()
    bundle.documents[0].file_type = file_type
    server = FakeOpenContracts(bundle)
    async with _graphql(server) as source:
        assert (await _load(source, "1")).index.layout is not None


async def test_graphql_pdf_without_a_layer():
    server = FakeOpenContracts(_bundle(pawls_file_content=None))
    async with _graphql(server) as source:
        [document] = await source.list_documents(DocumentSelection(document_ids=("1",)))
        assert await source.get_pawls_pages(document) is None


class _BrokenLayer(FakeOpenContracts):
    def __init__(self, bundle: Bundle, response: httpx.Response) -> None:
        super().__init__(bundle)
        self.layer_response = response

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(".pawls"):
            self.requests.append(request)
            return self.layer_response
        return super().handler(request)


@pytest.mark.parametrize(
    "response, message",
    [
        (httpx.Response(500), "Fetching document layout failed (HTTP 500)"),
        (httpx.Response(200, content=b"{not json"), "not valid JSON"),
    ],
)
async def test_an_unreadable_layer_degrades_to_text_search(response, message, caplog):
    server = _BrokenLayer(_bundle(), response)
    async with _graphql(server) as source:
        [document] = await source.list_documents(DocumentSelection(document_ids=("1",)))
        with pytest.raises(SourceError, match=re.escape(message)):
            await source.get_pawls_pages(document)
        with caplog.at_level(logging.WARNING):
            context = await _load(source, "1")
    assert "No PAWLS layer for document" in caplog.text
    index = context.index
    assert index.layout is None and len(index) == 1  # nothing lost
    [annotation] = index.annotations
    assert index.span(annotation.id) is not None  # located by text


def test_graphql_annotation_json_sent_as_text_is_parsed():
    from oc_extract.sources.graphql import _annotation_json

    assert _annotation_json('{"start": 1, "end": 2}') == {"start": 1, "end": 2}
    assert _annotation_json("not json") is None
    assert _annotation_json([1]) is None
    assert _annotation_json({}) is None


# ----------------------------------------------------------------------
# Bundle
# ----------------------------------------------------------------------


async def test_bundle_layer_inline_or_by_path(tmp_path):
    inline = BundleSource(_bundle())
    assert await inline.get_pawls_pages(Document(id="nda")) == PAWLS
    assert await inline.get_pawls_pages(Document(id="notes")) is None

    (tmp_path / "nda.pawls").write_text(json.dumps(PAWLS), encoding="utf-8")
    by_path = BundleSource(
        _bundle(pawls_file_content=None, pawls_path="nda.pawls"), base_dir=tmp_path
    )
    assert await by_path.get_pawls_pages(Document(id="nda")) == PAWLS
    assert str(tmp_path) not in inline.checkpoint_identity()
    assert by_path.checkpoint_identity() != BundleSource(
        _bundle(pawls_file_content=None, pawls_path="nda.pawls"),
        base_dir=tmp_path / "elsewhere",
    ).checkpoint_identity()
    index = (await _load(by_path, "nda")).index
    assert index.layout is not None

    missing = BundleSource(
        _bundle(pawls_file_content=None, pawls_path="gone.pawls"), base_dir=tmp_path
    )
    with pytest.raises(SourceError, match="gone.pawls"):
        await missing.get_pawls_pages(Document(id="nda"))
    assert (await _load(missing, "nda")).index.layout is None


# ----------------------------------------------------------------------
# Runner and CLI
# ----------------------------------------------------------------------


async def test_records_carry_native_grounding(tmp_path):
    llm = ScriptedLLM(
        {
            "Which jurisdiction": [
                Call("search_annotations", {"query": "governed by the laws"}),
                Answer("the State of Delaware"),
            ]
        }
    )
    source = OpenContractsExportSource.from_paths(
        write_zip(tmp_path), write_fieldsets(tmp_path)
    )
    result = await run_extraction(
        source,
        fieldset_id="fs-nda",
        selection=DocumentSelection(corpus_id=CORPUS_ID, document_ids=("nda.pdf",)),
        output_dir=tmp_path / "out",
        config=EngineConfig(model=llm.model()),
    )
    [path] = result.files
    [row] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    [span] = row["grounding"]
    assert span["annotation_type"] == "TOKEN_LABEL" and span["page"] == 1
    assert span["annotation_json"]["1"]["rawText"] == "the State of Delaware."
    assert "102" in row["sources"]
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["config"]["layout"] is True


def test_cli_runs_an_export(tmp_path, capsys):
    export, fieldsets = write_zip(tmp_path), write_fieldsets(tmp_path)
    args = [
        "run", "--oc-export", str(export), "--fieldsets", str(fieldsets),
        "--fieldset", "fs-nda", "--corpus", CORPUS_ID, "--model", "test",
    ]
    assert main([*args, "--output-dir", str(tmp_path / "a")]) == EXIT_OK
    [path] = capsys.readouterr().out.split()
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    assert sorted(r["document_id"] for r in rows) == ["nda.pdf", "notes.txt"]

    assert main([*args, "--output-dir", str(tmp_path / "b"), "--no-layout"]) == EXIT_OK
    manifest = json.loads((tmp_path / "b" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"]["layout"] is False
    assert manifest["run_identity"]["source"].startswith("oc-export:")


def test_cli_export_needs_fieldsets(tmp_path, capsys):
    export = write_zip(tmp_path)
    assert main(
        ["fieldset", "--oc-export", str(export), "--fieldset", "fs-nda"]
    ) == EXIT_ERROR
    assert "--oc-export and --fieldsets go together" in capsys.readouterr().err
    assert main(
        [
            "fieldset", "--oc-export", str(export),
            "--fieldsets", str(write_fieldsets(tmp_path)), "--fieldset", "fs-nda",
        ]
    ) == EXIT_OK
    assert "NDA terms (fs-nda)" in capsys.readouterr().out
