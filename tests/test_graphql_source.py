"""``OpenContractsGraphQLSource`` against the fake server (real SDL execution)."""

from __future__ import annotations

import base64

import httpx
import pytest
from fake_opencontracts import API_HOST, STORAGE_HOST, TOKEN, FakeOpenContracts

from oc_extract.constants import DEFAULT_EXTRACT_TASK_NAME
from oc_extract.sources import (
    DocumentSelection,
    NotFoundError,
    OpenContractsGraphQLSource,
    SourceError,
)
from oc_extract.sources.graphql import graphql_endpoint, to_global_id

API_URL = f"http://{API_HOST}"


def source_for(server: FakeOpenContracts, **kwargs) -> OpenContractsGraphQLSource:
    kwargs.setdefault("token", TOKEN)
    kwargs.setdefault("retry_backoff", 0)
    kwargs.setdefault("media_transport", server.transport())
    return OpenContractsGraphQLSource(API_URL, http_client=server.client(), **kwargs)


@pytest.mark.parametrize(
    "given, expected",
    [
        ("https://oc.example.com", "https://oc.example.com/graphql/"),
        ("https://oc.example.com/", "https://oc.example.com/graphql/"),
        ("https://oc.example.com/graphql", "https://oc.example.com/graphql/"),
        ("https://oc.example.com/graphql/", "https://oc.example.com/graphql/"),
        ("https://oc.example.com/api/graphql", "https://oc.example.com/api/graphql/"),
    ],
)
def test_endpoint_normalisation(given, expected):
    assert graphql_endpoint(given) == expected


def test_numeric_ids_become_relay_ids_and_global_ids_pass_through():
    encoded = to_global_id("FieldsetType", "12")
    assert base64.b64decode(encoded) == b"FieldsetType:12"
    assert to_global_id("FieldsetType", encoded) == encoded


@pytest.mark.parametrize("scheme", ["Basic", "Automation"])
def test_unknown_auth_scheme_is_rejected(scheme):
    with pytest.raises(ValueError, match="auth_scheme"):
        OpenContractsGraphQLSource(API_URL, auth_scheme=scheme)


async def test_fieldset_columns_by_numeric_pk(fake_server):
    async with source_for(fake_server) as source:
        fieldset = await source.get_fieldset("1")
    assert fieldset.id == fake_server.gid("FieldsetType", "fs-nda")
    assert fieldset.name == "NDA Key Terms"
    by_name = {c.name: c for c in fieldset.columns}
    assert by_name["Parties"].extract_is_list is True
    assert by_name["Governing Law"].match_text.startswith("the State of New York|||")
    assert by_name["Reviewer Notes"].is_manual_entry is True
    assert by_name["Term (Years)"].task_name == DEFAULT_EXTRACT_TASK_NAME
    assert by_name["Clause Risk Score"].task_name == "myfirm.tasks.risk_score_task"
    request = fake_server.requests[0]
    assert request.headers["Authorization"] == f"Bearer {TOKEN}"
    assert request.url.path == "/graphql/"


async def test_corpus_documents_are_paginated(bundle):
    server = FakeOpenContracts(bundle, page_cap=1)
    async with source_for(server, page_size=1) as source:
        documents = await source.list_documents(
            DocumentSelection(corpus_id=server.gid("CorpusType", "corpus-ndas"))
        )
    assert [d.title for d in documents] == [
        "Acme / Globex Mutual NDA",
        "Initech Supplier NDA",
    ]
    assert all(d.text_url is None for d in documents)
    pages = [v for name, v in server.operations if name == "OcExtractCorpusDocuments"]
    assert [p["after"] is None for p in pages] == [True, False]


async def test_corpus_listing_requires_corpus_and_document_read(fake_server):
    fake_server.unreadable_corpora.add("corpus-ndas")
    async with source_for(fake_server) as source:
        # The document is readable on its own.
        assert await source.list_documents(DocumentSelection(document_ids=("1",)))
        for selection in (
            DocumentSelection(corpus_id="1"),
            DocumentSelection(corpus_id="1", document_ids=("1",)),
        ):
            with pytest.raises(
                NotFoundError, match="Corpus matching query does not exist"
            ):
                await source.list_documents(selection)
        fake_server.unreadable_corpora.clear()
        fake_server.unreadable_documents.add("doc-initech")
        docs = await source.list_documents(DocumentSelection(corpus_id="1"))
    assert [doc.id for doc in docs] == [
        fake_server.gid("DocumentType", "doc-acme-globex")
    ]


async def test_documents_by_id_are_alias_batched(fake_server):
    ids = [
        fake_server.gid("DocumentType", d) for d in ("doc-initech", "doc-acme-globex")
    ]
    async with source_for(fake_server, page_size=1) as source:
        documents = await source.list_documents(
            DocumentSelection(document_ids=tuple(ids))
        )
        assert [d.id for d in documents] == ids
        with pytest.raises(NotFoundError, match="Documents not found"):
            await source.list_documents(DocumentSelection(document_ids=("999",)))
    batches = [n for n, _ in fake_server.operations if n == "OcExtractDocuments"]
    assert len(batches) == 3


async def test_annotations_carry_hierarchy_labels_and_corpus_scope(fake_server):
    async with source_for(fake_server) as source:
        [document] = await source.list_documents(DocumentSelection(document_ids=("1",)))
        scoped = await source.get_annotations(
            document, fake_server.gid("CorpusType", "corpus-ndas")
        )
        unscoped = await source.get_annotations(document, None)
    by_id = {a.id: a for a in scoped}
    clause = by_id[fake_server.gid("AnnotationType", "a-gl-clause")]
    assert clause.structural is False
    assert clause.label == "Governing Law Clause"
    assert clause.parent_id == fake_server.gid("AnnotationType", "a-s3-1")
    title = by_id[fake_server.gid("AnnotationType", "a-title")]
    assert title.parent_id is None and title.structural is True
    assert clause.id not in {a.id for a in unscoped}
    assert len(unscoped) == len(scoped) - 1


async def test_relative_text_url_is_fetched_with_auth(fake_server):
    async with source_for(fake_server) as source:
        [document] = await source.list_documents(DocumentSelection(document_ids=("1",)))
        text = await source.get_document_text(document)
    assert text.startswith("MUTUAL NON-DISCLOSURE AGREEMENT")
    media = fake_server.requests[-1]
    assert (media.url.host, media.url.path) == (API_HOST, "/media/documents/1.txt")
    assert media.headers["Authorization"] == f"Bearer {TOKEN}"


async def test_signed_storage_urls_never_receive_the_token(bundle):
    server = FakeOpenContracts(bundle, text_url_style="signed")
    async with source_for(server) as source:
        [document] = await source.list_documents(DocumentSelection(document_ids=("1",)))
        assert "Effective Date" in await source.get_document_text(document)
    media = server.requests[-1]
    assert media.url.host == STORAGE_HOST
    assert "Authorization" not in media.headers


@pytest.mark.parametrize("auth_kind", ["default_header", "client_auth"])
@pytest.mark.parametrize("via_redirect", [False, True])
async def test_storage_isolated_from_injected_client_credentials(
    bundle, auth_kind, via_redirect
):
    class ClientAuth(httpx.Auth):
        def auth_flow(self, request):
            request.headers["Authorization"] = f"Bearer {TOKEN}"
            yield request

    server = FakeOpenContracts(
        bundle, text_url_style="relative" if via_redirect else "signed"
    )
    signed_url = f"https://{STORAGE_HOST}/media/documents/1.txt?X-Amz-Signature=abc123"
    server.prime()

    def api(request):
        assert request.url.host == API_HOST
        assert request.headers["Authorization"] == f"Bearer {TOKEN}"
        assert request.headers["X-Client-Key"] == "fixture-key"
        if request.url.path.startswith("/media/"):
            return httpx.Response(302, headers={"Location": signed_url})
        return server.handler(request)

    downloads = []

    def storage(request):
        downloads.append(request)
        return httpx.Response(200, text="signed document")

    headers = {"X-Client-Key": "fixture-key"}
    if auth_kind == "default_header":
        headers["Authorization"] = f"Bearer {TOKEN}"
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(api),
        headers=headers,
        auth=ClientAuth() if auth_kind == "client_auth" else None,
        cookies={"session": "fixture-cookie"},
        follow_redirects=True,
    ) as client:
        async with OpenContractsGraphQLSource(
            API_URL, http_client=client, media_transport=httpx.MockTransport(storage)
        ) as source:
            [document] = await source.list_documents(
                DocumentSelection(document_ids=("1",))
            )
            assert await source.get_document_text(document) == "signed document"
        assert not client.is_closed
    [request] = downloads
    assert str(request.url) == signed_url
    assert {"authorization", "cookie", "x-client-key"}.isdisjoint(request.headers)


async def test_text_url_is_issued_at_document_load(bundle):
    server = FakeOpenContracts(bundle, text_url_style="signed")
    issued = []
    downloaded = []
    tick = 1

    def issue(document):
        issued.append(tick)
        return f"https://{STORAGE_HOST}/doc?signature=valid-at-{tick}"

    def storage(request):
        downloaded.append(request.url.params["signature"])
        return httpx.Response(
            200 if downloaded[-1] == f"valid-at-{tick}" else 403, text="fresh"
        )

    server.text_url = issue
    async with source_for(
        server, media_transport=httpx.MockTransport(storage)
    ) as source:
        [document] = await source.list_documents(DocumentSelection(document_ids=("1",)))
        assert issued == []
        tick = 2
        assert await source.get_document_text(document) == "fresh"
    assert issued == [2]
    assert downloaded == ["valid-at-2"]


async def test_documents_without_text_return_empty(fake_server):
    async with source_for(fake_server) as source:
        [document] = await source.list_documents(DocumentSelection(document_ids=("2",)))
        assert await source.get_document_text(document) == ""


async def test_extract_target(fake_server):
    async with source_for(fake_server) as source:
        target = await source.get_extract("1")
    assert target.fieldset_id == fake_server.gid("FieldsetType", "fs-nda")
    assert target.corpus_id == fake_server.gid("CorpusType", "corpus-ndas")
    assert [d.title for d in target.documents] == ["Acme / Globex Mutual NDA"]


async def test_semantic_search_is_scoped_to_document_and_corpus(fake_server):
    async with source_for(fake_server) as source:
        [document] = await source.list_documents(DocumentSelection(document_ids=("1",)))
        hits = await source.semantic_search(
            document, "laws of the State of Delaware", corpus_id="1", limit=1000
        )
    assert hits[0][0] == fake_server.gid("AnnotationType", "a-gl-clause")
    name, variables = fake_server.operations[-1]
    assert name == "OcExtractSemanticSearch"
    assert variables["documentId"] == document.id
    assert variables["corpusId"] == fake_server.gid("CorpusType", "corpus-ndas")
    assert variables["limit"] == 200  # clamped to the server maximum


async def test_semantic_search_can_be_disabled(fake_server):
    async with source_for(fake_server, semantic_search=False) as source:
        assert source.supports_semantic_search is False
        with pytest.raises(NotImplementedError):
            await source.semantic_search(None, "q", corpus_id=None, limit=1)


async def test_transient_failures_are_retried(fake_server):
    fake_server.fail_with = [503, 502]
    async with source_for(fake_server) as source:
        fieldset = await source.get_fieldset("1")
    assert fieldset.name == "NDA Key Terms"
    assert len(fake_server.requests) == 3


async def test_retries_are_bounded(fake_server):
    fake_server.fail_with = [503] * 10
    async with source_for(fake_server, max_retries=2) as source:
        with pytest.raises(SourceError, match="HTTP 503"):
            await source.get_fieldset("1")
    assert len(fake_server.requests) == 3


async def test_transport_errors_are_retried_then_raised():
    attempts = []

    def refuse(request):
        attempts.append(request)
        raise httpx.ConnectError("connection refused", request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(refuse))
    async with OpenContractsGraphQLSource(
        API_URL, http_client=client, max_retries=1, retry_backoff=0
    ) as source:
        with pytest.raises(SourceError, match="connection refused"):
            await source.get_fieldset("1")
    assert len(attempts) == 2


async def test_auth_failures(fake_server):
    async with source_for(fake_server, token="forged") as source:
        with pytest.raises(SourceError, match="Error decoding signature"):
            await source.get_fieldset("1")
    # Anonymous callers see nothing — reported as not found, as the server does.
    async with source_for(fake_server, token=None) as source:
        with pytest.raises(NotFoundError):
            await source.get_fieldset("1")
    assert "Authorization" not in fake_server.requests[-1].headers


@pytest.mark.parametrize("status", [401, 403])
async def test_http_auth_rejections(fake_server, status):
    fake_server.fail_with = [status]
    async with source_for(fake_server) as source:
        with pytest.raises(SourceError, match="Authentication failed"):
            await source.get_fieldset("1")


async def test_graphql_and_payload_errors(fake_server):
    fake_server.broken_documents.add("doc-acme-globex")
    async with source_for(fake_server) as source:
        [document] = await source.list_documents(DocumentSelection(document_ids=("1",)))
        with pytest.raises(SourceError, match="Annotation service unavailable"):
            await source.get_annotations(document, None)
        with pytest.raises(SourceError, match="Cannot query field"):
            await source.execute("query { fieldset(id: 1) { nope } }")
        with pytest.raises(NotFoundError):
            await source.get_extract("999")

    def html(request):
        return httpx.Response(200, text="<html>login</html>")

    client = httpx.AsyncClient(transport=httpx.MockTransport(html))
    async with OpenContractsGraphQLSource(API_URL, http_client=client) as source:
        with pytest.raises(SourceError, match="Non-JSON"):
            await source.get_fieldset("1")
