"""An in-process OpenContracts server for integration tests.

GraphQL requests are *executed* by graphql-core against an SDL fixture taken
from the upstream server. Set ``OC_GRAPHQL_SCHEMA`` to exercise the same
client queries against another OpenContracts schema. Data
comes from a :class:`~oc_extract.sources.bundle.Bundle`, re-keyed to Relay
global IDs over integer primary keys the way the server exposes them.

Also modelled: JWT checking (bad token → GraphQL error payload, no token →
anonymous user who can see nothing), relay pagination, corpus-scoped
non-structural annotations, ``semanticSearch``, media URLs (relative,
same-origin or a foreign signed-storage host) and injected HTTP failures.
"""

from __future__ import annotations

import base64
import json
import os
import re
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx
from graphql import GraphQLSchema, build_schema, graphql_sync

from oc_extract.sources.bundle import Bundle, BundleDocument

SCHEMA_PATH = Path(
    os.environ.get(
        "OC_GRAPHQL_SCHEMA",
        Path(__file__).resolve().parent / "fixtures" / "opencontracts.graphql",
    )
)
API_HOST = "contracts.test"
STORAGE_HOST = "storage.test"
TOKEN = "jwt-for-tests"
#: The server's relay connection ceiling (``RELAY_CONNECTION_MAX_LIMIT``).
RELAY_MAX_LIMIT = 100
SemanticRanker = Callable[[BundleDocument, str], list[tuple[str, float]]]


@lru_cache(maxsize=1)
def golden_schema() -> GraphQLSchema:
    return build_schema(SCHEMA_PATH.read_text(encoding="utf-8"))


def gid(type_name: str, pk: int) -> str:
    return base64.b64encode(f"{type_name}:{pk}".encode()).decode()


def _pk(global_id: str | None, type_name: str) -> int | None:
    if not global_id:
        return None
    try:
        decoded = base64.b64decode(global_id).decode()
    except ValueError:
        return None
    prefix, _, pk = decoded.partition(":")
    return int(pk) if prefix == type_name and pk.isdigit() else None


def _cursor(offset: int) -> str:
    return base64.b64encode(f"arrayconnection:{offset}".encode()).decode()


def _offset(cursor: str | None) -> int:
    if not cursor:
        return 0
    return int(base64.b64decode(cursor).decode().split(":")[1]) + 1


def compact_pawls(pages: Any) -> Any:
    """The server's compact v2 PAWLS layout (``utils/compact_pawls.py``)."""
    if not isinstance(pages, list):
        return pages
    return {
        "v": 2,
        "p": [
            {
                "w": page["page"]["width"],
                "h": page["page"]["height"],
                "t": [
                    [t["x"], t["y"], t["width"], t["height"], t["text"]]
                    + ([{"p": t.get("image_path", "")}] if t.get("is_image") else [])
                    for t in page["tokens"]
                ],
            }
            for page in pages
        ],
    }


def word_overlap_ranker(
    document: BundleDocument, query: str
) -> list[tuple[str, float]]:
    """Default stand-in for vector search: Jaccard overlap of word sets."""
    query_words = set(re.findall(r"\w+", query.lower()))
    scored = []
    for annotation in document.annotations:
        words = set(re.findall(r"\w+", annotation.raw_text.lower()))
        if words and query_words:
            score = len(words & query_words) / len(words | query_words)
            if score:
                scored.append((annotation.id, score))
    return sorted(scored, key=lambda hit: -hit[1])


class FakeOpenContracts:
    def __init__(
        self,
        bundle: Bundle,
        *,
        text_url_style: str = "relative",
        semantic_ranker: SemanticRanker = word_overlap_ranker,
        page_cap: int | None = None,
    ) -> None:
        self.bundle = bundle
        self.text_url_style = text_url_style
        self.semantic_ranker = semantic_ranker
        self.page_cap = page_cap
        self.requests: list[httpx.Request] = []
        self.operations: list[tuple[str, dict[str, Any]]] = []
        #: HTTP status codes to answer with (FIFO) before behaving normally.
        self.fail_with: list[int] = []
        #: Document bundle ids whose annotation lookups raise a GraphQL error.
        self.broken_documents: set[str] = set()
        self.unreadable_corpora: set[str] = set()
        self.unreadable_documents: set[str] = set()
        self.relationship_lookups: dict[str, Any] = {}

        self._ids: dict[tuple[str, str], int] = {}
        self._docs = {d.id: d for d in bundle.documents}
        self._fieldsets = {f.id: f for f in bundle.fieldsets}
        self._extracts = {e.id: e for e in bundle.extracts}
        corpora = {c for d in bundle.documents for c in d.corpus_ids}
        corpora |= {e.corpus_id for e in bundle.extracts if e.corpus_id}
        self._corpora = sorted(corpora)

    # ------------------------------------------------------------------
    # Id mapping
    # ------------------------------------------------------------------

    def pk(self, type_name: str, bundle_id: str) -> int:
        key = (type_name, bundle_id)
        if key not in self._ids:
            self._ids[key] = len([k for k in self._ids if k[0] == type_name]) + 1
        return self._ids[key]

    def gid(self, type_name: str, bundle_id: str) -> str:
        return gid(type_name, self.pk(type_name, bundle_id))

    def _from_gid(self, type_name: str, global_id: str | None) -> str | None:
        pk = _pk(global_id, type_name)
        for (kind, bundle_id), value in self._ids.items():
            if kind == type_name and value == pk:
                return bundle_id
        return None

    def prime(self) -> None:
        """Assign every primary key up front so global ids are stable."""
        for fieldset in self.bundle.fieldsets:
            self.pk("FieldsetType", fieldset.id)
            for column in fieldset.columns:
                self.pk("ColumnType", column.id)
        for document in self.bundle.documents:
            self.pk("DocumentType", document.id)
            for annotation in document.annotations:
                self.pk("AnnotationType", annotation.id)
            for relationship in document.relationships:
                self.pk("RelationshipType", relationship.id)
        for corpus in self._corpora:
            self.pk("CorpusType", corpus)
        for extract in self.bundle.extracts:
            self.pk("ExtractType", extract.id)

    # ------------------------------------------------------------------
    # GraphQL object graph
    # ------------------------------------------------------------------

    def text_url(self, document: BundleDocument) -> str | None:
        if document.text is None:
            return None
        path = f"/media/documents/{self.pk('DocumentType', document.id)}.txt"
        if self.text_url_style == "relative":
            return path
        if self.text_url_style == "absolute":
            return f"http://{API_HOST}{path}"
        return f"https://{STORAGE_HOST}{path}?X-Amz-Signature=abc123"

    def pawls_url(self, document: BundleDocument) -> str | None:
        if document.pawls_file_content is None:
            return None
        return f"/media/documents/{self.pk('DocumentType', document.id)}.pawls"

    def _document(self, document: BundleDocument) -> dict[str, Any]:
        def all_annotations(_info: Any, corpusId: str | None = None, **_: Any):
            if document.id in self.broken_documents:
                raise RuntimeError("Annotation service unavailable")
            corpus = self._from_gid("CorpusType", corpusId)
            return [
                self._annotation(a)
                for a in document.annotations
                if a.corpus_id is None or a.corpus_id == corpus
            ]

        def all_relationships(_info: Any, corpusId: str | None = None, **_: Any):
            corpus = self._from_gid("CorpusType", corpusId)
            return [
                self._relationship(r)
                for r in document.relationships
                if r.corpus_id is None or r.corpus_id == corpus
            ]

        def all_doc_relationships(_info: Any, corpusId: str | None = None, **_: Any):
            corpus = self._from_gid("CorpusType", corpusId)
            return [
                {
                    "id": self.gid("DocumentRelationshipType", link.id),
                    "relationshipType": link.relationship_type,
                    "data": link.data,
                    "annotationLabel": (
                        {"text": link.label, "labelType": "DOC_TYPE_LABEL"} if link.label else None
                    ),
                    "sourceDocument": self._document(self._docs[link.source_document_id]),
                    "targetDocument": self._document(self._docs[link.target_document_id]),
                }
                for link in self.bundle.document_relationships
                if document.id in (link.source_document_id, link.target_document_id)
                and (link.corpus_id is None or link.corpus_id == corpus)
            ]

        return {
            "id": self.gid("DocumentType", document.id),
            "allRelationships": all_relationships,
            "allDocRelationships": all_doc_relationships,
            "title": document.title,
            "fileType": document.file_type or "application/pdf",
            "pageCount": document.page_count or 1,
            "txtExtractFile": lambda _info: self.text_url(document),
            "pawlsParseFile": lambda _info: self.pawls_url(document),
            "allAnnotations": all_annotations,
        }

    def _endpoints(self, annotation_ids: Sequence[str]) -> Callable[..., dict[str, Any]]:
        """A relay connection over annotation ids, capped like the server's."""

        def connection(_info: Any, first: int | None = None, after: str | None = None, **_: Any):
            start = _offset(after)
            size = min(first or RELAY_MAX_LIMIT, RELAY_MAX_LIMIT)
            page = list(annotation_ids)[start : start + size]
            return {
                "pageInfo": {
                    "hasNextPage": start + size < len(annotation_ids),
                    "endCursor": _cursor(start + len(page) - 1) if page else None,
                },
                "edges": [
                    {"node": {"id": self.gid("AnnotationType", i)}, "cursor": _cursor(start + n)}
                    for n, i in enumerate(page)
                ],
            }

        return connection

    def _relationship(self, relationship: Any) -> dict[str, Any]:
        self.relationship_lookups[relationship.id] = relationship
        return {
            "id": self.gid("RelationshipType", relationship.id),
            "structural": relationship.structural,
            "relationshipLabel": (
                {"text": relationship.label, "labelType": "RELATIONSHIP_LABEL"}
                if relationship.label
                else None
            ),
            "sourceAnnotations": self._endpoints(relationship.source_annotation_ids),
            "targetAnnotations": self._endpoints(relationship.target_annotation_ids),
        }

    def _annotation(self, annotation: Any) -> dict[str, Any]:
        return {
            "id": self.gid("AnnotationType", annotation.id),
            "rawText": annotation.raw_text,
            "page": annotation.page,
            "structural": annotation.structural,
            "annotationType": "SPAN_LABEL",
            "longDescription": annotation.long_description,
            "json": annotation.annotation_json,
            "linkUrl": annotation.link_url,
            "contentModalities": list(annotation.content_modalities) or None,
            "parent": (
                {"id": self.gid("AnnotationType", annotation.parent_id)}
                if annotation.parent_id
                else None
            ),
            "annotationLabel": (
                {"text": annotation.label, "labelType": "SPAN_LABEL"}
                if annotation.label
                else None
            ),
        }

    def _root(self) -> dict[str, Any]:
        def fieldset(_info: Any, id: str) -> dict[str, Any] | None:
            found = self._fieldsets.get(self._from_gid("FieldsetType", id) or "")
            if found is None:
                return None
            return {
                "id": self.gid("FieldsetType", found.id),
                "name": found.name,
                "description": found.description,
                "fullColumnList": [
                    {
                        "id": self.gid("ColumnType", c.id),
                        "name": c.name,
                        "query": c.query,
                        "matchText": c.match_text,
                        "mustContainText": c.must_contain_text,
                        "outputType": c.output_type,
                        "limitToLabel": c.limit_to_label,
                        "instructions": c.instructions,
                        "extractIsList": c.extract_is_list,
                        "isManualEntry": c.is_manual_entry,
                        "taskName": c.task_name,
                        "displayOrder": c.display_order,
                    }
                    for c in found.columns
                ],
            }

        def extract(_info: Any, id: str) -> dict[str, Any] | None:
            found = self._extracts.get(self._from_gid("ExtractType", id) or "")
            if found is None:
                return None
            return {
                "id": self.gid("ExtractType", found.id),
                "name": found.name,
                "fieldset": {"id": self.gid("FieldsetType", found.fieldset_id)},
                "corpus": (
                    {"id": self.gid("CorpusType", found.corpus_id)}
                    if found.corpus_id
                    else None
                ),
                "fullDocumentList": [
                    self._document(self._docs[d]) for d in found.document_ids
                ],
            }

        def document_page(corpus: str | None, **kwargs: Any) -> dict[str, Any]:
            matching = [
                d
                for d in self.bundle.documents
                if corpus in d.corpus_ids and d.id not in self.unreadable_documents
            ]
            start = _offset(kwargs.get("after"))
            size = min(kwargs.get("first") or len(matching), self.page_cap or 10**6)
            page = matching[start : start + size]
            return {
                "pageInfo": {
                    "hasNextPage": start + size < len(matching),
                    "endCursor": _cursor(start + len(page) - 1) if page else None,
                },
                "edges": [{"node": self._document(d)} for d in page],
            }

        def documents(_info: Any, inCorpusWithId: str | None = None, **kwargs: Any):
            # The root inCorpusWithId filter checks only document visibility.
            return document_page(self._from_gid("CorpusType", inCorpusWithId), **kwargs)

        def corpus(_info: Any, id: str) -> dict[str, Any] | None:
            corpus_id = self._from_gid("CorpusType", id)
            if corpus_id in self.unreadable_corpora:
                raise RuntimeError("Corpus matching query does not exist.")
            if corpus_id is None:
                return None
            return {
                "id": id,
                "documents": lambda _info, **kwargs: document_page(corpus_id, **kwargs),
            }

        def document(_info: Any, id: str | None = None) -> dict[str, Any] | None:
            found = self._docs.get(self._from_gid("DocumentType", id) or "")
            return (
                self._document(found)
                if found and found.id not in self.unreadable_documents
                else None
            )

        def relationship(_info: Any, id: str) -> dict[str, Any] | None:
            found = self.relationship_lookups.get(
                self._from_gid("RelationshipType", id) or ""
            )
            return self._relationship(found) if found else None

        def semantic_search(_info: Any, query: str, **kwargs: Any) -> list[dict]:
            found = self._docs.get(
                self._from_gid("DocumentType", kwargs.get("documentId")) or ""
            )
            if found is None:
                return []
            hits = self.semantic_ranker(found, query)[: kwargs.get("limit") or 50]
            return [
                {
                    "similarityScore": score,
                    "annotation": {"id": self.gid("AnnotationType", annotation_id)},
                }
                for annotation_id, score in hits
            ]

        return {
            "fieldset": fieldset,
            "extract": extract,
            "documents": documents,
            "corpus": corpus,
            "document": document,
            "relationship": relationship,
            "semanticSearch": semantic_search,
        }

    # ------------------------------------------------------------------
    # HTTP
    # ------------------------------------------------------------------

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.fail_with:
            return httpx.Response(self.fail_with.pop(0), text="upstream unavailable")
        if request.url.path.startswith("/media/documents/"):
            name = request.url.path.rsplit("/", 1)[1]
            pk = int(name.split(".")[0])
            for document in self.bundle.documents:
                if self.pk("DocumentType", document.id) != pk:
                    continue
                if name.endswith(".pawls"):
                    # The server stores PAWLS compacted.
                    return httpx.Response(
                        200, json=compact_pawls(document.pawls_file_content)
                    )
                return httpx.Response(200, content=(document.text or "").encode())
            return httpx.Response(404)
        if request.url.path != "/graphql/" or request.method != "POST":
            return httpx.Response(404)

        authorization = request.headers.get("Authorization")
        if authorization and authorization != f"Bearer {TOKEN}":
            return httpx.Response(
                200,
                json={
                    "data": None,
                    "errors": [{"message": "Error decoding signature"}],
                },
            )
        body = json.loads(request.content)
        name = re.search(r"query\s+(\w+)", body["query"])
        self.operations.append(
            (name.group(1) if name else "", body.get("variables") or {})
        )
        root = self._root() if authorization else self._anonymous_root()
        result = graphql_sync(
            golden_schema(),
            body["query"],
            root_value=root,
            variable_values=body.get("variables"),
        )
        payload: dict[str, Any] = {"data": result.data}
        if result.errors:
            payload["errors"] = [{"message": e.message} for e in result.errors]
        return httpx.Response(200, json=payload)

    def _anonymous_root(self) -> dict[str, Any]:
        # Private objects are invisible to anonymous users.
        return {key: (lambda *_a, **_k: None) for key in self._root()}

    def transport(self) -> httpx.MockTransport:
        self.prime()
        return httpx.MockTransport(self.handler)

    def client(self, **kwargs: Any) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=self.transport(), **kwargs)
