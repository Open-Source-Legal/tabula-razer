""":class:`DocumentSource` backed by the OpenContracts GraphQL API.

Uses only long-standing, public query fields of the upstream golden SDL
(``config/graphql/schema.graphql``):

* ``fieldset(id) { fullColumnList }`` — the columns to extract;
* ``corpus(id) { documents }`` / ``document(id)`` / ``extract(id)`` — the
  documents to run over;
* ``document { allAnnotations(corpusId:) }`` — structural *and*
  non-structural annotations, each with ``parent { id }`` for the hierarchy;
* ``document { txtExtractFile }`` — the plain-text extract (a media URL);
* ``document { pawlsParseFile }`` — for PDFs, the PAWLS token layer (a media
  URL) that annotations' native ``json`` positions refer to;
* ``document { allRelationships(corpusId:) }`` — annotation relationships,
  their endpoints paged through ``relationship(id:)`` past the server's
  100-node connection limit;
* ``document { allDocRelationships(corpusId:) }`` — links to other
  documents, with their ``data`` JSON;
* ``semanticSearch(documentId:, corpusId:)`` — optional vector retrieval.

Authentication uses the ``Authorization`` header (``Bearer`` JWT or ``KEY``
API key). Signed storage URLs are fetched through a credential-free transport.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from collections.abc import Sequence
from contextvars import ContextVar
from typing import Any

import httpx

from oc_extract.constants import (
    AUTH_SCHEMES,
    DEFAULT_AUTH_SCHEME,
    DEFAULT_EXTRACT_TASK_NAME,
    GRAPHQL_PAGE_SIZE,
    GRAPHQL_PATH,
    HTTP_MAX_REDIRECTS,
    HTTP_MAX_RETRIES,
    HTTP_RETRY_BACKOFF_SECONDS,
    HTTP_RETRY_STATUS_CODES,
    HTTP_TIMEOUT_SECONDS,
    OC_SUBTREE_GROUP_LABEL,
    RELATIONSHIP_ENDPOINT_PAGE_SIZE,
    SEMANTIC_SEARCH_MAX_LIMIT,
)
from oc_extract.layout import RawPawls, is_pdf_file_type
from oc_extract.models import (
    Annotation,
    Column,
    Document,
    DocumentRelationship,
    ExtractTarget,
    Fieldset,
    Relationship,
)
from oc_extract.sources.base import (
    DocumentSelection,
    DocumentSource,
    NotFoundError,
    SourceError,
    SourcePermissionError,
)

logger = logging.getLogger(__name__)

_DOCUMENT_FIELDS = "id title fileType pageCount"

_MEDIA_REQUEST = ContextVar("oc_extract_media_request", default=False)


def _public_http_log(_record: logging.LogRecord) -> bool:
    return not _MEDIA_REQUEST.get()


# HTTPX logs request URLs, and HTTP Core can log response headers such as
# Location. Suppress those records only in the task making a media request.
for _logger_name in (
    "httpx",
    "httpcore.connection",
    "httpcore.http11",
    "httpcore.http2",
    "httpcore.proxy",
    "httpcore.socks",
    "hpack.hpack",
):
    logging.getLogger(_logger_name).addFilter(_public_http_log)

FIELDSET_QUERY = """
query OcExtractFieldset($id: ID!) {
  fieldset(id: $id) {
    id
    name
    description
    fullColumnList {
      id name query matchText mustContainText outputType limitToLabel
      instructions extractIsList isManualEntry taskName displayOrder
    }
  }
}
"""

EXTRACT_QUERY = f"""
query OcExtractExtract($id: ID!) {{
  extract(id: $id) {{
    id
    name
    fieldset {{ id }}
    corpus {{ id }}
    fullDocumentList {{ {_DOCUMENT_FIELDS} }}
  }}
}}
"""

CORPUS_DOCUMENTS_QUERY = f"""
query OcExtractCorpusDocuments($corpusId: ID!, $first: Int!, $after: String) {{
  corpus(id: $corpusId) {{
    documents(first: $first, after: $after) {{
      pageInfo {{ hasNextPage endCursor }}
      edges {{ node {{ {_DOCUMENT_FIELDS} }} }}
    }}
  }}
}}
"""

CORPUS_ACCESS_QUERY = """
query OcExtractCorpusAccess($corpusId: ID!) {
  corpus(id: $corpusId) { id }
}
"""

DOCUMENT_TEXT_QUERY = """
query OcExtractDocumentText($documentId: ID!) {
  document(id: $documentId) { txtExtractFile }
}
"""

DOCUMENT_PAWLS_QUERY = """
query OcExtractDocumentPawls($documentId: ID!) {
  document(id: $documentId) { pawlsParseFile }
}
"""

ANNOTATIONS_QUERY = """
query OcExtractAnnotations($documentId: ID!, $corpusId: ID) {
  document(id: $documentId) {
    id
    allAnnotations(corpusId: $corpusId) {
      id rawText page structural annotationType longDescription
      json linkUrl contentModalities
      parent { id }
      annotationLabel { text labelType }
    }
  }
}
"""

_ENDPOINTS = "pageInfo { hasNextPage endCursor } edges { node { id } }"

RELATIONSHIPS_QUERY = f"""
query OcExtractRelationships($documentId: ID!, $corpusId: ID, $first: Int!) {{
  document(id: $documentId) {{
    id
    allRelationships(corpusId: $corpusId) {{
      id structural
      relationshipLabel {{ text }}
      sourceAnnotations(first: $first) {{ {_ENDPOINTS} }}
      targetAnnotations(first: $first) {{ {_ENDPOINTS} }}
    }}
  }}
}}
"""

RELATIONSHIP_ENDPOINTS_QUERIES = {
    field: f"""
query OcExtractRelationshipEndpoints($id: ID!, $first: Int!, $after: String) {{
  relationship(id: $id) {{ {field}(first: $first, after: $after) {{ {_ENDPOINTS} }} }}
}}
"""
    for field in ("sourceAnnotations", "targetAnnotations")
}

DOCUMENT_RELATIONSHIPS_QUERY = """
query OcExtractDocumentRelationships($documentId: ID!, $corpusId: String) {
  document(id: $documentId) {
    id
    allDocRelationships(corpusId: $corpusId) {
      id relationshipType data
      annotationLabel { text }
      sourceDocument { id title }
      targetDocument { id title }
    }
  }
}
"""

SEMANTIC_SEARCH_QUERY = """
query OcExtractSemanticSearch(
  $query: String!, $documentId: ID, $corpusId: ID, $limit: Int
) {
  semanticSearch(
    query: $query, documentId: $documentId, corpusId: $corpusId, limit: $limit
  ) {
    similarityScore
    annotation { id }
  }
}
"""

_NOT_FOUND_MARKERS = ("does not exist", "not found", "matching query")
_PERMISSION_CODES = frozenset({"FORBIDDEN", "UNAUTHENTICATED", "PERMISSION_DENIED"})


def to_global_id(type_name: str, value: str) -> str:
    """Accept a Relay global id as-is; encode a bare numeric primary key."""
    value = str(value).strip()
    if value.isdigit():
        return base64.b64encode(f"{type_name}:{value}".encode()).decode()
    return value


def graphql_endpoint(api_url: str) -> str:
    """``https://host`` / ``https://host/graphql`` → ``https://host/graphql/``."""
    base = api_url.strip().rstrip("/")
    if base.endswith(GRAPHQL_PATH.rstrip("/")):
        return base + "/"
    return base + GRAPHQL_PATH


def _origin(url: httpx.URL) -> tuple[str, str, int | None]:
    return url.scheme, url.host, url.port


def _document(node: dict[str, Any]) -> Document:
    return Document(
        id=node["id"],
        title=node.get("title"),
        file_type=node.get("fileType"),
        page_count=node.get("pageCount"),
    )


def _column(node: dict[str, Any]) -> Column:
    return Column(
        id=node["id"],
        name=node.get("name") or "",
        query=node.get("query"),
        match_text=node.get("matchText"),
        must_contain_text=node.get("mustContainText"),
        limit_to_label=node.get("limitToLabel"),
        instructions=node.get("instructions"),
        output_type=node.get("outputType") or "str",
        extract_is_list=bool(node.get("extractIsList")),
        is_manual_entry=bool(node.get("isManualEntry")),
        task_name=node.get("taskName") or DEFAULT_EXTRACT_TASK_NAME,
        display_order=node.get("displayOrder") or 0,
    )


def _annotation_json(value: Any) -> dict[str, Any] | None:
    """The native position as stored; ``GenericScalar`` may send it as text."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    return value if isinstance(value, dict) and value else None


def _annotation(node: dict[str, Any]) -> Annotation:
    label = node.get("annotationLabel") or {}
    parent = node.get("parent") or {}
    return Annotation(
        id=node["id"],
        raw_text=node.get("rawText") or "",
        page=node.get("page") or 0,
        structural=bool(node.get("structural")),
        label=label.get("text"),
        label_type=label.get("labelType"),
        annotation_type=node.get("annotationType"),
        parent_id=parent.get("id"),
        long_description=node.get("longDescription"),
        annotation_json=_annotation_json(node.get("json")),
        content_modalities=tuple(
            m for m in node.get("contentModalities") or () if isinstance(m, str)
        ),
        link_url=node.get("linkUrl"),
    )


class OpenContractsGraphQLSource(DocumentSource):
    """Read fieldsets, documents and annotations from an OpenContracts server."""

    supports_semantic_search = True

    def __init__(
        self,
        api_url: str,
        *,
        token: str | None = None,
        auth_scheme: str = DEFAULT_AUTH_SCHEME,
        http_client: httpx.AsyncClient | None = None,
        media_transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = HTTP_TIMEOUT_SECONDS,
        max_retries: int = HTTP_MAX_RETRIES,
        retry_backoff: float = HTTP_RETRY_BACKOFF_SECONDS,
        page_size: int = GRAPHQL_PAGE_SIZE,
        semantic_search: bool = True,
    ) -> None:
        if auth_scheme not in AUTH_SCHEMES:
            raise ValueError(f"auth_scheme must be one of {', '.join(AUTH_SCHEMES)}")
        endpoint = httpx.URL(graphql_endpoint(api_url))
        if (
            endpoint.scheme not in ("http", "https")
            or not endpoint.host
            or endpoint.userinfo
            or endpoint.query
            or endpoint.fragment
        ):
            raise ValueError(
                "api_url must be an HTTP(S) URL without credentials, query or fragment."
            )
        self.endpoint = str(endpoint)
        self._media_base = endpoint.copy_with(path="/")
        self._origin = _origin(endpoint)
        self._auth_headers = (
            {"Authorization": f"{auth_scheme} {token}"} if token else {}
        )
        self._owns_client = http_client is None
        self._http = http_client or httpx.AsyncClient(timeout=timeout)
        self._media = httpx.AsyncClient(
            timeout=timeout, transport=media_transport, trust_env=False
        )
        self._max_retries = max_retries
        self._retry_backoff = retry_backoff
        self._page_size = page_size
        self.supports_semantic_search = semantic_search

    def checkpoint_identity(self) -> str:
        return f"graphql:{self.endpoint}"

    def canonical_corpus_id(self, corpus_id: str) -> str:
        return to_global_id("CorpusType", corpus_id)

    # ------------------------------------------------------------------
    # Transport
    # ------------------------------------------------------------------

    async def _request(
        self, method: str, url: httpx.URL, *, media: bool, **kwargs: Any
    ) -> httpx.Response:
        authenticated = _origin(url) == self._origin
        request = (
            self._http.build_request(method, url, headers=self._auth_headers, **kwargs)
            if authenticated
            else httpx.Request(method, url)
        )
        for _ in range(HTTP_MAX_REDIRECTS + 1):
            if request.url.scheme not in ("http", "https") or request.url.userinfo:
                raise SourceError("Invalid HTTP URL for GraphQL or document text.")
            if authenticated:
                response = await self._http.send(request, follow_redirects=False)
            else:
                # A raw Request bypasses default headers and stored cookies.
                response = await self._media.send(
                    request, auth=None, follow_redirects=False
                )
            redirect = response.next_request
            if redirect is None:
                return response
            if _origin(redirect.url) != self._origin:
                if not media:
                    raise SourceError("GraphQL endpoint redirected to another origin.")
                authenticated = False
            request = redirect if authenticated else httpx.Request("GET", redirect.url)
        raise SourceError("Too many redirects while fetching GraphQL or document text.")

    async def _send(
        self,
        method: str,
        url: httpx.URL,
        *,
        media: bool = False,
        private_response: bool = False,
        media_label: str = "document text",
        **kwargs: Any,
    ) -> httpx.Response:
        redact = media or private_response
        target = media_label if redact else str(url)
        attempt = 0
        while True:
            try:
                log_token = _MEDIA_REQUEST.set(redact)
                try:
                    response = await self._request(method, url, media=media, **kwargs)
                finally:
                    _MEDIA_REQUEST.reset(log_token)
            except httpx.TransportError as exc:
                if attempt >= self._max_retries:
                    if redact:
                        raise SourceError(
                            f"Fetching {media_label} failed ({type(exc).__name__})."
                        ) from None
                    raise SourceError(f"{method} {target} failed: {exc}") from exc
            else:
                if (
                    response.status_code not in HTTP_RETRY_STATUS_CODES
                    or attempt >= self._max_retries
                ):
                    return self._check_status(
                        response, redact=redact, media_label=media_label
                    )
            delay = self._retry_backoff * (2**attempt)
            attempt += 1
            logger.warning("Retrying %s %s in %.1fs", method, target, delay)
            await asyncio.sleep(delay)

    @staticmethod
    def _check_status(
        response: httpx.Response, *, redact: bool, media_label: str = "document text"
    ) -> httpx.Response:
        if redact:
            if not response.is_success:
                raise SourceError(
                    f"Fetching {media_label} failed (HTTP {response.status_code})."
                )
            return response
        if response.status_code in (401, 403):
            raise SourcePermissionError(
                f"Authentication failed ({response.status_code}) for "
                f"{response.request.url}: check the token and auth scheme."
            )
        if response.status_code == 404:
            raise NotFoundError(f"Not found: {response.request.url}")
        if response.is_error:
            raise SourceError(
                f"HTTP {response.status_code} from {response.request.url}: "
                f"{response.text[:500]}"
            )
        return response

    async def execute(
        self,
        query: str,
        variables: dict[str, Any] | None = None,
        *,
        private_response: bool = False,
    ) -> dict[str, Any]:
        """Run a GraphQL operation and return its ``data``; errors raise."""
        response = await self._send(
            "POST",
            httpx.URL(self.endpoint),
            private_response=private_response,
            json={"query": query, "variables": variables or {}},
        )
        try:
            payload = response.json()
        except ValueError as exc:
            if private_response:
                raise SourceError(
                    "GraphQL text URL lookup returned invalid JSON."
                ) from None
            raise SourceError(
                f"Non-JSON response from {self.endpoint}: {response.text[:200]}"
            ) from exc
        errors = payload.get("errors") or []
        if errors:
            if private_response:
                raise SourceError("GraphQL text URL lookup failed.") from None
            messages = "; ".join(str(e.get("message", e)) for e in errors)
            if any(
                (e.get("extensions") or {}).get("code") in _PERMISSION_CODES
                for e in errors
            ):
                raise SourcePermissionError(f"GraphQL access denied: {messages}")
            if any(m in messages.lower() for m in _NOT_FOUND_MARKERS):
                raise NotFoundError(messages)
            raise SourceError(f"GraphQL error: {messages}")
        data = payload.get("data")
        if not isinstance(data, dict):
            raise SourceError("GraphQL response carried no data")
        return data

    # ------------------------------------------------------------------
    # DocumentSource
    # ------------------------------------------------------------------

    async def get_fieldset(self, fieldset_id: str) -> Fieldset:
        data = await self.execute(
            FIELDSET_QUERY, {"id": to_global_id("FieldsetType", fieldset_id)}
        )
        node = data.get("fieldset")
        if not node:
            raise NotFoundError(f"Fieldset {fieldset_id} not found")
        return Fieldset(
            id=node["id"],
            name=node.get("name") or "",
            description=node.get("description") or "",
            columns=tuple(_column(c) for c in node.get("fullColumnList") or [] if c),
        )

    async def get_extract(self, extract_id: str) -> ExtractTarget:
        data = await self.execute(
            EXTRACT_QUERY, {"id": to_global_id("ExtractType", extract_id)}
        )
        node = data.get("extract")
        if not node:
            raise NotFoundError(f"Extract {extract_id} not found")
        return ExtractTarget(
            id=node["id"],
            name=node.get("name") or "",
            fieldset_id=node["fieldset"]["id"],
            corpus_id=(node.get("corpus") or {}).get("id"),
            documents=tuple(
                _document(d) for d in node.get("fullDocumentList") or [] if d
            ),
        )

    async def list_documents(self, selection: DocumentSelection) -> list[Document]:
        corpus_id = (
            self.canonical_corpus_id(selection.corpus_id)
            if selection.corpus_id
            else None
        )
        if selection.document_ids:
            if corpus_id:
                data = await self.execute(CORPUS_ACCESS_QUERY, {"corpusId": corpus_id})
                if data.get("corpus") is None:
                    raise NotFoundError(f"Corpus {selection.corpus_id} not found")
            return await self._documents_by_id(selection.document_ids)
        assert corpus_id is not None  # guaranteed by DocumentSelection
        documents: list[Document] = []
        cursor: str | None = None
        while True:
            data = await self.execute(
                CORPUS_DOCUMENTS_QUERY,
                {"corpusId": corpus_id, "first": self._page_size, "after": cursor},
            )
            corpus = data.get("corpus")
            if corpus is None:
                raise NotFoundError(f"Corpus {selection.corpus_id} not found")
            connection = corpus.get("documents") or {}
            documents.extend(
                _document(edge["node"])
                for edge in connection.get("edges") or []
                if edge and edge.get("node")
            )
            page_info = connection.get("pageInfo") or {}
            if not page_info.get("hasNextPage"):
                return documents
            cursor = page_info.get("endCursor")

    async def _documents_by_id(self, document_ids: Sequence[str]) -> list[Document]:
        # Alias-batch ``document(id:)`` lookups: one round trip per page.
        global_ids = [to_global_id("DocumentType", i) for i in document_ids]
        documents: list[Document] = []
        for offset in range(0, len(global_ids), self._page_size):
            batch = global_ids[offset : offset + self._page_size]
            variables = {f"id{n}": gid for n, gid in enumerate(batch)}
            params = ", ".join(f"$id{n}: ID!" for n in range(len(batch)))
            fields = " ".join(
                f"d{n}: document(id: $id{n}) {{ {_DOCUMENT_FIELDS} }}"
                for n in range(len(batch))
            )
            data = await self.execute(
                f"query OcExtractDocuments({params}) {{ {fields} }}", variables
            )
            missing = [batch[n] for n in range(len(batch)) if not data.get(f"d{n}")]
            if missing:
                raise NotFoundError(f"Documents not found: {', '.join(missing)}")
            documents.extend(_document(data[f"d{n}"]) for n in range(len(batch)))
        return documents

    async def get_document_text(self, document: Document) -> str:
        data = await self.execute(
            DOCUMENT_TEXT_QUERY, {"documentId": document.id}, private_response=True
        )
        node = data.get("document")
        if node is None:
            raise NotFoundError(f"Document {document.id} not found")
        text_url = node.get("txtExtractFile")
        if not text_url:
            return ""
        try:
            response = await self._send(
                "GET", self._media_base.join(text_url), media=True
            )
        except (httpx.InvalidURL, httpx.RequestError, TypeError, ValueError):
            raise SourceError("Invalid request while fetching document text.") from None
        return response.content.decode("utf-8", errors="replace")

    async def get_pawls_pages(self, document: Document) -> RawPawls | None:
        # The server derives only a PDF's text layer from its tokens.
        if not is_pdf_file_type(document.file_type):
            return None
        data = await self.execute(
            DOCUMENT_PAWLS_QUERY, {"documentId": document.id}, private_response=True
        )
        node = data.get("document")
        if node is None:
            raise NotFoundError(f"Document {document.id} not found")
        pawls_url = node.get("pawlsParseFile")
        if not pawls_url:
            return None
        try:
            response = await self._send(
                "GET",
                self._media_base.join(pawls_url),
                media=True,
                media_label="document layout",
            )
        except (httpx.InvalidURL, httpx.RequestError, TypeError, ValueError):
            raise SourceError(
                "Invalid request while fetching document layout."
            ) from None
        try:
            layer: RawPawls = json.loads(response.content)
        except ValueError:
            raise SourceError("Document layout (PAWLS) is not valid JSON.") from None
        return layer

    async def get_annotations(
        self, document: Document, corpus_id: str | None
    ) -> list[Annotation]:
        data = await self.execute(
            ANNOTATIONS_QUERY,
            {
                "documentId": document.id,
                "corpusId": (
                    self.canonical_corpus_id(corpus_id) if corpus_id else None
                ),
            },
        )
        node = data.get("document")
        if not node:
            raise NotFoundError(f"Document {document.id} not found")
        return [_annotation(a) for a in node.get("allAnnotations") or [] if a]

    async def get_relationships(
        self, document: Document, corpus_id: str | None
    ) -> list[Relationship]:
        """The document's relationships, with every endpoint.

        ``OC_SUBTREE_GROUP`` rows are skipped: the server derives them from
        the parent links and ``OC_PARENT_CHILD`` rows read here directly, and
        paging their up to 500 descendants each would dominate the load.
        """
        data = await self.execute(
            RELATIONSHIPS_QUERY,
            {
                "documentId": document.id,
                "corpusId": (
                    self.canonical_corpus_id(corpus_id) if corpus_id else None
                ),
                "first": RELATIONSHIP_ENDPOINT_PAGE_SIZE,
            },
        )
        node = data.get("document")
        if not node:
            raise NotFoundError(f"Document {document.id} not found")
        relationships: list[Relationship] = []
        for raw in node.get("allRelationships") or []:
            if not raw:
                continue
            label = (raw.get("relationshipLabel") or {}).get("text")
            if label == OC_SUBTREE_GROUP_LABEL:
                continue
            relationships.append(
                Relationship(
                    id=raw["id"],
                    label=label,
                    source_annotation_ids=await self._endpoints(
                        raw["id"], "sourceAnnotations", raw.get("sourceAnnotations")
                    ),
                    target_annotation_ids=await self._endpoints(
                        raw["id"], "targetAnnotations", raw.get("targetAnnotations")
                    ),
                    structural=bool(raw.get("structural")),
                )
            )
        return relationships

    async def get_document_relationships(
        self, document: Document, corpus_id: str | None
    ) -> list[DocumentRelationship]:
        data = await self.execute(
            DOCUMENT_RELATIONSHIPS_QUERY,
            {
                "documentId": document.id,
                "corpusId": (
                    self.canonical_corpus_id(corpus_id) if corpus_id else None
                ),
            },
        )
        node = data.get("document")
        if not node:
            raise NotFoundError(f"Document {document.id} not found")
        links: list[DocumentRelationship] = []
        for raw in node.get("allDocRelationships") or []:
            source = (raw or {}).get("sourceDocument") or {}
            target = (raw or {}).get("targetDocument") or {}
            if not raw or not source.get("id") or not target.get("id"):
                continue
            links.append(
                DocumentRelationship(
                    id=raw["id"],
                    relationship_type=raw.get("relationshipType") or "RELATIONSHIP",
                    label=(raw.get("annotationLabel") or {}).get("text"),
                    source_document_id=source["id"],
                    target_document_id=target["id"],
                    source_document_title=source.get("title"),
                    target_document_title=target.get("title"),
                    data=raw.get("data"),
                )
            )
        return links

    async def _endpoints(
        self, relationship_id: str, field: str, connection: Any
    ) -> tuple[str, ...]:
        ids: list[str] = []
        cursors: set[str] = set()
        while True:
            connection = connection or {}
            ids.extend(
                edge["node"]["id"]
                for edge in connection.get("edges") or []
                if edge and edge.get("node")
            )
            page = connection.get("pageInfo") or {}
            if not page.get("hasNextPage"):
                return tuple(dict.fromkeys(ids))
            cursor = page.get("endCursor")
            if not cursor or cursor in cursors:
                raise SourceError(
                    f"Relationship {relationship_id}: {field} paging did not advance."
                )
            cursors.add(cursor)
            data = await self.execute(
                RELATIONSHIP_ENDPOINTS_QUERIES[field],
                {
                    "id": relationship_id,
                    "first": RELATIONSHIP_ENDPOINT_PAGE_SIZE,
                    "after": cursor,
                },
            )
            relationship = data.get("relationship")
            if not relationship:
                raise SourceError(f"Relationship {relationship_id} not found")
            connection = relationship.get(field)

    async def semantic_search(
        self,
        document: Document,
        query: str,
        *,
        corpus_id: str | None,
        limit: int,
    ) -> list[tuple[str, float]]:
        if not self.supports_semantic_search:
            return await super().semantic_search(
                document, query, corpus_id=corpus_id, limit=limit
            )
        data = await self.execute(
            SEMANTIC_SEARCH_QUERY,
            {
                "query": query,
                "documentId": document.id,
                "corpusId": (
                    self.canonical_corpus_id(corpus_id) if corpus_id else None
                ),
                "limit": max(1, min(limit, SEMANTIC_SEARCH_MAX_LIMIT)),
            },
        )
        return [
            (hit["annotation"]["id"], float(hit.get("similarityScore") or 0.0))
            for hit in data.get("semanticSearch") or []
            if hit and hit.get("annotation")
        ]

    async def aclose(self) -> None:
        try:
            await self._media.aclose()
        finally:
            if self._owns_client:
                await self._http.aclose()
