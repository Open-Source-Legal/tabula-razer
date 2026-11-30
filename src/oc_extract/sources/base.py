"""The contract an "OpenContracts-compatible API" must satisfy.

A source surfaces fieldsets, documents, document text and annotations —
structural and non-structural, linked by ``parent_id`` into hierarchies.
Relationships, semantic search and the PAWLS token layer are optional. Anything that can
implement these few methods (the OpenContracts GraphQL API, a static export,
another document store) can feed the extraction runner.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from types import TracebackType

from oc_extract.layout import RawPawls
from oc_extract.models import (
    Annotation,
    Document,
    DocumentRelationship,
    ExtractTarget,
    Fieldset,
    Relationship,
)


class SourceError(RuntimeError):
    """The source failed to answer (transport, auth or server error)."""


class SourcePermissionError(SourceError, PermissionError):
    """The source explicitly denied access."""


class NotFoundError(SourceError):
    """The requested object does not exist or is not visible to the caller.

    Mirrors the server's IDOR-safe contract: "missing" and "forbidden" are
    indistinguishable.
    """


@dataclass(frozen=True)
class DocumentSelection:
    """Which documents to run over.

    ``corpus_id`` alone selects every document in the corpus;
    ``document_ids`` alone (or with ``corpus_id`` for corpus-scoped
    annotations) selects specific documents.
    """

    corpus_id: str | None = None
    document_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.corpus_id and not self.document_ids:
            raise ValueError("Select a corpus, one or more documents, or both.")


class DocumentSource(abc.ABC):
    """Async access to an OpenContracts-compatible document store."""

    #: Whether :meth:`semantic_search` is implemented.
    supports_semantic_search: bool = False

    def checkpoint_identity(self) -> str | None:
        """Stable identifier for this store, without credentials.

        Sources that support resuming across runs must override this method.
        """
        return None

    def canonical_corpus_id(self, corpus_id: str) -> str:
        """Normalize equivalent corpus IDs for this source."""
        return corpus_id

    @abc.abstractmethod
    async def get_fieldset(self, fieldset_id: str) -> Fieldset:
        """The fieldset and its columns, in configured order."""

    @abc.abstractmethod
    async def get_extract(self, extract_id: str) -> ExtractTarget:
        """The fieldset, corpus and documents of an existing extract."""

    async def list_extract_ids(self) -> list[str]:
        """Ids of the extracts this source knows, in a stable order.

        Optional: a source that cannot enumerate its extracts returns ``[]``.
        """
        return []

    @abc.abstractmethod
    async def list_documents(self, selection: DocumentSelection) -> list[Document]:
        """Documents matching ``selection`` that the caller can read."""

    @abc.abstractmethod
    async def get_document_text(self, document: Document) -> str:
        """The plain-text extract, or ``""`` when the document has none."""

    @abc.abstractmethod
    async def get_annotations(
        self, document: Document, corpus_id: str | None
    ) -> list[Annotation]:
        """All annotations of the document (structural and non-structural).

        ``corpus_id`` scopes non-structural annotations, which belong to a
        corpus; structural annotations are shared across corpora.
        """

    async def get_relationships(
        self, document: Document, corpus_id: str | None
    ) -> list[Relationship]:
        """Relationships with an endpoint among the document's annotations.

        Optional; scoped like :meth:`get_annotations`. Raise ``SourceError``
        if they exist but cannot be read; the document is then indexed
        without them.
        """
        return []

    async def get_document_relationships(
        self, document: Document, corpus_id: str | None
    ) -> list[DocumentRelationship]:
        """Links between this document and others, with their ``data``.

        Optional; raise ``SourceError`` if they exist but cannot be read.
        """
        return []

    async def get_pawls_pages(self, document: Document) -> RawPawls | None:
        """The document's PAWLS token layer, or ``None`` when it has none.

        Either stored form: the v1 page list or the compact v2 object. With it,
        PDF annotations positioned by token are placed exactly and grounded
        values carry bounding boxes. Raise ``SourceError`` if the layer exists
        but cannot be read; the document is then indexed without it.
        """
        return None

    async def semantic_search(
        self,
        document: Document,
        query: str,
        *,
        corpus_id: str | None,
        limit: int,
    ) -> list[tuple[str, float]]:
        """Return ``(annotation_id, similarity)`` pairs, best first.

        Raise ``SourceError`` for operational failures and ``PermissionError``
        for access denials. Approval exceptions should propagate unchanged.
        """
        raise NotImplementedError(f"{type(self).__name__} has no semantic search")

    async def aclose(self) -> None:
        """Release network resources. Safe to call more than once."""

    async def __aenter__(self) -> DocumentSource:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()
