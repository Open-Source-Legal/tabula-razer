"""Document sources: where fieldsets, documents and annotations come from."""

from oc_extract.sources.base import (
    DocumentSelection,
    DocumentSource,
    NotFoundError,
    SourceError,
)
from oc_extract.sources.bundle import Bundle, BundleSource
from oc_extract.sources.graphql import OpenContractsGraphQLSource
from oc_extract.sources.oc_export import OpenContractsExportSource

__all__ = [
    "Bundle",
    "BundleSource",
    "DocumentSelection",
    "DocumentSource",
    "NotFoundError",
    "OpenContractsExportSource",
    "OpenContractsGraphQLSource",
    "SourceError",
]
