"""Agent tools over a :class:`~oc_extract.index.DocumentIndex`.

Every tool is read-only and scoped to the one document being extracted.
Tools that surface annotations record their ids on the run's deps; those
become the record's ``sources`` (the server's ``Datacell.sources``).

Operational failures (e.g. the server's semantic search erroring) come back
to the model as an error payload rather than aborting the run, matching the
server's tool fault-tolerance contract (issue #820).

:func:`build_tools` assembles one of two toolsets. The legacy one is the
0.1.0b2 toolset, unchanged. The multi-hop one adds ``find_definition``,
``resolve_reference``, ``search_text``, ``read_table`` and ``calculate``,
lets ``get_subtree_text`` continue a truncated read, ranks definitions
first in keyword search, and enforces a column's ``limit_to_label`` and
``must_contain_text`` on what the search tools return.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Iterable
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic_ai import RunContext, Tool

from oc_extract.calc import CalculationError, Number, evaluate
from oc_extract.constants import (
    DEFAULT_OUTLINE_DEPTH,
    DEFAULT_SEARCH_LIMIT,
    DEFAULT_SIMILARITY_TOP_K,
    DEFAULT_TEXT_SEARCH_LIMIT,
    MAX_ANNOTATION_TEXT_CHARS,
    MAX_DEFINITION_HITS,
    MAX_REFERENCE_HITS,
    MAX_REFERENCE_TEXT_CHARS,
    MAX_SEARCH_LIMIT,
    MAX_SUBTREE_TEXT_CHARS,
    MAX_RELATIONSHIP_DATA_CHARS,
    MAX_TABLE_CHARS,
    MAX_TABLE_ROWS,
    MAX_TEXT_SEARCH_LIMIT,
    MAX_TEXT_SEARCH_MATCH_CHARS,
    MAX_TEXT_SLICE_CHARS,
    PROTOCOL_LEGACY,
    PROTOCOL_MULTI_HOP,
    RELATIONSHIP_SOURCE,
    SECTION_PATH_SNIPPET_CHARS,
    TEXT_SEARCH_CONTEXT_CHARS,
    TOOL_SNIPPET_CHARS,
)
from oc_extract.index import DocumentIndex, TextSearchError
from oc_extract.models import Annotation
from oc_extract.sources.base import SourceError

logger = logging.getLogger(__name__)

#: ``(query, limit) -> [(annotation_id, similarity)]`` bound to one document.
SemanticSearchFn = Callable[[str, int], Awaitable[list[tuple[str, float]]]]


@dataclass
class ExtractionDeps:
    """Per-run state shared by the tools."""

    index: DocumentIndex
    semantic_search: SemanticSearchFn | None = None
    similarity_top_k: int = DEFAULT_SIMILARITY_TOP_K
    cited_annotation_ids: list[str] = field(default_factory=list)
    read_annotations: list[str] = field(default_factory=list)
    #: The column's ``limit_to_label`` / ``must_contain_text``, which the
    #: multi-hop search tools enforce.
    limit_to_label: str | None = None
    must_contain_text: str | None = None
    #: ``(expression, result)`` of every successful ``calculate`` call.
    calculations: list[tuple[str, Number]] = field(default_factory=list)

    def scope(self) -> frozenset[str] | None:
        """Annotation ids the column's constraints allow, ``None`` if free."""
        return self.index.scope(self.limit_to_label, self.must_contain_text)

    def scope_note(self) -> str:
        """What the active constraints are, for a tool result."""
        parts = []
        if self.limit_to_label and self.index.scope(self.limit_to_label) is not None:
            parts.append(f"labelled {self.limit_to_label!r}")
        if self.must_contain_text:
            parts.append(f"in a section containing {self.must_contain_text!r}")
        return "This field only considers content " + " and ".join(parts) + "."

    def grounding_annotation_ids(self) -> list[str]:
        """Prefer the most recent direct reads over search snippets."""
        return list(
            dict.fromkeys(
                [*reversed(self.read_annotations), *self.cited_annotation_ids]
            )
        )

    def cite(self, annotation_ids: Iterable[str]) -> None:
        """Record citations, de-duplicated, first-seen order."""
        for annotation_id in annotation_ids:
            if annotation_id not in self.cited_annotation_ids:
                self.cited_annotation_ids.append(annotation_id)


def _clip(text: str, limit: int) -> tuple[str, bool]:
    text = text.strip()
    if len(text) <= limit:
        return text, False
    return text[:limit].rstrip() + "...", True


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(value, high))


def _summary(
    index: DocumentIndex, annotation: Annotation, score: float | None = None
) -> dict[str, Any]:
    text, truncated = _clip(annotation.raw_text, TOOL_SNIPPET_CHARS)
    summary: dict[str, Any] = {
        "annotation_id": annotation.id,
        "text": text,
        "label": annotation.label,
        "page": annotation.page,
        "structural": annotation.structural,
        "parent_id": annotation.parent_id,
        "child_count": len(index.children(annotation.id)),
    }
    if truncated:
        summary["truncated"] = True
    section_path = [
        _clip(ancestor.raw_text, SECTION_PATH_SNIPPET_CHARS)[0]
        for ancestor in index.ancestors(annotation.id)
    ]
    if section_path:
        summary["section_path"] = section_path
    relationship_count = len(index.relationships_of(annotation.id))
    if relationship_count:
        summary["relationship_count"] = relationship_count
    if score is not None:
        summary["score"] = round(score, 4)
    return summary


def _unknown(annotation_id: str) -> dict[str, str]:
    return {
        "error": f"No annotation with id {annotation_id!r} in this document. "
        "Use ids returned by the search or outline tools."
    }


async def search_annotations(
    ctx: RunContext[ExtractionDeps],
    query: str,
    structural: bool | None = None,
    label: str | None = None,
    limit: int = DEFAULT_SEARCH_LIMIT,
) -> list[dict[str, Any]]:
    """Keyword search over the document's annotations, best match first.

    Each hit includes its annotation id, text snippet, label, page, parent id,
    number of children and the headings of the sections it sits in.

    Args:
        query: Words or a phrase to look for.
        structural: True for the document's own structure (sections,
            headings, paragraphs), False for labels people or analyzers
            added, omit for both.
        label: Only annotations whose label contains this text.
        limit: Maximum number of hits to return.
    """
    index = ctx.deps.index
    hits = index.search(
        query,
        structural=structural,
        label=label,
        limit=_clamp(limit, 1, MAX_SEARCH_LIMIT),
    )
    ctx.deps.cite(annotation.id for annotation, _ in hits)
    return [_summary(index, annotation, score) for annotation, score in hits]


async def similarity_search(
    ctx: RunContext[ExtractionDeps], query: str, k: int | None = None
) -> list[dict[str, Any]] | dict[str, str]:
    """Semantic (meaning-based) search over the document's annotations.

    Finds passages that express the idea even when they share no words with
    the query.

    Args:
        query: A natural-language description of what you are looking for.
        k: Maximum number of hits to return.
    """
    deps = ctx.deps
    if deps.semantic_search is None:
        return {"error": "Semantic search is unavailable; use search_annotations."}
    limit = _clamp(k or deps.similarity_top_k, 1, MAX_SEARCH_LIMIT)
    try:
        hits = await deps.semantic_search(query, limit)
    except PermissionError:
        raise
    except (SourceError, OSError, NotImplementedError) as exc:
        logger.warning("similarity_search failed: %s", exc)
        return {"error": f"similarity_search failed ({exc}); use search_annotations."}
    results = [
        (annotation, score)
        for annotation_id, score in hits
        if (annotation := deps.index.get(annotation_id)) is not None
    ]
    deps.cite(annotation.id for annotation, _ in results)
    return [_summary(deps.index, a, score) for a, score in results]


async def get_document_outline(
    ctx: RunContext[ExtractionDeps], max_depth: int = DEFAULT_OUTLINE_DEPTH
) -> dict[str, Any]:
    """The document's section hierarchy (structural annotations), top down.

    Args:
        max_depth: How many levels below the top-level sections to include.
    """
    index = ctx.deps.index
    nodes = index.outline(max(0, max_depth))
    if not nodes:
        nodes = index.outline(max(0, max_depth), structural_only=False)
    return {
        "document_title": index.document.title,
        "annotation_count": len(index),
        "outline": [
            {
                "depth": depth,
                "annotation_id": annotation.id,
                "text": _clip(annotation.raw_text, SECTION_PATH_SNIPPET_CHARS)[0],
                "label": annotation.label,
                "page": annotation.page,
                "child_count": len(index.children(annotation.id)),
            }
            for depth, annotation in nodes
        ],
    }


async def get_annotation(
    ctx: RunContext[ExtractionDeps], annotation_id: str
) -> dict[str, Any]:
    """One annotation's full text with its place in the hierarchy.

    Returns the annotation, its ancestors (the sections it belongs to, root
    first) and its direct children.

    Args:
        annotation_id: An id returned by another tool.
    """
    index = ctx.deps.index
    annotation = index.get(annotation_id)
    if annotation is None:
        return _unknown(annotation_id)
    ctx.deps.cite([annotation.id])
    ctx.deps.read_annotations.append(annotation.id)
    text, truncated = _clip(annotation.raw_text, MAX_ANNOTATION_TEXT_CHARS)
    children = index.children(annotation.id)
    result: dict[str, Any] = {
        **_summary(index, annotation),
        "text": text,
        "truncated": truncated,
        "ancestors": [_summary(index, a) for a in index.ancestors(annotation.id)],
        "children": [_summary(index, c) for c in children[:MAX_SEARCH_LIMIT]],
    }
    if len(children) > MAX_SEARCH_LIMIT:
        result["more_children"] = len(children) - MAX_SEARCH_LIMIT
    if annotation.long_description:
        result["long_description"] = annotation.long_description
    return result


async def get_subtree_text(
    ctx: RunContext[ExtractionDeps], annotation_id: str
) -> dict[str, Any]:
    """The text of an annotation together with everything nested under it.

    Use it to read a whole section from its heading.

    Args:
        annotation_id: An id returned by another tool.
    """
    index = ctx.deps.index
    if annotation_id not in index:
        return _unknown(annotation_id)
    ctx.deps.cite([annotation_id])
    text, truncated, included = index.subtree_excerpt(
        annotation_id, MAX_SUBTREE_TEXT_CHARS
    )
    ctx.deps.read_annotations.extend(reversed(included))
    return {"annotation_id": annotation_id, "text": text, "truncated": truncated}


async def get_related_annotations(
    ctx: RunContext[ExtractionDeps], annotation_id: str, label: str | None = None
) -> dict[str, Any]:
    """Annotations linked to this one by labelled relationships.

    Relationships connect annotations beyond the section tree, for example a
    defined term to the clauses that use it, or a reference to what it
    refers to. Each relationship lists its label, whether this annotation is
    its source or a target, and the annotations on the other side; ones in
    other documents are given by id only.

    Args:
        annotation_id: An id returned by another tool (hits with a
            ``relationship_count`` have relationships).
        label: Only relationships whose label contains this text.
    """
    index = ctx.deps.index
    if annotation_id not in index:
        return _unknown(annotation_id)
    label_filter = label.lower() if label else None
    relationships = []
    for relationship, role in index.relationships_of(annotation_id):
        if label_filter and label_filter not in (relationship.label or "").lower():
            continue
        others = (
            relationship.target_annotation_ids
            if role == RELATIONSHIP_SOURCE
            else relationship.source_annotation_ids
        )
        related: list[dict[str, Any]] = []
        for other_id in list(dict.fromkeys(others))[:MAX_SEARCH_LIMIT]:
            other = index.get(other_id)
            if other is None:
                related.append({"annotation_id": other_id, "in_document": False})
            else:
                ctx.deps.cite([other.id])
                related.append(_summary(index, other))
        entry: dict[str, Any] = {
            "relationship_id": relationship.id,
            "label": relationship.label,
            "role": role,
            "related": related,
        }
        if len(set(others)) > MAX_SEARCH_LIMIT:
            entry["more_related"] = len(set(others)) - MAX_SEARCH_LIMIT
        relationships.append(entry)
        if len(relationships) >= MAX_SEARCH_LIMIT:
            break
    return {"annotation_id": annotation_id, "relationships": relationships}


async def get_document_relationships(
    ctx: RunContext[ExtractionDeps],
) -> dict[str, Any]:
    """This document's links to other documents, with their data.

    For example amendments, supersessions or notes attached between two
    documents. Each gives its type (RELATIONSHIP or NOTES), label, whether
    it points out of or into this document, the other document, and the
    relationship's data.
    """
    index = ctx.deps.index
    links = []
    for relationship in index.document_relationships[:MAX_SEARCH_LIMIT]:
        outgoing = relationship.source_document_id == index.document.id
        entry: dict[str, Any] = {
            "relationship_id": relationship.id,
            "type": relationship.relationship_type,
            "label": relationship.label,
            "direction": "outgoing" if outgoing else "incoming",
            "other_document_id": (
                relationship.target_document_id
                if outgoing
                else relationship.source_document_id
            ),
            "other_document_title": (
                relationship.target_document_title
                if outgoing
                else relationship.source_document_title
            ),
        }
        if relationship.data is not None:
            serialized = json.dumps(relationship.data, ensure_ascii=False, default=str)
            if len(serialized) > MAX_RELATIONSHIP_DATA_CHARS:
                entry["data"] = serialized[:MAX_RELATIONSHIP_DATA_CHARS]
                entry["data_truncated"] = True
            else:
                entry["data"] = relationship.data
        links.append(entry)
    result: dict[str, Any] = {"document_id": index.document.id, "relationships": links}
    if len(index.document_relationships) > MAX_SEARCH_LIMIT:
        result["more_relationships"] = len(index.document_relationships) - MAX_SEARCH_LIMIT
    return result


async def list_annotation_labels(ctx: RunContext[ExtractionDeps]) -> dict[str, int]:
    """Every annotation label used in this document, with its count."""
    return dict(ctx.deps.index.label_counts.most_common())


async def load_document_text(
    ctx: RunContext[ExtractionDeps], start: int = 0, end: int | None = None
) -> dict[str, Any]:
    """A slice of the document's plain text.

    Args:
        start: Inclusive start character offset.
        end: Exclusive end offset; defaults to the largest allowed slice.
    """
    text = ctx.deps.index.text
    total = len(text)
    start = _clamp(start, 0, total)
    limit = start + MAX_TEXT_SLICE_CHARS
    end = _clamp(limit if end is None else end, start, min(limit, total))
    return {
        "text": text[start:end],
        "text_is_synthetic": ctx.deps.index.text_is_synthetic,
        "start": start,
        "end": end,
        "total_chars": total,
        "chars_remaining": total - end,
    }


# ----------------------------------------------------------------------
# Multi-hop tools
# ----------------------------------------------------------------------


def _scoped_out(deps: ExtractionDeps) -> dict[str, str]:
    return {
        "note": deps.scope_note()
        + " Nothing in this document meets that, so there is nothing to search."
    }


async def search_annotations_scoped(
    ctx: RunContext[ExtractionDeps],
    query: str,
    structural: bool | None = None,
    label: str | None = None,
    limit: int = DEFAULT_SEARCH_LIMIT,
) -> list[dict[str, Any]] | dict[str, str]:
    """Keyword search over the document's annotations, best match first.

    Each hit includes its annotation id, text snippet, label, page, parent id,
    number of children and the headings of the sections it sits in. A passage
    that defines a term named in the query ranks ahead of passages that only
    use the term.

    Args:
        query: Words or a phrase to look for.
        structural: True for the document's own structure (sections,
            headings, paragraphs), False for labels people or analyzers
            added, omit for both.
        label: Only annotations whose label contains this text.
        limit: Maximum number of hits to return.
    """
    deps = ctx.deps
    scope = deps.scope()
    if scope is not None and not scope:
        return _scoped_out(deps)
    hits = deps.index.search(
        query,
        structural=structural,
        label=label,
        limit=_clamp(limit, 1, MAX_SEARCH_LIMIT),
        definition_boost=True,
        scope=scope,
    )
    deps.cite(annotation.id for annotation, _ in hits)
    return [_summary(deps.index, annotation, score) for annotation, score in hits]


async def similarity_search_scoped(
    ctx: RunContext[ExtractionDeps], query: str, k: int | None = None
) -> list[dict[str, Any]] | dict[str, str]:
    """Semantic (meaning-based) search over the document's annotations.

    Finds passages that express the idea even when they share no words with
    the query.

    Args:
        query: A natural-language description of what you are looking for.
        k: Maximum number of hits to return.
    """
    deps = ctx.deps
    scope = deps.scope()
    if scope is not None and not scope:
        return _scoped_out(deps)
    if deps.semantic_search is None:
        return {"error": "Semantic search is unavailable; use search_annotations."}
    limit = _clamp(k or deps.similarity_top_k, 1, MAX_SEARCH_LIMIT)
    try:
        hits = await deps.semantic_search(query, limit)
    except PermissionError:
        raise
    except (SourceError, OSError, NotImplementedError) as exc:
        logger.warning("similarity_search failed: %s", exc)
        return {"error": f"similarity_search failed ({exc}); use search_annotations."}
    results = [
        (annotation, score)
        for annotation_id, score in hits
        if (annotation := deps.index.get(annotation_id)) is not None
        and (scope is None or annotation_id in scope)
    ]
    deps.cite(annotation.id for annotation, _ in results)
    return [_summary(deps.index, a, score) for a, score in results]


def _cite_span(deps: ExtractionDeps, start: int, end: int) -> str | None:
    """Cite and mark as read the annotations holding ``text[start:end]``."""
    covering = deps.index.annotations_covering(start, min(end, start + 1))
    deps.cite(annotation.id for annotation in covering)
    deps.read_annotations.extend(annotation.id for annotation in reversed(covering))
    return covering[0].id if covering else None


async def find_definition(ctx: RunContext[ExtractionDeps], term: str) -> dict[str, Any]:
    """Where the document defines a term, with the full text of the definition.

    Contracts give capitalised terms a specific meaning, either in a
    definitions section ('"Net Cash Proceeds" means ...') or in passing
    ('... (the "Effective Date")'). Use this whenever an answer depends on
    such a term. A definition often uses further defined terms and points
    at sections or schedules; follow those too.

    Args:
        term: The term, with or without its quotation marks.
    """
    deps = ctx.deps
    index = deps.index
    definitions = index.find_definitions(term)
    if not definitions:
        wanted = set(term.lower().split())
        similar = [
            known
            for known in index.defined_terms()
            if wanted & set(known.lower().split())
        ][:MAX_SEARCH_LIMIT]
        result: dict[str, Any] = {
            "term": term,
            "definitions": [],
            "note": "No definition of this term was found. It may be used in its "
            "ordinary sense, or defined in other words; try search_annotations "
            "or search_text.",
        }
        if similar:
            result["similar_defined_terms"] = similar
        return result
    entries: list[dict[str, Any]] = []
    for definition in definitions[:MAX_DEFINITION_HITS]:
        annotation_id = _cite_span(deps, definition.term_start, definition.term_start + 1)
        entry: dict[str, Any] = {
            "term": definition.term,
            "kind": definition.kind,
            "text": index.text[definition.start : definition.end],
            "start": definition.start,
            "end": definition.end,
            "annotation_id": annotation_id,
        }
        if annotation_id is not None:
            section_path = [
                _clip(ancestor.raw_text, SECTION_PATH_SNIPPET_CHARS)[0]
                for ancestor in index.ancestors(annotation_id)
            ]
            if section_path:
                entry["section_path"] = section_path
        entries.append(entry)
    result = {"term": term, "definitions": entries}
    if len(definitions) > MAX_DEFINITION_HITS:
        result["more_definitions"] = len(definitions) - MAX_DEFINITION_HITS
    return result


async def resolve_reference(
    ctx: RunContext[ExtractionDeps], reference: str
) -> dict[str, Any]:
    """The text a cross-reference points at, e.g. "Section 2.05(b)" or "Schedule 1".

    Use it when a passage says its answer lies elsewhere ("as set forth in
    Schedule B", "subject to Section 5.3", "except as provided in Article
    VII"). Returns the referenced provision's text with its character
    offsets and annotation id. When a provision is long, the result is cut
    short and gives `next_offset`: continue from there with
    `load_document_text`.

    Args:
        reference: The reference as written, such as "Section 9.4",
            "clause 12.3(a)", "Schedule 7.11", "Exhibit A" or "Article IV".
    """
    deps = ctx.deps
    index = deps.index
    hits = index.resolve_reference(reference)
    if not hits:
        return {
            "reference": reference,
            "targets": [],
            "note": "No provision with that number or name was found. Check the "
            "wording with get_document_outline or search_text.",
        }
    targets: list[dict[str, Any]] = []
    for position, hit in enumerate(hits[:MAX_REFERENCE_HITS]):
        target: dict[str, Any] = {
            "heading": _clip(hit.heading, TOOL_SNIPPET_CHARS)[0],
            "annotation_id": hit.annotation_id,
            "start": hit.start,
            "end": hit.end,
        }
        if position == 0:
            window_end = min(hit.end, hit.start + MAX_REFERENCE_TEXT_CHARS)
            target["text"] = index.text[hit.start : window_end]
            target["truncated"] = window_end < hit.end
            if window_end < hit.end:
                target["next_offset"] = window_end
            if not hit.subpart_found:
                target["note"] = (
                    "The sub-part was not found as a marked paragraph; this is "
                    "the whole provision."
                )
            _cite_span(deps, hit.start, hit.start + 1)
            if hit.annotation_id is not None:
                deps.cite([hit.annotation_id])
                deps.read_annotations.append(hit.annotation_id)
        targets.append(target)
    result: dict[str, Any] = {"reference": reference, "targets": targets}
    if len(hits) > 1:
        result["note"] = (
            "Several places match; the first is the likeliest and is shown in "
            "full. Read another with load_document_text from its start offset."
        )
    return result


async def search_text(
    ctx: RunContext[ExtractionDeps],
    pattern: str,
    regex: bool = True,
    ignore_case: bool = True,
    limit: int = DEFAULT_TEXT_SEARCH_LIMIT,
    start: int = 0,
) -> dict[str, Any]:
    """Regular-expression search over the document's raw text, with offsets.

    Finds exact wording that keyword search can miss: amounts and
    percentages (`\\$[\\d,]+`, `\\d+(\\.\\d+)?%`), dates, section numbers,
    or a phrase. Each match gives its character offsets, the text around
    it and the annotation it sits in.

    Args:
        pattern: A Python regular expression, or literal text when `regex`
            is false.
        regex: False to search for `pattern` literally.
        ignore_case: False for a case-sensitive search.
        limit: Maximum number of matches to return.
        start: Character offset to search from (use `next_start` to continue).
    """
    deps = ctx.deps
    index = deps.index
    scope = deps.scope()
    try:
        # Off the event loop: matching can take the whole time limit.
        found = await asyncio.to_thread(
            index.search_text,
            pattern,
            regex=regex,
            ignore_case=ignore_case,
            limit=_clamp(limit, 1, MAX_TEXT_SEARCH_LIMIT),
            start=start,
            scope=scope,
        )
    except TextSearchError as exc:
        return {"error": str(exc)}
    matches: list[dict[str, Any]] = []
    for match in found.matches:
        context_start = max(0, match.start - TEXT_SEARCH_CONTEXT_CHARS)
        # A very long match is clipped in its context too.
        shown_end = min(match.end, match.start + MAX_TEXT_SEARCH_MATCH_CHARS)
        context_end = min(len(index.text), shown_end + TEXT_SEARCH_CONTEXT_CHARS)
        matches.append(
            {
                "start": match.start,
                "end": match.end,
                "match": _clip(index.text[match.start : match.end], MAX_TEXT_SEARCH_MATCH_CHARS)[0],
                "context": index.text[context_start:context_end],
                "context_start": context_start,
                "annotation_id": match.annotation_id,
            }
        )
        if match.annotation_id is not None:
            deps.cite([match.annotation_id])
    result: dict[str, Any] = {
        "matches": matches,
        "text_is_synthetic": index.text_is_synthetic,
    }
    if found.next_start is not None:
        result["next_start"] = found.next_start
    if found.timed_out:
        result["note"] = (
            "The search ran out of time before reaching the end of the document. "
            "Use a simpler pattern, or continue from next_start."
        )
    elif found.out_of_scope:
        result["note"] = (
            f"{found.out_of_scope} further match(es) were left out. " + deps.scope_note()
        )
    return result


async def get_subtree_text_paged(
    ctx: RunContext[ExtractionDeps], annotation_id: str, offset: int = 0
) -> dict[str, Any]:
    """The text of an annotation together with everything nested under it.

    Use it to read a whole section from its heading. A long section is
    returned in parts: when `truncated` is true, call again with
    `offset` set to `next_offset` to read on.

    Args:
        annotation_id: An id returned by another tool.
        offset: Character offset into the section's text to start from.
    """
    index = ctx.deps.index
    if annotation_id not in index:
        return _unknown(annotation_id)
    ctx.deps.cite([annotation_id])
    offset = max(0, offset)
    text, truncated, included, total = index.subtree_page(
        annotation_id, MAX_SUBTREE_TEXT_CHARS, offset
    )
    ctx.deps.read_annotations.extend(reversed(included))
    result: dict[str, Any] = {
        "annotation_id": annotation_id,
        "text": text,
        "truncated": truncated,
        "offset": offset,
        "total_chars": total,
    }
    if truncated:
        result["next_offset"] = offset + len(text)
    return result


async def read_table(
    ctx: RunContext[ExtractionDeps],
    annotation_id: str | None = None,
    start: int | None = None,
    end: int | None = None,
) -> dict[str, Any]:
    """A table as rows of cells, so each value stays with its row and column.

    Give the annotation id of a table, or of the heading of the schedule
    that holds it; or give the character offsets of the table in the
    document text. For a PDF the rows are rebuilt from the positions of the
    words on the page, which the flat text loses.

    Args:
        annotation_id: A table annotation, or a section that contains tables.
        start: Start character offset of the table, instead of an annotation.
        end: End character offset of the table.
    """
    deps = ctx.deps
    index = deps.index
    spans: list[tuple[str | None, int, int]] = []
    if annotation_id is not None:
        if annotation_id not in index:
            return _unknown(annotation_id)
        for nested_id in index.table_annotations(annotation_id):
            span = index.span(nested_id)
            if span is not None:
                spans.append((nested_id, *span))
        if not spans:
            return {
                "error": f"Annotation {annotation_id!r} has no position in the "
                "document text; give start and end offsets instead."
            }
    elif start is not None and end is not None and 0 <= start < end:
        spans.append((None, start, min(end, len(index.text))))
    else:
        return {"error": "Give an annotation_id, or both start and end offsets."}

    tables: list[dict[str, Any]] = []
    budget = MAX_TABLE_CHARS
    for table_id, span_start, span_end in spans:
        if budget <= 0:
            break
        rows, source = index.table_rows(span_start, span_end)
        kept: list[list[str]] = []
        for row in rows[:MAX_TABLE_ROWS]:
            size = sum(len(cell) for cell in row) + len(row)
            if size > budget:
                break
            kept.append(row)
            budget -= size
        table: dict[str, Any] = {
            "annotation_id": table_id,
            "start": span_start,
            "end": span_end,
            "source": source,
            "rows": kept,
            "row_count": len(rows),
            "truncated": len(kept) < len(rows),
        }
        if source == "text":
            # The document's own wording of the table, to quote from.
            table["text"], _ = _clip(index.text[span_start:span_end], MAX_TABLE_CHARS)
        tables.append(table)
        if table_id is not None:
            deps.cite([table_id])
            deps.read_annotations.append(table_id)
        else:
            _cite_span(deps, span_start, span_start + 1)
    return {"tables": tables}


async def calculate(ctx: RunContext[ExtractionDeps], expression: str) -> dict[str, Any]:
    """Evaluate an arithmetic expression exactly.

    Use it for every computation the answer needs (sums, differences,
    percentages, pro-rating, ratios) instead of working the numbers out
    yourself. Each calculation is recorded with the answer.

    Supports + - * / // **, parentheses and abs, round, min, max, sum,
    floor, ceil, sqrt. Write plain numbers: 0.05 for 5% (the % sign is not
    accepted), 48000 for $48,000.

    Args:
        expression: The arithmetic to evaluate, e.g. "0.5 * 49440 * 18".
    """
    try:
        result = evaluate(expression)
    except CalculationError as exc:
        return {"error": str(exc)}
    ctx.deps.calculations.append((expression.strip(), result))
    return {"expression": expression.strip(), "result": result}


def build_tools(
    *,
    semantic_search: bool,
    relationships: bool = False,
    document_relationships: bool = False,
    protocol: str = PROTOCOL_MULTI_HOP,
) -> list[Tool[ExtractionDeps]]:
    """The toolset for one run.

    ``similarity_search`` only when available; ``get_related_annotations``
    and ``get_document_relationships`` only when the document has
    relationships of that kind. ``protocol="legacy"`` gives the 0.1.0b2
    toolset; the default adds the multi-hop tools (see the module
    docstring).
    """
    if protocol == PROTOCOL_LEGACY:
        functions: list[Callable[..., Any]] = [
            search_annotations,
            get_document_outline,
            get_annotation,
            get_subtree_text,
            list_annotation_labels,
            load_document_text,
        ]
        if relationships:
            functions.insert(4, get_related_annotations)
        if document_relationships:
            functions.insert(-2, get_document_relationships)
        if semantic_search:
            functions.insert(0, similarity_search)
        return [Tool(function, takes_ctx=True) for function in functions]

    named: list[tuple[str, Callable[..., Any]]] = []
    if semantic_search:
        named.append(("similarity_search", similarity_search_scoped))
    named += [
        ("search_annotations", search_annotations_scoped),
        ("find_definition", find_definition),
        ("resolve_reference", resolve_reference),
        ("search_text", search_text),
        ("get_document_outline", get_document_outline),
        ("get_annotation", get_annotation),
        ("get_subtree_text", get_subtree_text_paged),
        ("read_table", read_table),
    ]
    if relationships:
        named.append(("get_related_annotations", get_related_annotations))
    if document_relationships:
        named.append(("get_document_relationships", get_document_relationships))
    named += [
        ("list_annotation_labels", list_annotation_labels),
        ("load_document_text", load_document_text),
        ("calculate", calculate),
    ]
    return [Tool(function, takes_ctx=True, name=name) for name, function in named]
