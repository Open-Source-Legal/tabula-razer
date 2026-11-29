"""In-memory index over one document's annotations and text.

Built once per document from what the API returned, then shared by every
column extracted from that document. It provides:

* hierarchy traversal (parent, children, ancestors, outline, subtree text)
  over ``parent_id`` links, or, where those are absent, parent → child
  relationships — structural sets nest headings → sections → paragraphs,
  and the agent walks that tree;
* the document's other relationships, per annotation;
* keyword search with IDF weighting over annotation text;
* character spans for annotations, so grounded values map back to the
  annotations that contain them. A span comes from, in order: offsets the
  source supplied; the annotation's native OpenContracts position (a
  ``{start, end}`` span, or PDF token references resolved through the
  document's PAWLS layer); or, failing both, a search of the text, run from
  each child's parent position so repeated boilerplate resolves to the right
  occurrence;
* the reverse mapping, from a character span to OpenContracts' native
  location (:meth:`DocumentIndex.native_location`).

The PAWLS layer is used only when the text OpenContracts derives from its
tokens matches the document text, up to differences that move no offset
(:meth:`~oc_extract.layout.LayoutIndex.align`), so token positions are
never applied to a text they do not describe. A PDF with no plain-text extract
takes that derived text. Otherwise, without a text, the text is rebuilt from
the structural annotations in document order.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from oc_extract.constants import (
    DEFAULT_HIERARCHY_LABELS,
    DEFAULT_OUTLINE_DEPTH,
    DEFAULT_SEARCH_LIMIT,
    MAX_GROUNDING_ANNOTATIONS,
    MAX_OUTLINE_NODES,
    MAX_SUBTREE_TEXT_CHARS,
    OC_SUBTREE_GROUP_LABEL,
    RELATIONSHIP_SOURCE,
    RELATIONSHIP_TARGET,
    SEARCH_MIN_STEM_CHARS,
    SEARCH_PHRASE_BONUS,
    SEARCH_STEM_SUFFIXES,
    SEARCH_STOPWORDS,
    SEARCH_STRUCTURAL_BONUS,
    SPAN_LABEL,
    SYNTHETIC_TEXT_SEPARATOR,
    TOKEN_LABEL,
)
from oc_extract.grounding import NormalizedText, normalize_text
from oc_extract.layout import (
    LayoutIndex,
    PageSize,
    is_pdf_file_type,
    is_span_annotation_json,
)
from oc_extract.models import Annotation, Document, DocumentRelationship, Relationship

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class NativeLocation:
    """A text span as an OpenContracts annotation location."""

    annotation_type: str
    #: First page of a token location (``None`` for a character span).
    page: int | None
    annotation_json: dict[str, Any]
    #: ``{"width", "height"}`` per page key of a token location.
    page_sizes: dict[str, PageSize] | None = None

_TOKEN_RE = re.compile(r"\w+")
_UNPLACED = math.inf


def _stem(token: str) -> str:
    """Strip one common English suffix so "governed", "governing" and
    "governs" (or "law" / "laws") match. Applied to queries and annotations
    alike, so it only has to be consistent, not linguistically exact."""
    for suffix, replacement in SEARCH_STEM_SUFFIXES:
        if (
            token.endswith(suffix)
            and not token.endswith("ss")
            and len(token) - len(suffix) >= SEARCH_MIN_STEM_CHARS
        ):
            return token[: -len(suffix)] + replacement
    return token


def _words(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _tokens(text: str) -> set[str]:
    return {_stem(word) for word in _words(text)}


class DocumentIndex:
    """Annotations of one document, organised for traversal and search."""

    def __init__(
        self,
        document: Document,
        annotations: Iterable[Annotation],
        text: str = "",
        layout: LayoutIndex | None = None,
        relationships: Iterable[Relationship] = (),
        hierarchy_labels: Collection[str] = DEFAULT_HIERARCHY_LABELS,
        document_relationships: Iterable[DocumentRelationship] = (),
    ) -> None:
        self.document = document
        #: Links between this document and others.
        self.document_relationships: list[DocumentRelationship] = list(
            {r.id: r for r in document_relationships}.values()
        )
        self._by_id: dict[str, Annotation] = {}
        api_order: dict[str, int] = {}
        for annotation in annotations:
            if annotation.id not in self._by_id:
                api_order[annotation.id] = len(api_order)
                self._by_id[annotation.id] = annotation
        self._api_order = api_order
        #: Relationships with at least one endpoint in this document.
        self.relationships: list[Relationship] = []
        self._relationships_of: dict[str, list[tuple[Relationship, str]]] = {}
        seen: set[str] = set()
        for relationship in relationships:
            if relationship.id in seen:
                continue
            seen.add(relationship.id)
            touched = False
            for role, ids in (
                (RELATIONSHIP_SOURCE, relationship.source_annotation_ids),
                (RELATIONSHIP_TARGET, relationship.target_annotation_ids),
            ):
                for annotation_id in dict.fromkeys(ids):
                    if annotation_id in self._by_id:
                        touched = True
                        self._relationships_of.setdefault(annotation_id, []).append(
                            (relationship, role)
                        )
            if touched:
                self.relationships.append(relationship)
        self._hierarchy_labels = frozenset(hierarchy_labels)
        self._parent = self._resolve_parents()
        self._children = self._group_children(self._api_key)

        if not text and layout is not None and _text_derives_from_pawls(document):
            text = layout.text
        self.text_is_synthetic = not text
        #: Character segments per annotation, in text order. Usually one;
        #: a token annotation over tokens that are not adjacent has one per
        #: run, so it never covers text between them.
        self._segments: dict[str, tuple[tuple[int, int], ...]] = {}
        if self.text_is_synthetic:
            text = self._synthesize_text()
        self.text = text
        #: The document's PAWLS layer, kept only when it describes ``text``.
        self.layout = (
            layout
            if layout is not None and not self.text_is_synthetic and layout.align(text)
            else None
        )
        if layout is not None and self.layout is None:
            # Expected for DOCX display PAWLS; for a PDF it means the text
            # layer was built some other way, so say so.
            log = logger.warning if _text_derives_from_pawls(document) else logger.debug
            log(
                "PAWLS layer of document %s does not match its text; token "
                "positions are not used and annotations are located by text",
                document.id,
            )
        self.normalized_text = NormalizedText(text)
        self._locate_spans()

        # Final document order: page first (reliable for PDFs), then text
        # position, then the order the API returned.
        self._children = self._group_children(self._position_key)
        self._doc_order = {
            annotation_id: position
            for position, (_, annotation_id) in enumerate(self._walk(None))
        }

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    def _resolve_parents(self) -> dict[str, str | None]:
        """Each annotation's parent, from the strongest evidence available.

        In order: ``parent_id``; then relationships with a hierarchy label
        (source parent → target children), the first one listed winning
        when several name a parent; then, only if neither gave any
        hierarchy, the server's ``OC_SUBTREE_GROUP`` rows, taking for each
        annotation the smallest group holding it. Groups are capped at 500
        descendants, so that can skip a level but never picks a
        non-ancestor. Other candidate parents stay visible as relationships.
        """
        parent: dict[str, str | None] = {}
        for annotation_id, annotation in self._by_id.items():
            parent_id = annotation.parent_id
            known = parent_id in self._by_id and parent_id != annotation_id
            parent[annotation_id] = parent_id if known else None
        for relationship in self.relationships:
            if relationship.label not in self._hierarchy_labels:
                continue
            for source in relationship.source_annotation_ids:
                if source not in self._by_id:
                    continue
                for target in relationship.target_annotation_ids:
                    if target in self._by_id and target != source and parent[target] is None:
                        parent[target] = source
        if not any(parent.values()):
            groups = sorted(
                (
                    (len(relationship.target_annotation_ids), order, source, relationship)
                    for order, relationship in enumerate(self.relationships)
                    if relationship.label == OC_SUBTREE_GROUP_LABEL
                    for source in relationship.source_annotation_ids[:1]
                    if source in self._by_id
                ),
                key=lambda group: group[:2],
            )
            for _, _, source, relationship in groups:
                for target in relationship.target_annotation_ids:
                    if target in self._by_id and target != source and parent[target] is None:
                        parent[target] = source
        # Break any cycle so traversal always terminates. Each node is walked
        # once: a walk stops at the first node already known to reach a root.
        settled: set[str] = set()
        for start in self._by_id:
            on_path: set[str] = set()
            node: str | None = start
            while node is not None and node not in settled and node not in on_path:
                on_path.add(node)
                node = parent[node]
            if node is not None and node in on_path:
                parent[node] = None
            settled |= on_path
        return parent

    def _api_key(self, annotation_id: str) -> tuple[float, ...]:
        return (
            float(self._by_id[annotation_id].page),
            float(self._api_order[annotation_id]),
        )

    def _position_key(self, annotation_id: str) -> tuple[float, ...]:
        annotation = self._by_id[annotation_id]
        span = self.span(annotation_id)
        return (
            float(annotation.page),
            float(span[0]) if span else _UNPLACED,
            float(self._api_order[annotation_id]),
        )

    def _group_children(
        self, key: Callable[[str], tuple[float, ...]]
    ) -> dict[str | None, list[str]]:
        children: dict[str | None, list[str]] = {}
        for annotation_id in self._by_id:
            children.setdefault(self._parent[annotation_id], []).append(annotation_id)
        for siblings in children.values():
            siblings.sort(key=key)
        return children

    def _walk(
        self, root: str | None, max_depth: int | None = None
    ) -> Iterator[tuple[int, str]]:
        """Depth-first ``(depth, id)`` pairs below ``root`` (``None`` = all)."""
        stack = [(0, child) for child in reversed(self._children.get(root, []))]
        while stack:
            depth, node = stack.pop()
            yield depth, node
            if max_depth is None or depth < max_depth:
                stack.extend(
                    (depth + 1, child)
                    for child in reversed(self._children.get(node, []))
                )

    def _synthesize_text(self) -> str:
        structural = {i for i, a in self._by_id.items() if a.structural}
        include = structural or set(self._by_id)
        pieces: list[str] = []
        cursor = 0
        for annotation_id in self._non_redundant(self._walk(None), include):
            raw = self._by_id[annotation_id].raw_text.strip()
            if pieces:
                cursor += len(SYNTHETIC_TEXT_SEPARATOR)
            self._segments[annotation_id] = ((cursor, cursor + len(raw)),)
            pieces.append(raw)
            cursor += len(raw)
        return SYNTHETIC_TEXT_SEPARATOR.join(pieces)

    def _non_redundant(
        self, walk: Iterable[tuple[int, str]], include: set[str]
    ) -> Iterator[str]:
        """Ids whose text is not already contained in an emitted ancestor's.

        Parsers differ: some put a section's whole text on the section
        annotation, others only its heading. Skipping contained text avoids
        repeating a paragraph under a parent that already carried it.
        """
        emitted_stack: list[tuple[int, str]] = []
        for depth, annotation_id in walk:
            while emitted_stack and emitted_stack[-1][0] >= depth:
                emitted_stack.pop()
            if annotation_id not in include:
                continue
            normalized = normalize_text(self._by_id[annotation_id].raw_text)
            if not normalized:
                continue
            if any(normalized in ancestor for _, ancestor in emitted_stack):
                continue
            emitted_stack.append((depth, normalized))
            yield annotation_id

    def _locate_spans(self) -> None:
        for annotation_id, annotation in self._by_id.items():
            if annotation.char_start is not None and annotation.char_end is not None:
                self._segments.setdefault(
                    annotation_id, ((annotation.char_start, annotation.char_end),)
                )
        if not self.text_is_synthetic:
            for annotation_id, annotation in self._by_id.items():
                if annotation_id not in self._segments:
                    native = self._native_segments(annotation)
                    if native:
                        self._segments[annotation_id] = native
        if not self.text:
            return
        cursors: dict[str | None, int] = {}
        for _, annotation_id in self._walk(None):
            if annotation_id in self._segments:
                continue
            raw = self._by_id[annotation_id].raw_text.strip()
            if not raw:
                continue
            parent_id = self._parent[annotation_id]
            parent_span = self.span(parent_id) if parent_id else None
            floor = parent_span[0] if parent_span else 0
            hint = max(floor, cursors.get(parent_id, 0))
            span = self._find(raw, hint) or self._find(raw, floor) or self._find(raw, 0)
            if span is not None:
                self._segments[annotation_id] = (span,)
                cursors[parent_id] = span[0] + 1

    def _native_segments(
        self, annotation: Annotation
    ) -> tuple[tuple[int, int], ...] | None:
        """The segments an annotation's OpenContracts position states, if valid."""
        data = annotation.annotation_json
        if not data:
            return None
        if is_span_annotation_json(data):
            start, end = data["start"], data["end"]
            expected = data.get("text")
            if not 0 <= start < end <= len(self.text) or (
                isinstance(expected, str)
                and expected
                and self.text[start:end] != expected
            ):
                return None
            return ((start, end),)
        if self.layout is not None:
            return tuple(self.layout.segments_for_annotation(data))
        return None

    def _find(self, raw: str, start: int) -> tuple[int, int] | None:
        position = self.text.find(raw, start)
        if position != -1:
            return position, position + len(raw)
        return self.normalized_text.find(raw, start)

    # ------------------------------------------------------------------
    # Lookup and traversal
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._by_id)

    def __contains__(self, annotation_id: object) -> bool:
        return annotation_id in self._by_id

    def get(self, annotation_id: str) -> Annotation | None:
        return self._by_id.get(annotation_id)

    @property
    def annotations(self) -> list[Annotation]:
        """All annotations in document order."""
        return [self._by_id[i] for _, i in self._walk(None)]

    def span(self, annotation_id: str) -> tuple[int, int] | None:
        """Extent of an annotation in the text, first to last character.

        For the text an annotation covers, use :meth:`segments`: the extent
        of one over tokens that are not adjacent includes text between them.
        """
        segments = self._segments.get(annotation_id)
        return (segments[0][0], segments[-1][1]) if segments else None

    def segments(self, annotation_id: str) -> tuple[tuple[int, int], ...]:
        """The character segments an annotation covers, in text order."""
        return self._segments.get(annotation_id, ())

    def parent(self, annotation_id: str) -> Annotation | None:
        parent_id = self._parent.get(annotation_id)
        return self._by_id[parent_id] if parent_id else None

    def children(self, annotation_id: str | None) -> list[Annotation]:
        """Direct children in document order (``None`` = root annotations)."""
        return [self._by_id[i] for i in self._children.get(annotation_id, [])]

    def ancestors(self, annotation_id: str) -> list[Annotation]:
        """Ancestors from the root down to (excluding) the annotation."""
        chain: list[Annotation] = []
        node = self._parent.get(annotation_id)
        while node is not None:
            chain.append(self._by_id[node])
            node = self._parent[node]
        chain.reverse()
        return chain

    def depth(self, annotation_id: str) -> int:
        return len(self.ancestors(annotation_id))

    def outline(
        self,
        max_depth: int = DEFAULT_OUTLINE_DEPTH,
        *,
        structural_only: bool = True,
        max_nodes: int = MAX_OUTLINE_NODES,
    ) -> list[tuple[int, Annotation]]:
        """The top of the tree, depth-first, as ``(depth, annotation)``."""
        nodes: list[tuple[int, Annotation]] = []
        for depth, annotation_id in self._walk(None, max_depth=max_depth):
            annotation = self._by_id[annotation_id]
            if structural_only and not annotation.structural:
                continue
            nodes.append((depth, annotation))
            if len(nodes) >= max_nodes:
                break
        return nodes

    def subtree_text(
        self, annotation_id: str, max_chars: int = MAX_SUBTREE_TEXT_CHARS
    ) -> tuple[str, bool]:
        """Text of an annotation and its descendants; ``(text, truncated)``."""
        text, truncated, _ = self.subtree_excerpt(annotation_id, max_chars)
        return text, truncated

    def subtree_excerpt(
        self, annotation_id: str, max_chars: int
    ) -> tuple[str, bool, list[str]]:
        """Return subtree text and the annotation IDs whose text is included."""
        if annotation_id not in self._by_id:
            raise KeyError(annotation_id)
        walk = [(0, annotation_id)] + [
            (depth + 1, child) for depth, child in self._walk(annotation_id)
        ]
        pieces: list[str] = []
        included: list[str] = []
        length = 0
        for item in self._non_redundant(walk, set(self._by_id)):
            piece = self._by_id[item].raw_text.strip()
            if length < max_chars:
                included.append(item)
            pieces.append(piece)
            length += len(piece) + 1  # Include the newline before the next piece.
        text = "\n".join(pieces)
        return text[:max_chars], len(text) > max_chars, included

    @cached_property
    def label_counts(self) -> Counter[str]:
        return Counter(a.label for a in self._by_id.values() if a.label)

    def relationships_of(self, annotation_id: str) -> list[tuple[Relationship, str]]:
        """``(relationship, role)`` pairs naming an annotation, role being
        ``"source"`` or ``"target"``, in the order the source listed them.

        Includes every relationship, hierarchy ones too; the server's
        derived ``OC_SUBTREE_GROUP`` rows are left out.
        """
        return [
            (relationship, role)
            for relationship, role in self._relationships_of.get(annotation_id, ())
            if relationship.label != OC_SUBTREE_GROUP_LABEL
        ]

    @cached_property
    def has_relationships(self) -> bool:
        """Whether any relationship besides derived subtree groups exists."""
        return any(r.label != OC_SUBTREE_GROUP_LABEL for r in self.relationships)

    # ------------------------------------------------------------------
    # Search and grounding
    # ------------------------------------------------------------------

    @cached_property
    def _token_sets(self) -> dict[str, set[str]]:
        return {i: _tokens(a.raw_text) for i, a in self._by_id.items()}

    @cached_property
    def _idf(self) -> dict[str, float]:
        document_frequency: Counter[str] = Counter()
        for tokens in self._token_sets.values():
            document_frequency.update(tokens)
        total = len(self._token_sets)
        return {
            token: math.log((total + 1) / (count + 1)) + 1
            for token, count in document_frequency.items()
        }

    def search(
        self,
        query: str,
        *,
        structural: bool | None = None,
        label: str | None = None,
        limit: int = DEFAULT_SEARCH_LIMIT,
    ) -> list[tuple[Annotation, float]]:
        """Keyword search; returns ``(annotation, score)`` best first.

        The score is the IDF-weighted share of query terms the annotation
        contains, plus a bonus when the whole query appears verbatim.
        ``label`` matches case-insensitively as a substring.
        """
        words = _words(query)
        kept = [word for word in words if word not in SEARCH_STOPWORDS] or words
        terms = {_stem(word) for word in kept}
        if not terms:
            return []
        weights = {term: self._idf.get(term, 0.0) for term in terms}
        total_weight = sum(weights.values())
        if not total_weight:
            return []
        phrase = normalize_text(query)
        label_filter = label.lower() if label else None

        scored: list[tuple[Annotation, float]] = []
        for annotation_id, tokens in self._token_sets.items():
            annotation = self._by_id[annotation_id]
            if structural is not None and annotation.structural != structural:
                continue
            if label_filter and label_filter not in (annotation.label or "").lower():
                continue
            matched = sum(weight for term, weight in weights.items() if term in tokens)
            if not matched:
                continue
            score = matched / total_weight
            if len(terms) > 1 and phrase in normalize_text(annotation.raw_text):
                score += SEARCH_PHRASE_BONUS
            if annotation.structural:
                score += SEARCH_STRUCTURAL_BONUS
            scored.append((annotation, score))
        scored.sort(key=lambda hit: (-hit[1], self._doc_order[hit[0].id]))
        return scored[:limit]

    def native_location(self, start: int, end: int) -> NativeLocation | None:
        """``text[start:end]`` in OpenContracts' native form.

        ``TOKEN_LABEL`` with per-page ``bounds`` and ``tokensJsons`` (and
        each page's size) when the PAWLS layer is in use, otherwise
        ``SPAN_LABEL`` with ``{start, end, text}``. ``None`` for a rebuilt
        text, whose offsets exist nowhere else, or a span with no tokens.
        """
        if self.text_is_synthetic or not 0 <= start < end <= len(self.text):
            return None
        if self.layout is None:
            return NativeLocation(
                SPAN_LABEL, None, {"start": start, "end": end, "text": self.text[start:end]}
            )
        pages = self.layout.annotation_json_for_span(start, end)
        if not pages:
            return None
        sizes = {key: self.layout.page_size(int(key)) for key in pages}
        return NativeLocation(
            TOKEN_LABEL,
            min(int(page) for page in pages),
            dict(pages),
            {key: size for key, size in sizes.items() if size is not None},
        )

    def annotations_covering(self, start: int, end: int) -> list[Annotation]:
        """Most specific annotations with a segment containing ``[start, end)``.

        Specificity is the amount of text an annotation covers, so a match
        in the gap between two segments is not covered by that annotation.
        """
        covering = [
            (
                sum(e - s for s, e in segments),
                self._doc_order[annotation_id],
                annotation_id,
            )
            for annotation_id, segments in self._segments.items()
            if any(s <= start and e >= end for s, e in segments)
        ]
        covering.sort()
        return [self._by_id[i] for *_, i in covering[:MAX_GROUNDING_ANNOTATIONS]]


def _text_derives_from_pawls(document: Document) -> bool:
    """Whether OpenContracts builds this document's text from its PAWLS.

    True for PDFs (and documents of unknown type). DOCX can carry display
    PAWLS whose token text is not its text layer.
    """
    return document.file_type is None or is_pdf_file_type(document.file_type)
