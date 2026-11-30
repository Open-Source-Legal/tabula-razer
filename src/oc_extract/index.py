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

For multi-hop extraction the index also reads the text itself: where terms
are defined, where cross-references point, regex matches with offsets, and
tables (rows rebuilt from token boxes when the PAWLS layer is in use). A
document that has text but no annotations can be given paragraph
annotations (``paragraph_fallback``), so search and traversal still work.
"""

from __future__ import annotations

import logging
import math
import re
import time
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import regex as timed_regex

from oc_extract.constants import (
    CHUNK_HEADING_LABEL,
    CHUNK_ID_PREFIX,
    CHUNK_LABEL,
    DEFAULT_HIERARCHY_LABELS,
    DEFAULT_OUTLINE_DEPTH,
    DEFAULT_SEARCH_LIMIT,
    MAX_GROUNDING_ANNOTATIONS,
    MAX_OUTLINE_NODES,
    MAX_REGEX_PATTERN_CHARS,
    MAX_SUBTREE_TEXT_CHARS,
    MAX_TEXT_SEARCH_LIMIT,
    MAX_TEXT_SEARCH_SCANNED,
    OC_SUBTREE_GROUP_LABEL,
    RELATIONSHIP_SOURCE,
    RELATIONSHIP_TARGET,
    SEARCH_DEFINITION_BONUS,
    SEARCH_MIN_STEM_CHARS,
    SEARCH_PHRASE_BONUS,
    SEARCH_STEM_SUFFIXES,
    SEARCH_STOPWORDS,
    SEARCH_STRUCTURAL_BONUS,
    SPAN_LABEL,
    SYNTHETIC_TEXT_SEPARATOR,
    TABLE_LABEL_HINTS,
    TEXT_SEARCH_TIMEOUT_SECONDS,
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
from oc_extract.structure import (
    Definition,
    ReferenceTarget,
    chunk_paragraphs,
    find_definitions,
    find_reference_targets,
    find_subpart,
    heading_pattern,
    match_definitions,
    parse_reference,
    parse_text_table,
    target_end,
    term_key,
)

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



@dataclass(frozen=True)
class ReferenceHit:
    """Where a cross-reference points: ``text[start:end]``."""

    start: int
    end: int
    #: The heading line of the provision (or its first line).
    heading: str
    #: The annotation that heads the provision, when one starts there.
    annotation_id: str | None = None
    #: False when a sub-part such as ``(b)`` was asked for but not found,
    #: so the span is the whole provision.
    subpart_found: bool = True


@dataclass(frozen=True)
class TextMatch:
    """One regex (or literal) match in the document text."""

    start: int
    end: int
    #: Most specific annotation containing the match, if any.
    annotation_id: str | None = None


@dataclass(frozen=True)
class TextSearchResult:
    matches: list[TextMatch] = field(default_factory=list)
    #: Where to resume when the limit cut the search short, else ``None``.
    next_start: int | None = None
    #: Matches left out because they lie outside the column's scope.
    out_of_scope: int = 0
    #: The time limit ended the search before the end of the text.
    timed_out: bool = False


class TextSearchError(ValueError):
    """The pattern cannot be searched for."""


#: The clock ``search_text`` keeps its time limit by.
_now = time.monotonic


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
        paragraph_fallback: bool = False,
    ) -> None:
        self.document = document
        annotations = list(annotations)
        #: Ids of paragraph annotations this index made for a document that
        #: came with text but no annotations. They exist nowhere else.
        self.synthetic_annotation_ids: frozenset[str] = frozenset()
        if paragraph_fallback and not annotations:
            source_text = text
            if not source_text and layout is not None and _text_derives_from_pawls(document):
                source_text = layout.text
            annotations = _paragraph_annotations(source_text, layout)
            self.synthetic_annotation_ids = frozenset(a.id for a in annotations)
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
        self._scopes: dict[tuple[str | None, str | None], frozenset[str] | None] = {}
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
        text, truncated, included, _ = self.subtree_page(annotation_id, max_chars)
        return text, truncated, included

    def subtree_page(
        self, annotation_id: str, max_chars: int, offset: int = 0
    ) -> tuple[str, bool, list[str], int]:
        """One window of a subtree's text, for reading it in several calls.

        Returns ``(text, truncated, included, total_chars)``: the subtree
        text from ``offset`` for at most ``max_chars`` characters, whether
        more follows, the ids of the annotations whose text falls in the
        window, and the length of the whole subtree text.
        """
        if annotation_id not in self._by_id:
            raise KeyError(annotation_id)
        walk = [(0, annotation_id)] + [
            (depth + 1, child) for depth, child in self._walk(annotation_id)
        ]
        offset = max(0, offset)
        window_end = offset + max_chars
        pieces: list[str] = []
        included: list[str] = []
        length = 0
        for item in self._non_redundant(walk, set(self._by_id)):
            piece = self._by_id[item].raw_text.strip()
            if length < window_end and length + len(piece) >= offset:
                included.append(item)
            pieces.append(piece)
            length += len(piece) + 1  # Include the newline before the next piece.
        text = "\n".join(pieces)
        return text[offset:window_end], len(text) > window_end, included, len(text)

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
        definition_boost: bool = False,
        scope: Collection[str] | None = None,
    ) -> list[tuple[Annotation, float]]:
        """Keyword search; returns ``(annotation, score)`` best first.

        The score is the IDF-weighted share of query terms the annotation
        contains, plus a bonus when the whole query appears verbatim.
        ``label`` matches case-insensitively as a substring.

        With ``definition_boost``, an annotation that holds the definition
        of a defined term named in the query gains a bonus, so "what is the
        Applicable Rate" surfaces the definition ahead of the clauses that
        merely use the term. ``scope`` limits hits to those annotation ids
        (:meth:`scope`).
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
        boosts = self._definition_boosts(phrase) if definition_boost else {}

        scored: list[tuple[Annotation, float]] = []
        for annotation_id, tokens in self._token_sets.items():
            annotation = self._by_id[annotation_id]
            if scope is not None and annotation_id not in scope:
                continue
            if structural is not None and annotation.structural != structural:
                continue
            if label_filter and label_filter not in (annotation.label or "").lower():
                continue
            matched = sum(weight for term, weight in weights.items() if term in tokens)
            boost = boosts.get(annotation_id, 0.0)
            if not matched and not boost:
                continue
            score = matched / total_weight + boost
            if len(terms) > 1 and phrase in normalize_text(annotation.raw_text):
                score += SEARCH_PHRASE_BONUS
            if annotation.structural:
                score += SEARCH_STRUCTURAL_BONUS
            scored.append((annotation, score))
        scored.sort(key=lambda hit: (-hit[1], self._doc_order[hit[0].id]))
        return scored[:limit]

    # ------------------------------------------------------------------
    # Defined terms, cross-references, text search, tables, scope
    # ------------------------------------------------------------------

    @cached_property
    def definitions(self) -> list[Definition]:
        """Every definition of a quoted term in the text, in document order."""
        return find_definitions(self.text)

    def find_definitions(self, term: str) -> list[Definition]:
        """Definitions of ``term``, exact matches first (see
        :func:`~oc_extract.structure.match_definitions`)."""
        return match_definitions(self.definitions, term)

    def defined_terms(self) -> list[str]:
        """The distinct defined terms, in the order they are first defined."""
        return list(dict.fromkeys(definition.term for definition in self.definitions))

    def _definition_boosts(self, normalized_query: str) -> dict[str, float]:
        """Search bonus per annotation holding a definition the query names."""
        boosts: dict[str, float] = {}
        for definition in self.definitions:
            key = term_key(definition.term)
            if len(key) < 3 or not re.search(
                r"(?<!\w)" + re.escape(key) + r"(?!\w)", normalized_query
            ):
                continue
            for annotation in self.annotations_covering(
                definition.term_start, definition.term_start + 1
            ):
                boosts[annotation.id] = SEARCH_DEFINITION_BONUS
        return boosts

    def most_specific(self, start: int, end: int) -> str | None:
        """Id of the smallest annotation containing ``text[start:end]``."""
        covering = self.annotations_covering(start, end)
        return covering[0].id if covering else None

    def resolve_reference(self, reference: str) -> list[ReferenceHit]:
        """Provisions a cross-reference such as ``Section 2.05(b)`` points at.

        Candidates are lines of the text, and annotations, that begin with
        the provision's number or name; headings come before provisions
        that carry their text on the same line, and table-of-contents
        entries last. Each hit spans the whole provision, narrowed to the
        sub-part when one is given and marked in the text. Returns ``[]``
        when ``reference`` is not a provision reference or nothing heads it.
        """
        parsed = parse_reference(reference)
        if parsed is None or not self.text:
            return []
        targets = find_reference_targets(self.text, parsed)
        seen = {target.start for target in targets}
        #: Targets found through an annotation, inside a line of the text.
        inline: set[int] = set()
        pattern = heading_pattern(parsed)
        for annotation_id, annotation in self._by_id.items():
            span = self.span(annotation_id)
            if span is None or span[0] in seen:
                continue
            if pattern.match(annotation.raw_text.lstrip()):
                # A provision that does not start its own line in the text
                # (a PDF text layer has no line breaks), found by annotation.
                seen.add(span[0])
                inline.add(span[0])
                line_end = self.text.find("\n", span[0], span[1])
                targets.append(
                    ReferenceTarget(span[0], span[1] if line_end == -1 else line_end, 1)
                )
        targets.sort(key=lambda target: (-target.score, target.start))
        hits: list[ReferenceHit] = []
        for target in targets:
            heading_id = self._annotation_starting_at(target.start)
            own = self.span(heading_id) if heading_id is not None else None
            if heading_id is not None and (
                target.start in inline or (own is not None and own[1] < target.line_end)
            ):
                # The annotation is part of a longer line (a PDF text layer
                # has no line breaks), so lines say nothing about where the
                # provision ends: it is what the annotation, and anything
                # nested in it, covers.
                end = self._subtree_extent_end(heading_id)
            elif (
                heading_id is not None
                and heading_id not in self.synthetic_annotation_ids
                and self.children(heading_id)
            ):
                # A source's own tree knows a section's extent better than
                # the shapes of its lines do.
                end = self._subtree_extent_end(heading_id)
            else:
                end = target_end(self.text, parsed, target)
            start = target.start
            found = True
            if parsed.parts:
                narrowed = find_subpart(self.text, start, end, parsed.parts)
                found = narrowed is not None
                if narrowed is not None:
                    start, end = narrowed
            while end > start and self.text[end - 1].isspace():
                end -= 1
            heading = self.text[target.start : target.line_end].strip()
            hits.append(ReferenceHit(start, end, heading, heading_id, found))
        return hits

    def _annotation_starting_at(self, offset: int) -> str | None:
        """The largest annotation whose text starts at ``offset``, if any."""
        best: tuple[int, int, str] | None = None
        for annotation_id, segments in self._segments.items():
            if segments[0][0] == offset:
                size = segments[-1][1] - offset
                candidate = (-len(self.children(annotation_id)), -size, annotation_id)
                if best is None or candidate < best:
                    best = candidate
        return best[2] if best else None

    def _subtree_extent_end(self, annotation_id: str) -> int:
        end = 0
        for item in [annotation_id, *(node for _, node in self._walk(annotation_id))]:
            span = self.span(item)
            if span is not None:
                end = max(end, span[1])
        return end

    def search_text(
        self,
        pattern: str,
        *,
        regex: bool = True,
        ignore_case: bool = True,
        limit: int = MAX_TEXT_SEARCH_LIMIT,
        start: int = 0,
        scope: Collection[str] | None = None,
    ) -> TextSearchResult:
        """Matches of ``pattern`` in the raw text, in order, with offsets.

        ``pattern`` is a regular expression in Python's syntax, or literal
        text when ``regex`` is false. Empty matches are skipped. With
        ``scope``, a match counts only when an annotation in scope contains
        it.

        The pattern is written by the model, which reads untrusted text, so
        the work is bounded: matching stops after
        ``TEXT_SEARCH_TIMEOUT_SECONDS`` (it runs on the ``regex`` engine,
        which can be interrupted, and releases the interpreter lock
        meanwhile) or ``MAX_TEXT_SEARCH_SCANNED`` matches, and the result
        then says where to resume.

        Raises:
            TextSearchError: the pattern is empty, too long or not a valid
                regular expression, or timed out before its first match.
        """
        if not pattern:
            raise TextSearchError("The pattern is empty")
        if len(pattern) > MAX_REGEX_PATTERN_CHARS:
            raise TextSearchError(
                f"The pattern is longer than {MAX_REGEX_PATTERN_CHARS} characters"
            )
        flags = timed_regex.MULTILINE | (timed_regex.IGNORECASE if ignore_case else 0)
        try:
            compiled = timed_regex.compile(
                pattern if regex else timed_regex.escape(pattern), flags
            )
        except (timed_regex.error, RecursionError, OverflowError) as exc:
            raise TextSearchError(f"Not a valid regular expression: {exc}") from exc
        position = max(0, min(start, len(self.text)))
        deadline = _now() + TEXT_SEARCH_TIMEOUT_SECONDS
        matches: list[TextMatch] = []
        out_of_scope = 0
        scanned = 0
        next_start: int | None = None
        timed_out = False
        iterator = compiled.finditer(
            self.text, position, timeout=TEXT_SEARCH_TIMEOUT_SECONDS, concurrent=True
        )
        while True:
            try:
                match = next(iterator, None)
            except TimeoutError:
                timed_out = True
                break
            if match is None:
                break
            position = match.end()
            if match.start() == match.end():
                # A pattern that can match nothing does so at every character.
                if _now() >= deadline:
                    timed_out = True
                    break
                continue
            scanned += 1
            covering = self.annotations_covering(match.start(), match.end())
            if scope is not None and not any(a.id in scope for a in covering):
                out_of_scope += 1
            elif len(matches) >= limit:
                next_start = match.start()
                break
            else:
                matches.append(
                    TextMatch(match.start(), match.end(), covering[0].id if covering else None)
                )
            if scanned >= MAX_TEXT_SEARCH_SCANNED or _now() >= deadline:
                timed_out = _now() >= deadline
                next_start = match.end() if match.end() < len(self.text) else None
                break
        if timed_out and not matches and next_start is None:
            raise TextSearchError(
                f"The pattern took longer than {TEXT_SEARCH_TIMEOUT_SECONDS:g} seconds "
                "to match; use a simpler one"
            )
        if timed_out and next_start is None and position < len(self.text):
            next_start = position
        return TextSearchResult(matches, next_start, out_of_scope, timed_out)

    def is_table(self, annotation_id: str) -> bool:
        """Whether an annotation is labelled as a table."""
        label = (self._by_id[annotation_id].label or "").lower()
        return any(hint in label for hint in TABLE_LABEL_HINTS)

    def table_annotations(self, annotation_id: str) -> list[str]:
        """Table annotations at or under ``annotation_id``, in document order.

        The annotation itself when it is a table or has no table beneath
        it (so a schedule heading leads to its table, and an unlabelled
        block can still be read as one).
        """
        if self.is_table(annotation_id):
            return [annotation_id]
        nested = [node for _, node in self._walk(annotation_id) if self.is_table(node)]
        return nested or [annotation_id]

    def table_rows(self, start: int, end: int) -> tuple[list[list[str]], str]:
        """Rows of the table in ``text[start:end]`` and how they were read.

        ``"tokens"``: rebuilt from the PAWLS token boxes, which keep the
        rows and columns a PDF's text layer flattens. ``"text"``: parsed
        from the text itself (``|``, tab or wide-space separated).
        """
        start, end = max(0, start), min(end, len(self.text))
        if self.layout is not None:
            rows = self.layout.rows_for_span(start, end)
            if rows:
                return rows, "tokens"
        return parse_text_table(self.text[start:end]), "text"

    def scope(
        self, label: str | None = None, must_contain_text: str | None = None
    ) -> frozenset[str] | None:
        """Annotation ids a column's constraints leave in play.

        ``None`` when there is nothing to narrow by. Otherwise the ids that
        satisfy every constraint given:

        * ``label`` (a column's ``limit_to_label``): annotations carrying
          the label (case-insensitive substring, as ``search`` filters),
          everything nested in or covered by one, and the sections that
          contain one, so the labelled content stays reachable from its
          headings. A document in which no annotation carries the label
          was not annotated with it, so the label narrows nothing there;
        * ``must_contain_text``: annotations whose text contains it
          (ignoring case and spacing), the sections that contain one, and
          the rest of the section each one sits in. If nothing contains
          the text, nothing is in scope.
        """
        key = (label or None, must_contain_text or None)
        if key == (None, None):
            return None
        if key in self._scopes:
            return self._scopes[key]
        allowed: set[str] | None = None
        if label:
            wanted = label.lower()
            labelled = {
                i for i, a in self._by_id.items() if wanted in (a.label or "").lower()
            }
            if labelled:
                allowed = self._with_relatives(labelled, spans=True)
        if must_contain_text:
            needle = normalize_text(must_contain_text)
            holders = {
                i
                for i, a in self._by_id.items()
                if needle and needle in normalize_text(a.raw_text)
            }
            sections = {self._parent[i] for i in holders}
            members = self._with_relatives(holders, spans=False)
            for section in sections:
                if section is not None:
                    members.add(section)
                    members.update(node for _, node in self._walk(section))
            allowed = members if allowed is None else allowed & members
        result = None if allowed is None else frozenset(allowed)
        self._scopes[key] = result
        return result

    def _with_relatives(self, seeds: set[str], *, spans: bool) -> set[str]:
        """``seeds`` with their ancestors and descendants (and, with
        ``spans``, annotations whose text lies inside a seed's or holds it)."""
        members = set(seeds)
        for seed in seeds:
            members.update(a.id for a in self.ancestors(seed))
            members.update(node for _, node in self._walk(seed))
        if spans:
            seed_segments = [
                segment for seed in seeds for segment in self._segments.get(seed, ())
            ]
            for annotation_id, segments in self._segments.items():
                if annotation_id in members:
                    continue
                for low, high in segments:
                    if any(
                        (s <= low and high <= e) or (low <= s and e <= high)
                        for s, e in seed_segments
                    ):
                        members.add(annotation_id)
                        break
        return members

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


def _paragraph_annotations(text: str, layout: LayoutIndex | None) -> list[Annotation]:
    """Paragraph and heading annotations for a text that came with none.

    Headings are recognised by their shape (:func:`~oc_extract.structure.
    heading_level`) and parent the chunks beneath them, so the outline and
    subtree tools have a tree to walk.
    """
    annotations: list[Annotation] = []
    open_headings: list[tuple[int, str]] = []
    for number, chunk in enumerate(chunk_paragraphs(text), start=1):
        annotation_id = f"{CHUNK_ID_PREFIX}{number:05d}"
        if chunk.heading_level is not None:
            while open_headings and open_headings[-1][0] >= chunk.heading_level:
                open_headings.pop()
        parent_id = open_headings[-1][1] if open_headings else None
        annotations.append(
            Annotation(
                id=annotation_id,
                raw_text=text[chunk.start : chunk.end],
                page=layout.page_at(chunk.start) if layout is not None else 0,
                structural=True,
                label=CHUNK_LABEL if chunk.heading_level is None else CHUNK_HEADING_LABEL,
                parent_id=parent_id,
                char_start=chunk.start,
                char_end=chunk.end,
            )
        )
        if chunk.heading_level is not None:
            open_headings.append((chunk.heading_level, annotation_id))
    return annotations
