"""OpenContracts-native PDF layers: PAWLS tokens and token annotation JSON.

OpenContracts positions PDF annotations in *token space* — page → token
indices plus a bounding box — over a PAWLS layer (each page's word boxes).
Its plain-text layer is derived from those same tokens: PlasmaPDF's
``build_translation_layer`` joins every token's text, in page order, with a
single space, and the parser saves that string as the document's
``txt_extract_file``. Character offsets into the text and token indices are
therefore two views of one layer, and :class:`LayoutIndex` converts between
them losslessly:

* inbound — an annotation's ``annotation_json`` token references (v1
  ``tokensJsons`` or compact v2 ranges) → its exact character span;
* outbound — a character span (such as a grounded value) → OpenContracts
  ``annotation_json`` with per-page ``bounds`` and ``tokensJsons``, ready for
  a client to highlight or for OpenContracts to import.

The index keeps only what those conversions need: per token its character
range and box, in flat arrays. The PAWLS pages themselves are not retained.

Format handling mirrors ``opencontractserver/utils/compact_pawls.py`` and
``opencontractserver/annotations/compact_json.py`` without importing the
server.
"""

from __future__ import annotations

import bisect
import logging
from array import array
from collections.abc import Iterable, Iterator, Mapping
from typing import Any, Union

from typing_extensions import NotRequired, TypeAlias, TypedDict

from oc_extract.constants import (
    COMPACT_JSON_MAX_RANGE_SPAN,
    COMPACT_JSON_MAX_TOTAL_TOKENS,
    COMPACT_LAYER_VERSION,
    PDF_FILE_TYPES,
    PLASMAPDF_BBOX_PADDING,
    PLASMAPDF_MAX_HORIZONTAL_MARGIN,
    PLASMAPDF_MAX_VERTICAL_MARGIN,
    TABLE_CELL_GAP_RATIO,
    TABLE_ROW_OVERLAP_RATIO,
)

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------
# OpenContracts wire types (``opencontractserver/types/dicts.py``)
# ----------------------------------------------------------------------


class PawlsPageBoundaryPythonType(TypedDict):
    """Page size in PDF points and the page's 0-based index."""

    width: float
    height: float
    index: int


class PawlsTokenPythonType(TypedDict):
    """One PAWLS token: a word box (or, with ``is_image``, an image box)."""

    x: float
    y: float
    width: float
    height: float
    text: str
    is_image: NotRequired[bool]
    image_path: NotRequired[str]
    base64_data: NotRequired[str]
    format: NotRequired[str]
    content_hash: NotRequired[str]
    original_width: NotRequired[int]
    original_height: NotRequired[int]
    image_type: NotRequired[str]


class PawlsPagePythonType(TypedDict):
    """One page of a v1 (verbose) PAWLS layer."""

    page: PawlsPageBoundaryPythonType
    tokens: list[PawlsTokenPythonType]


class BoundingBoxPythonType(TypedDict):
    """A box in PDF points, top-left origin."""

    top: float
    bottom: float
    left: float
    right: float


class TokenIdPythonType(TypedDict):
    """A reference to ``pawls[pageIndex].tokens[tokenIndex]``."""

    pageIndex: int
    tokenIndex: int


class OpenContractsSinglePageAnnotationType(TypedDict):
    """One page of a v1 token annotation (``annotation_json[page]``)."""

    bounds: BoundingBoxPythonType
    tokensJsons: list[TokenIdPythonType]
    rawText: str


class TextSpanData(TypedDict):
    """A character-offset (``SPAN_LABEL``) annotation."""

    start: int
    end: int
    text: str


#: A PAWLS layer as stored: a v1 page list or the compact v2 object.
RawPawls: TypeAlias = Union[list[Any], dict[str, Any]]
#: v1 token ``annotation_json``, keyed by the page index as a string.
TokenAnnotationJson: TypeAlias = dict[str, OpenContractsSinglePageAnnotationType]


class PageSize(TypedDict):
    """A page's size in PDF points (PAWLS ``page.width`` / ``page.height``)."""

    width: float
    height: float

# ----------------------------------------------------------------------
# Format detection and decoding
# ----------------------------------------------------------------------

_IMAGE_KEYS = {
    "p": "image_path",
    "b64": "base64_data",
    "f": "format",
    "ch": "content_hash",
    "ow": "original_width",
    "oh": "original_height",
    "it": "image_type",
}

#: OCR look-alikes PlasmaPDF replaces when it builds the text layer. Both are
#: one character for one character, so offsets are unchanged. The server
#: stores PAWLS *before* this replacement, so token text can still hold them.
_EQUIVALENT_CHARS = str.maketrans({"\u00b4": "'", "\u22c5": "."})
#: The wider set some PlasmaPDF versions replaced (curly single quotes too).
#: Server text layers built at different times differ only by these 1:1
#: replacements, which move no offset, so alignment compares through them.
_ALIGNMENT_FOLD = str.maketrans(
    {"\u2018": "'", "\u2019": "'", "\u00b4": "'", "\u22c5": "."}
)


def is_pdf_file_type(file_type: str | None) -> bool:
    """Whether a document ``file_type`` names a PDF, in either stored form."""
    return (file_type or "").strip().lower() in PDF_FILE_TYPES


def consolidate_text(text: str) -> str:
    """Apply PlasmaPDF's look-alike character replacement to ``text``."""
    return text.translate(_EQUIVALENT_CHARS)


def is_compact_pawls(data: Any) -> bool:
    """``True`` for the compact v2 PAWLS layout (``{"v": 2, "p": [...]}``)."""
    return (
        isinstance(data, dict)
        and data.get("v") == COMPACT_LAYER_VERSION
        and isinstance(data.get("p"), list)
    )


def _expand_token(values: Any) -> PawlsTokenPythonType | None:
    if not isinstance(values, (list, tuple)) or len(values) < 5:
        return None
    try:
        token: PawlsTokenPythonType = {
            "x": float(values[0]),
            "y": float(values[1]),
            "width": float(values[2]),
            "height": float(values[3]),
            "text": str(values[4]),
        }
    except (TypeError, ValueError):
        return None
    if len(values) >= 6 and isinstance(values[5], dict):
        token["is_image"] = True
        for short, value in values[5].items():
            long = _IMAGE_KEYS.get(short)
            if long:
                token[long] = value  # type: ignore[literal-required]
    return token


def expand_pawls_pages(data: Any) -> list[PawlsPagePythonType]:
    """Normalise a PAWLS layer to the v1 page list.

    A v1 list passes through unchanged; a compact v2 object is expanded as
    the server's ``expand_pawls_pages`` does, except that a malformed page or
    token is kept as an empty placeholder instead of dropped, so every later
    page and token keeps the index annotations refer to it by. Anything else
    yields ``[]``.
    """
    if isinstance(data, list):
        return data
    if not is_compact_pawls(data):
        if data is not None:
            logger.warning("Unrecognised PAWLS layer (%s); ignoring it", type(data))
        return []
    pages: list[PawlsPagePythonType] = []
    for index, compact in enumerate(data["p"]):
        if not isinstance(compact, dict):
            compact = {}
        pages.append(
            {
                "page": {
                    "width": _coordinate(compact.get("w", 0)),
                    "height": _coordinate(compact.get("h", 0)),
                    "index": index,
                },
                "tokens": [
                    _expand_token(values) or _placeholder_token()
                    for values in compact.get("t") or []
                ],
            }
        )
    return pages


def _placeholder_token() -> PawlsTokenPythonType:
    return {"x": 0.0, "y": 0.0, "width": 0.0, "height": 0.0, "text": ""}


def _parse_ranges(ranges: str) -> Iterator[tuple[int, int]]:
    """Inclusive ``(first, last)`` runs of a compact range string."""
    for part in ranges.split(",") if ranges else ():
        first, dash, last = part.partition("-")
        try:
            start = int(first)
            end = int(last) if dash else start
        except ValueError:
            continue
        if 0 <= start <= end:
            yield start, end


def decode_token_ranges(ranges: str) -> list[int]:
    """``"1-3,5"`` → ``[1, 2, 3, 5]``, with the server's size limits.

    Span computation does not need the expanded list and is not limited:
    see :func:`iter_token_runs`.
    """
    indices: list[int] = []
    for start, end in _parse_ranges(ranges):
        if end - start > COMPACT_JSON_MAX_RANGE_SPAN:
            continue
        if len(indices) + end - start + 1 > COMPACT_JSON_MAX_TOTAL_TOKENS:
            logger.warning("Token ranges truncated at %d tokens", len(indices))
            break
        indices.extend(range(start, end + 1))
    return indices


def is_compact_annotation_json(data: Any) -> bool:
    """``True`` for compact v2 token annotation JSON (``{"v": 2, "p": {...}}``)."""
    return (
        isinstance(data, dict)
        and data.get("v") == COMPACT_LAYER_VERSION
        and isinstance(data.get("p"), dict)
    )


def is_span_annotation_json(data: Any) -> bool:
    """``True`` for span annotation JSON (``{"start": int, "end": int, ...}``)."""
    return (
        isinstance(data, dict)
        and type(data.get("start")) is int
        and type(data.get("end")) is int
    )


def _page_index(key: Any) -> int | None:
    try:
        page = int(key)
    except (TypeError, ValueError):
        return None
    return page if page >= 0 else None


def iter_token_runs(annotation_json: Any) -> Iterator[tuple[int, int, int]]:
    """``(page, first, last)`` token-index runs (inclusive) of token JSON.

    Reads v1 (``tokensJsons``, one run per reference) and compact v2 (range
    strings, one run per range, not expanded, so no size limit truncates a
    long annotation). Span JSON and unrecognised shapes yield nothing; pages
    with an unreadable key and negative indices are skipped, not guessed.
    """
    if not isinstance(annotation_json, dict) or is_span_annotation_json(
        annotation_json
    ):
        return
    compact = is_compact_annotation_json(annotation_json)
    pages: Mapping[Any, Any] = annotation_json["p"] if compact else annotation_json
    for key, page_data in pages.items():
        page = _page_index(key)
        if page is None or not isinstance(page_data, dict):
            continue
        if compact:
            refs = page_data.get("t", "")
            if isinstance(refs, str):
                for first, last in _parse_ranges(refs):
                    yield page, first, last
            elif isinstance(refs, list):
                for index in refs:
                    if type(index) is int and index >= 0:
                        yield page, index, index
            continue
        for ref in page_data.get("tokensJsons") or ():
            if isinstance(ref, dict) and type(ref.get("tokenIndex")) is int:
                ref_page = ref.get("pageIndex")
                ref_page = ref_page if type(ref_page) is int else page
                index = ref["tokenIndex"]
            elif type(ref) is int:
                ref_page, index = page, ref
            else:
                continue
            if index >= 0:
                yield ref_page, index, index


def iter_token_refs(annotation_json: Any) -> Iterator[tuple[int, int]]:
    """``(page, token index)`` pairs referenced by token annotation JSON.

    Compact ranges expand with the server's size limits
    (:func:`decode_token_ranges`).
    """
    if is_compact_annotation_json(annotation_json):
        for key, page_data in annotation_json["p"].items():
            page = _page_index(key)
            refs = page_data.get("t") if isinstance(page_data, dict) else None
            if page is not None and isinstance(refs, str):
                for index in decode_token_ranges(refs):
                    yield page, index
                continue
            if page is not None and isinstance(refs, list):
                for index in refs:
                    if type(index) is int and index >= 0:
                        yield page, index
        return
    for page, index, _ in iter_token_runs(annotation_json):
        yield page, index


def _coordinate(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


#: A token as table reconstruction sees it: ``(x, y, width, height, text)``.
TokenBox: TypeAlias = "tuple[float, float, float, float, str]"


def rows_from_boxes(tokens: Iterable[TokenBox]) -> list[list[str]]:
    """Table rows and cells from one page's token boxes.

    Tokens whose vertical centres lie within ``TABLE_ROW_OVERLAP_RATIO`` of
    the smaller height share a row. Along a row, a horizontal gap wider
    than ``TABLE_CELL_GAP_RATIO`` times the row's median token height
    starts a new cell; narrower gaps are the spaces between a cell's words.
    Rows come top to bottom and cells left to right.
    """
    lines: list[dict[str, Any]] = []
    for x, y, width, height, text in sorted(tokens, key=lambda t: (t[1] + t[3] / 2, t[0])):
        centre = y + height / 2
        line = lines[-1] if lines else None
        if line is not None and abs(centre - line["centre"]) <= TABLE_ROW_OVERLAP_RATIO * min(
            height, line["height"]
        ):
            line["tokens"].append((x, width, height, text))
            count = len(line["tokens"])
            line["centre"] += (centre - line["centre"]) / count
            line["height"] = max(line["height"], height)
        else:
            lines.append({"centre": centre, "height": height, "tokens": [(x, width, height, text)]})
    rows: list[list[str]] = []
    for line in lines:
        row_tokens = sorted(line["tokens"])
        heights = sorted(height for _, _, height, _ in row_tokens)
        gap_limit = TABLE_CELL_GAP_RATIO * heights[len(heights) // 2]
        cells: list[list[str]] = []
        right_edge: float | None = None
        for x, width, _, text in row_tokens:
            if right_edge is None or x - right_edge > gap_limit:
                cells.append([])
            cells[-1].append(text)
            right_edge = max(x + width, right_edge) if right_edge is not None else x + width
        rows.append([" ".join(words) for words in cells])
    return rows


# ----------------------------------------------------------------------
# The layout index
# ----------------------------------------------------------------------


class LayoutIndex:
    """Character ↔ token mapping for one document's PAWLS layer.

    ``text`` is the text layer OpenContracts derives from the tokens. Token
    ``g`` (counted across pages, image tokens included, since annotation
    token indices count them) covers ``text[starts[g]:ends[g]]``; image and
    empty tokens cover an empty range. Page sizes are kept so clients can
    scale bounding boxes.
    """

    __slots__ = (
        "text",
        "_length",
        "_token_text",
        "_page_first",
        "_page_sizes",
        "_starts",
        "_ends",
        "_boxes",
    )

    def __init__(
        self,
        text: str,
        page_first: array[int],
        page_sizes: array[float],
        starts: array[int],
        ends: array[int],
        boxes: array[float],
    ) -> None:
        self.text = text
        #: Length of the layer's own text; ``text`` may gain trailing
        #: whitespace once :meth:`align` adopts the document's.
        self._length = len(text)
        #: The layer's own text, kept only while ``text`` is a document text
        #: that folds some look-alikes differently.
        self._token_text: str | None = None
        self._page_first = page_first
        self._page_sizes = page_sizes
        self._starts = starts
        self._ends = ends
        self._boxes = boxes

    @classmethod
    def from_pawls(cls, data: Any) -> LayoutIndex | None:
        """Build the index from a stored PAWLS layer (v1 or compact v2).

        Returns ``None`` when the layer has no pages.
        """
        pages = expand_pawls_pages(data)
        if not pages:
            return None
        pieces: list[str] = []
        length = 0
        page_first: array[int] = array("q")
        page_sizes: array[float] = array("d")
        starts: array[int] = array("q")
        ends: array[int] = array("q")
        boxes: array[float] = array("d")
        raw_pages: list[Any] = pages
        for page in raw_pages:
            # Pages are positional: annotation page keys index this list.
            page = page if isinstance(page, dict) else {}
            page_first.append(len(starts))
            size = page.get("page")
            size = size if isinstance(size, dict) else {}
            page_sizes.extend((_coordinate(size.get("width")), _coordinate(size.get("height"))))
            for raw_token in page.get("tokens") or ():
                token: Mapping[str, Any] = raw_token if isinstance(raw_token, dict) else {}
                text = consolidate_text(str(token.get("text") or ""))
                # PlasmaPDF puts one space before each token once any text
                # exists — before empty and image tokens too.
                if length:
                    pieces.append(" ")
                    length += 1
                starts.append(length)
                pieces.append(text)
                length += len(text)
                ends.append(length)
                boxes.extend(
                    _coordinate(token.get(key)) for key in ("x", "y", "width", "height")
                )
        page_first.append(len(starts))
        return cls("".join(pieces), page_first, page_sizes, starts, ends, boxes)

    @property
    def page_count(self) -> int:
        return len(self._page_first) - 1

    @property
    def token_count(self) -> int:
        return len(self._starts)

    def page_size(self, page: int) -> PageSize | None:
        """``{"width", "height"}`` of a page in PDF points, as PAWLS gives it."""
        if not 0 <= page < self.page_count:
            return None
        return {
            "width": self._page_sizes[2 * page],
            "height": self._page_sizes[2 * page + 1],
        }

    def page_at(self, offset: int) -> int:
        """The page holding the character at ``offset`` (clamped to the layer)."""
        if not self.token_count:
            return 0
        token = min(bisect.bisect_right(self._ends, offset), self.token_count - 1)
        return max(0, bisect.bisect_right(self._page_first, token) - 1)

    def rows_for_span(self, start: int, end: int) -> list[list[str]]:
        """Table rows rebuilt from the boxes of the tokens in ``text[start:end]``.

        The text layer lists a table's cells one after another; the token
        boxes still say which cells share a row and where one cell stops
        and the next begins (:func:`rows_from_boxes`). Pages are taken in
        order, so a table that continues on the next page keeps its rows.
        """
        if start >= end:
            return []
        words = self._token_text or self.text
        token = bisect.bisect_right(self._ends, start)
        page = max(0, bisect.bisect_right(self._page_first, token) - 1)
        by_page: dict[int, list[TokenBox]] = {}
        while token < self.token_count and self._starts[token] < end:
            while token >= self._page_first[page + 1]:
                page += 1
            if self._has_text(token):
                x, y, width, height = self._boxes[4 * token : 4 * token + 4]
                word = words[self._starts[token] : self._ends[token]]
                by_page.setdefault(page, []).append((x, y, width, height, word))
            token += 1
        rows: list[list[str]] = []
        for page_number in sorted(by_page):
            rows.extend(rows_from_boxes(by_page[page_number]))
        return rows

    def align(self, text: str) -> bool:
        """Whether token positions describe ``text``.

        True when ``text`` is this layer's text, allowing only differences
        that move no offset: the look-alike replacements PlasmaPDF versions
        disagree on (``\u2018 \u2019 \u00b4`` → ``'``, ``\u22c5`` → ``.``) and
        trailing whitespace. On a match the index adopts the caller's string,
        so spans slice the document's own text; the layer's own text is kept
        alongside only when the two differ, for projected ``rawText``.
        """
        length = self._length
        layer = self._token_text if self._token_text is not None else self.text[:length]
        prefix = text[:length]
        if text != layer:
            trailing = text[length:]
            if len(text) < length or (trailing and not trailing.isspace()):
                return False
            if prefix.translate(_ALIGNMENT_FOLD) != layer.translate(_ALIGNMENT_FOLD):
                return False
        self._token_text = None if prefix == layer else layer
        self.text = text
        return True

    # ------------------------------------------------------------------
    # Token references → character segments
    # ------------------------------------------------------------------

    def _has_text(self, token: int) -> bool:
        return self._starts[token] < self._ends[token]

    def _text_run(self, page: int, first: int, last: int) -> tuple[int, int] | None:
        """Global ``(low, high)`` text tokens of an inclusive run on a page."""
        if not 0 <= page < self.page_count or first < 0 or last < first:
            return None
        page_start, page_end = self._page_first[page], self._page_first[page + 1]
        low = page_start + first
        high = min(page_start + last, page_end - 1)
        # Trim image and empty tokens: they have no text to start or end on.
        while low <= high and not self._has_text(low):
            low += 1
        while high >= low and not self._has_text(high):
            high -= 1
        return (low, high) if low <= high else None

    def _only_untexted_between(self, before: int, after: int) -> bool:
        """Whether every token strictly between two text tokens has no text.

        Each token after the first text adds one separator and its own text,
        so the gap is all separators exactly when its width is the token
        distance.
        """
        return self._starts[after] - self._ends[before] == after - before

    def segments_for_runs(
        self, runs: Iterable[tuple[int, int, int]]
    ) -> list[tuple[int, int]]:
        """Character segments of the text tokens in ``(page, first, last)`` runs.

        Referenced tokens join one segment only while nothing but image or
        empty tokens separate them, across a page break too. An unreferenced
        text token between them, even whitespace, starts a new segment, so
        no segment holds text the annotation did not reference. Indices past
        a page's last token are ignored.
        """
        intervals = sorted(
            run for run in (self._text_run(*r) for r in runs) if run is not None
        )
        merged: list[list[int]] = []
        for low, high in intervals:
            if merged and (
                low <= merged[-1][1] + 1
                or self._only_untexted_between(merged[-1][1], low)
            ):
                merged[-1][1] = max(merged[-1][1], high)
            else:
                merged.append([low, high])
        return [(self._starts[low], self._ends[high]) for low, high in merged]

    def segments_for_tokens(
        self, refs: Iterable[tuple[int, int]]
    ) -> list[tuple[int, int]]:
        """Character segments of the referenced ``(page, index)`` tokens."""
        return self.segments_for_runs((page, index, index) for page, index in refs)

    def segments_for_annotation(self, annotation_json: Any) -> list[tuple[int, int]]:
        """Character segments of a token annotation (v1 or compact v2 JSON)."""
        return self.segments_for_runs(iter_token_runs(annotation_json))

    def span_for_runs(
        self, runs: Iterable[tuple[int, int, int]]
    ) -> tuple[int, int] | None:
        """Extent from the first to the last referenced character.

        For text, use :meth:`segments_for_runs`: the extent of tokens that
        are not adjacent includes text between them.
        """
        segments = self.segments_for_runs(runs)
        return (segments[0][0], segments[-1][1]) if segments else None

    def span_for_tokens(self, refs: Iterable[tuple[int, int]]) -> tuple[int, int] | None:
        """Extent of the referenced ``(page, index)`` tokens."""
        return self.span_for_runs((page, index, index) for page, index in refs)

    def span_for_annotation(self, annotation_json: Any) -> tuple[int, int] | None:
        """Extent of a token annotation (v1 or compact v2 JSON)."""
        return self.span_for_runs(iter_token_runs(annotation_json))

    # ------------------------------------------------------------------
    # Character span → token annotation JSON (PlasmaPDF's projection)
    # ------------------------------------------------------------------

    def annotation_json_for_span(self, start: int, end: int) -> TokenAnnotationJson:
        """OpenContracts v1 token ``annotation_json`` for ``text[start:end]``.

        Follows PlasmaPDF's ``convert_doc_span_to_opencontract_annotation_json``,
        so boxes match the ones the server draws: the tokens are every text
        token overlapping the span plus image and empty tokens strictly
        inside it, grouped by page; ``rawText`` joins their text with
        PlasmaPDF's rule; ``bounds`` is their box widened on each side by
        ``padding x size / 2``, capped at 1pt vertically and 5pt
        horizontally, so every token box stays enclosed. PlasmaPDF applies
        that margin only to the last page and pads earlier pages from a box
        that also counts the next page's first token; every page here gets
        the last-page rule. Returns ``{}`` when no token qualifies.
        """
        result: TokenAnnotationJson = {}
        hulls: dict[str, list[float]] = {}
        if start >= end:
            return result
        # rawText is token text, as in PlasmaPDF, even when the document's
        # text folded some look-alikes differently.
        words = self._token_text or self.text
        token = bisect.bisect_right(self._ends, start)
        page = max(0, bisect.bisect_right(self._page_first, token) - 1)
        while token < self.token_count and self._starts[token] < end:
            while token >= self._page_first[page + 1]:
                page += 1
            x, y, width, height = self._boxes[4 * token : 4 * token + 4]
            word = words[self._starts[token] : self._ends[token]]
            key = str(page)
            entry = result.get(key)
            if entry is None:
                hulls[key] = [y, y + height, x, x + width]
                result[key] = {
                    "bounds": {"top": 0.0, "bottom": 0.0, "left": 0.0, "right": 0.0},
                    "tokensJsons": [],
                    "rawText": word,
                }
                entry = result[key]
            else:
                hull = hulls[key]
                hull[0] = min(hull[0], y)
                hull[1] = max(hull[1], y + height)
                hull[2] = min(hull[2], x)
                hull[3] = max(hull[3], x + width)
                entry["rawText"] = (
                    word if entry["rawText"] == "" else f"{entry['rawText']} {word}"
                )
            entry["tokensJsons"].append(
                {"pageIndex": page, "tokenIndex": token - self._page_first[page]}
            )
            token += 1
        for key, entry in result.items():
            top, bottom, left, right = hulls[key]
            vertical = PLASMAPDF_BBOX_PADDING * (bottom - top) / 2
            if vertical > PLASMAPDF_MAX_VERTICAL_MARGIN:
                vertical = PLASMAPDF_MAX_VERTICAL_MARGIN
            horizontal = PLASMAPDF_BBOX_PADDING * (right - left) / 2
            if horizontal > PLASMAPDF_MAX_HORIZONTAL_MARGIN:
                horizontal = PLASMAPDF_MAX_HORIZONTAL_MARGIN
            entry["bounds"] = {
                "top": top - vertical,
                "bottom": bottom + vertical,
                "left": left - horizontal,
                "right": right + horizontal,
            }
        return result
