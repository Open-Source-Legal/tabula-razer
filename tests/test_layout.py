"""The PAWLS layer converts to character space and back without losing content.

Property tests over generated layers (image and empty tokens, OCR look-alike
characters, empty pages, multi-page spans) check that:

* every token's text appears in the derived text, once and in order, and the
  text is exactly what OpenContracts derives (PlasmaPDF's rule);
* token references resolve to spans that contain every referenced token
  whole, never part of a word;
* a character span projects to token JSON that keeps every overlapping text
  token, with bounds enclosing every token box exactly (no rounding);
* compact and verbose encodings of PAWLS and of token refs carry identical
  content.
"""

from __future__ import annotations

import copy
from typing import Any

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from plasmapdf.models.PdfDataLayer import build_translation_layer

from oc_extract.layout import (
    LayoutIndex,
    consolidate_text,
    decode_token_ranges,
    expand_pawls_pages,
    is_compact_annotation_json,
    iter_token_refs,
)

PROPERTY = settings(
    max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)

# Words with spaces, punctuation, non-ASCII and the two characters PlasmaPDF
# consolidates (´ → ', ⋅ → .).
_WORD = st.text(
    alphabet=st.sampled_from(list("abcXYZ019 .,;'\"´⋅“”é§ 中")),
    min_size=0,
    max_size=6,
)
_COORDINATE = st.floats(min_value=0, max_value=1000, allow_nan=False, width=64)
_SIZE = st.floats(min_value=0, max_value=50, allow_nan=False, width=64)


@st.composite
def _token(draw: st.DrawFn) -> dict[str, Any]:
    is_image = draw(st.integers(0, 9)) == 0
    token: dict[str, Any] = {
        "x": draw(_COORDINATE),
        "y": draw(_COORDINATE),
        "width": draw(_SIZE),
        "height": draw(_SIZE),
        "text": "" if is_image else draw(_WORD),
    }
    if is_image:
        token.update(is_image=True, image_path="img.png", format="png")
    return token


@st.composite
def _pages(draw: st.DrawFn) -> list[dict[str, Any]]:
    token_lists = draw(st.lists(st.lists(_token(), max_size=10), min_size=1, max_size=5))
    return [
        {"page": {"width": 612.0, "height": 792.0, "index": i}, "tokens": tokens}
        for i, tokens in enumerate(token_lists)
    ]


def _reference_text(pages: list[dict[str, Any]]) -> tuple[str, list[tuple[int, int]]]:
    """PlasmaPDF's ``build_translation_layer`` doc text, transcribed."""
    text = ""
    ranges: list[tuple[int, int]] = []
    for page in pages:
        for token in page["tokens"]:
            if len(text):
                text += " "
            start = len(text)
            text += consolidate_text(token["text"])
            ranges.append((start, len(text)))
    return text, ranges


def _flat(pages: list[dict[str, Any]]) -> list[tuple[int, int, dict[str, Any]]]:
    """``(page, index on page, token)`` across the document."""
    return [
        (p, i, token)
        for p, page in enumerate(pages)
        for i, token in enumerate(page["tokens"])
    ]


def _compact(pages: list[dict[str, Any]]) -> dict[str, Any]:
    """The server's compact v2 PAWLS layout, without its 1-dp rounding."""
    short = {"image_path": "p", "format": "f"}
    out = []
    for page in pages:
        tokens = []
        for token in page["tokens"]:
            values: list[Any] = [
                token["x"], token["y"], token["width"], token["height"], token["text"]
            ]
            if token.get("is_image"):
                values.append({short[k]: token[k] for k in short if k in token})
            tokens.append(values)
        out.append({"w": page["page"]["width"], "h": page["page"]["height"], "t": tokens})
    return {"v": 2, "p": out}


def _encode_ranges(indices: list[int]) -> str:
    ordered = sorted(set(indices))
    parts: list[str] = []
    i = 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and ordered[j + 1] == ordered[j] + 1:
            j += 1
        parts.append(str(ordered[i]) if i == j else f"{ordered[i]}-{ordered[j]}")
        i = j + 1
    return ",".join(parts)


# ----------------------------------------------------------------------
# The derived text
# ----------------------------------------------------------------------


@PROPERTY
@given(_pages())
def test_every_token_appears_whole_and_in_order(pages: list[dict[str, Any]]) -> None:
    layout = LayoutIndex.from_pawls(copy.deepcopy(pages))
    assert layout is not None
    expected_text, expected_ranges = _reference_text(pages)
    assert layout.text == expected_text
    flat = _flat(pages)
    assert layout.token_count == len(flat)
    previous_end = 0
    for g, (_, _, token) in enumerate(flat):
        start, end = layout._starts[g], layout._ends[g]
        assert (start, end) == expected_ranges[g]
        assert layout.text[start:end] == consolidate_text(token["text"])
        assert start >= previous_end  # in order, never overlapping
        previous_end = end


@PROPERTY
@given(_pages())
def test_text_matches_plasmapdf(pages: list[dict[str, Any]]) -> None:
    """Parity with the library the server builds its PDF text layer with."""
    reference = build_translation_layer(copy.deepcopy(pages))
    layout = LayoutIndex.from_pawls(copy.deepcopy(pages))
    assert layout is not None
    assert layout.text == reference.doc_text
    for g, row in enumerate(reference.tokens_dataframe.itertuples()):
        assert layout._ends[g] == row.Char_End
        # PlasmaPDF records ``start + 1`` for a token no space preceded (the
        # first with text); every other start agrees.
        if layout._starts[g] > 0:
            assert layout._starts[g] == row.Char_Start


@PROPERTY
@given(_pages())
def test_compact_and_verbose_pawls_carry_the_same_tokens(
    pages: list[dict[str, Any]],
) -> None:
    expanded = expand_pawls_pages(_compact(pages))
    assert expanded == pages
    verbose = LayoutIndex.from_pawls(copy.deepcopy(pages))
    compact = LayoutIndex.from_pawls(_compact(pages))
    assert verbose is not None and compact is not None
    assert compact.text == verbose.text
    assert compact._starts == verbose._starts
    assert compact._boxes == verbose._boxes


def _plasmapdf_bounds(tokens: list[dict[str, Any]]) -> dict[str, float]:
    """PlasmaPDF's box for one page of tokens, transcribed independently."""
    top = min(t["y"] for t in tokens)
    bottom = max(t["y"] + t["height"] for t in tokens)
    left = min(t["x"] for t in tokens)
    right = max(t["x"] + t["width"] for t in tokens)
    vertical = min(0.1 * (bottom - top) / 2, 1)
    horizontal = min(0.1 * (right - left) / 2, 5)
    return {
        "top": top - vertical,
        "bottom": bottom + vertical,
        "left": left - horizontal,
        "right": right + horizontal,
    }


def test_bounds_take_plasmapdf_margins_at_full_precision() -> None:
    small = {"x": 72.123456789, "y": 0.1, "width": 0.2, "height": 1e-9, "text": "a"}
    large = {"x": 10.0, "y": 100.0, "width": 500.0, "height": 40.0, "text": "b"}
    layout = LayoutIndex.from_pawls(
        [{"page": {"width": 612.0, "height": 792.0, "index": 0}, "tokens": [small]},
         {"page": {"width": 595.0, "height": 842.0, "index": 1}, "tokens": [large]}]
    )
    assert layout is not None
    # Margins scale with the box (0.1 x size / 2) ...
    assert layout.annotation_json_for_span(0, 1)["0"]["bounds"] == {
        "top": 0.1 - 0.1 * 1e-9 / 2,
        "bottom": 0.1 + 1e-9 + 0.1 * 1e-9 / 2,
        "left": 72.123456789 - 0.1 * 0.2 / 2,
        "right": 72.123456789 + 0.2 + 0.1 * 0.2 / 2,
    }
    # ... up to 1pt vertically and 5pt horizontally.
    assert layout.annotation_json_for_span(2, 3)["1"]["bounds"] == {
        "top": 99.0, "bottom": 141.0, "left": 5.0, "right": 515.0
    }
    assert layout.page_size(0) == {"width": 612.0, "height": 792.0}
    assert layout.page_size(1) == {"width": 595.0, "height": 842.0}
    assert layout.page_size(2) is None and layout.page_size(-1) is None


def test_page_sizes_come_from_either_pawls_form() -> None:
    pages = [{"page": {"width": 612.5, "height": 792.25, "index": 0}, "tokens": []}]
    for layer in (pages, _compact(pages)):
        layout = LayoutIndex.from_pawls(layer)
        assert layout is not None
        assert layout.page_size(0) == {"width": 612.5, "height": 792.25}
    missing = LayoutIndex.from_pawls([{"tokens": []}, "corrupt"])
    assert missing is not None
    assert missing.page_size(0) == {"width": 0.0, "height": 0.0}
    assert missing.page_size(1) == {"width": 0.0, "height": 0.0}


def test_empty_or_unrecognised_layers_build_nothing() -> None:
    assert LayoutIndex.from_pawls(None) is None
    assert LayoutIndex.from_pawls([]) is None
    assert LayoutIndex.from_pawls({"v": 9}) is None
    assert expand_pawls_pages("nonsense") == []


def test_malformed_tokens_and_pages_keep_their_positions() -> None:
    # A malformed token still occupies its index, so later refs stay right.
    layout = LayoutIndex.from_pawls(
        [
            "not a page",
            {"page": {}, "tokens": ["bad", {"text": "ok", "x": "?"}]},
        ]
    )
    assert layout is not None
    assert layout.page_count == 2
    # No text precedes "ok", so (as in PlasmaPDF) no space is inserted.
    assert layout.text == "ok"
    assert layout.span_for_tokens([(1, 1)]) == (0, 2)
    assert layout.span_for_tokens([(1, 0)]) is None


# ----------------------------------------------------------------------
# Token references → character spans
# ----------------------------------------------------------------------


@st.composite
def _pages_and_refs(
    draw: st.DrawFn,
) -> tuple[list[dict[str, Any]], list[tuple[int, int]]]:
    pages = draw(_pages())
    flat = _flat(pages)
    if not flat:
        return pages, []
    picked = draw(st.lists(st.sampled_from(flat), max_size=12))
    return pages, [(p, i) for p, i, _ in picked]


@PROPERTY
@given(_pages_and_refs())
def test_segments_hold_every_referenced_token_and_no_other_text(
    case: tuple[list[dict[str, Any]], list[tuple[int, int]]],
) -> None:
    """Tokens that are not adjacent never pull the text between them in."""
    pages, refs = case
    layout = LayoutIndex.from_pawls(copy.deepcopy(pages))
    assert layout is not None
    text, ranges = _reference_text(pages)
    flat = _flat(pages)
    global_index = {(p, i): g for g, (p, i, _) in enumerate(flat)}
    referenced = {global_index[ref] for ref in refs}
    has_text = [s < e for s, e in ranges]

    segments = layout.segments_for_tokens(refs)
    if not any(has_text[g] for g in referenced):
        assert segments == []
        return
    # Sorted, disjoint, and each a real stretch of text.
    assert segments == sorted(segments)
    assert all(a[1] < b[0] for a, b in zip(segments, segments[1:]))
    for g in referenced:
        if has_text[g]:  # every referenced text token, whole, in one segment
            assert any(s <= ranges[g][0] and ranges[g][1] <= e for s, e in segments)
    for g, (start, end) in enumerate(ranges):
        if has_text[g] and g not in referenced:  # no other text, ever
            assert all(end <= s or start >= e for s, e in segments)
    for s, e in segments:  # segments start and end on referenced tokens
        assert any(ranges[g][0] == s for g in referenced if has_text[g])
        assert any(ranges[g][1] == e for g in referenced if has_text[g])
    # Adjacent tokens are one segment: removing the referenced text leaves
    # only separators (and image/empty tokens) inside each segment.
    for s, e in segments:
        inside = text[s:e]
        for g in sorted(referenced, key=lambda g: -ranges[g][0]):
            if has_text[g] and s <= ranges[g][0] < e:
                a, b = ranges[g][0] - s, ranges[g][1] - s
                inside = inside[:a] + inside[b:]
        assert inside.strip(" ") == ""
    # The extent still runs from the first to the last referenced character.
    assert layout.span_for_tokens(refs) == (segments[0][0], segments[-1][1])


def test_adjacency_rules() -> None:
    def tok(text: str, **extra: Any) -> dict[str, Any]:
        return {"x": 0, "y": 0, "width": 1, "height": 1, "text": text, **extra}

    layout = LayoutIndex.from_pawls(
        [
            {"page": {}, "tokens": [tok("one"), tok("", is_image=True), tok("two"),
                                     tok(" "), tok("three"), tok("four")]},
            {"page": {}, "tokens": [tok("five"), tok("six")]},
        ]
    )
    assert layout is not None
    text = layout.text
    assert text == "one  two   three four five six"

    def words(refs: list[tuple[int, int]]) -> list[str]:
        return [text[s:e] for s, e in layout.segments_for_tokens(refs)]

    assert words([(0, 0), (0, 2)]) == ["one  two"]  # an image between: adjacent
    assert words([(0, 2), (0, 4)]) == ["two", "three"]  # a " " token between: not
    assert words([(0, 0), (0, 4)]) == ["one", "three"]
    assert words([(0, 5), (1, 0)]) == ["four five"]  # across the page break
    assert words([(1, 1), (0, 0), (0, 0)]) == ["one", "six"]  # order, duplicates
    compact = {"v": 2, "p": {"0": {"t": "0-0,4-5"}, "1": {"t": "0"}}}
    assert [text[s:e] for s, e in layout.segments_for_annotation(compact)] == [
        "one",
        "three four five",
    ]


@PROPERTY
@given(_pages_and_refs())
def test_compact_and_v1_annotation_json_reference_the_same_tokens(
    case: tuple[list[dict[str, Any]], list[tuple[int, int]]],
) -> None:
    pages, refs = case
    by_page: dict[int, list[int]] = {}
    for page, index in refs:
        by_page.setdefault(page, []).append(index)
    v1 = {
        str(page): {
            "bounds": {"top": 0, "bottom": 1, "left": 0, "right": 1},
            "tokensJsons": [{"pageIndex": page, "tokenIndex": i} for i in indices],
            "rawText": "",
        }
        for page, indices in by_page.items()
    }
    compact = {
        "v": 2,
        "p": {
            str(page): {"b": [0, 0, 1, 1], "t": _encode_ranges(indices)}
            for page, indices in by_page.items()
        },
    }
    assert is_compact_annotation_json(compact)
    assert sorted(iter_token_refs(v1)) == sorted(refs)
    assert sorted(set(iter_token_refs(compact))) == sorted(set(refs))
    layout = LayoutIndex.from_pawls(copy.deepcopy(pages))
    assert layout is not None
    assert layout.span_for_annotation(v1) == layout.span_for_annotation(compact)
    assert layout.segments_for_annotation(v1) == layout.segments_for_annotation(compact)


@PROPERTY
@given(st.lists(st.integers(0, 5000), max_size=200))
def test_token_ranges_decode_every_index(indices: list[int]) -> None:
    assert decode_token_ranges(_encode_ranges(indices)) == sorted(set(indices))


def test_token_refs_skip_only_unreadable_entries() -> None:
    refs = iter_token_refs(
        {
            "0": {"tokensJsons": [{"pageIndex": 0, "tokenIndex": 2}, 3, "x", {"a": 1}]},
            "page-two": {"tokensJsons": [{"pageIndex": 1, "tokenIndex": 0}]},
            "1": "not a page",
        }
    )
    assert list(refs) == [(0, 2), (0, 3)]
    assert list(iter_token_refs({"v": 2, "p": {"4": {"t": [1, True, 2]}}})) == [
        (4, 1),
        (4, 2),
    ]
    assert list(iter_token_refs({"start": 0, "end": 4, "text": "abcd"})) == []
    assert list(iter_token_refs(None)) == []
    assert decode_token_ranges("3-1,x,2,0-20000") == [2]


def test_out_of_range_refs_are_ignored() -> None:
    layout = LayoutIndex.from_pawls(
        [{"page": {}, "tokens": [{"text": "one"}, {"text": "two"}]}]
    )
    assert layout is not None
    assert layout.span_for_tokens([(0, 5), (3, 0), (-1, 0), (0, -1)]) is None
    assert layout.span_for_tokens([(0, 1), (0, 9)]) == (4, 7)


# ----------------------------------------------------------------------
# Character spans → token annotation JSON
# ----------------------------------------------------------------------


@st.composite
def _pages_and_span(draw: st.DrawFn) -> tuple[list[dict[str, Any]], int, int]:
    pages = draw(_pages())
    length = len(_reference_text(pages)[0])
    start = draw(st.integers(0, length))
    end = draw(st.integers(start, length))
    return pages, start, end


def _plasmapdf_raw_text(tokens: list[dict[str, Any]]) -> str:
    raw = ""
    for token in tokens:
        word = consolidate_text(token["text"])
        raw = word if raw == "" else f"{raw} {word}"
    return raw


@PROPERTY
@given(_pages_and_span())
def test_projection_keeps_every_token_and_encloses_every_box(
    case: tuple[list[dict[str, Any]], int, int],
) -> None:
    pages, start, end = case
    layout = LayoutIndex.from_pawls(copy.deepcopy(pages))
    assert layout is not None
    _, ranges = _reference_text(pages)
    flat = _flat(pages)

    def selected(g: int) -> bool:  # PlasmaPDF's selection, offsets corrected
        s, e = ranges[g]
        return start < end and s < end and e > start

    expected = {(p, i) for g, (p, i, _) in enumerate(flat) if selected(g)}
    projected = layout.annotation_json_for_span(start, end)
    referenced = {
        (ref["pageIndex"], ref["tokenIndex"])
        for entry in projected.values()
        for ref in entry["tokensJsons"]
    }
    # Every text token the span touches, and images strictly inside it.
    assert referenced == expected
    for key, entry in projected.items():
        page = int(key)
        assert all(ref["pageIndex"] == page for ref in entry["tokensJsons"])
        tokens = [pages[page]["tokens"][r["tokenIndex"]] for r in entry["tokensJsons"]]
        bounds = entry["bounds"]
        for token in tokens:  # margins are never negative: nothing clipped
            assert bounds["left"] <= token["x"]
            assert bounds["top"] <= token["y"]
            assert bounds["right"] >= token["x"] + token["width"]
            assert bounds["bottom"] >= token["y"] + token["height"]
        assert bounds == _plasmapdf_bounds(tokens)
        assert entry["rawText"] == _plasmapdf_raw_text(tokens)
        assert layout.page_size(page) == {"width": 612.0, "height": 792.0}

    # Back again: the projected tokens are one run, so they resolve to one
    # segment holding every text token of the span whole.
    texted = [ranges[g] for g, (p, i, _) in enumerate(flat) if (p, i) in expected and ranges[g][0] < ranges[g][1]]
    segments = layout.segments_for_annotation(projected)
    if not texted:
        assert segments == []
        return
    assert segments == [(min(s for s, _ in texted), max(e for _, e in texted))]


@PROPERTY
@given(_pages_and_span())
def test_projection_matches_plasmapdf(
    case: tuple[list[dict[str, Any]], int, int],
) -> None:
    """Token for token, and box for box, PlasmaPDF's own projection.

    Two known PlasmaPDF faults are excluded: it records the first text
    token as starting one character late, so spans ending at offset 1 or
    earlier are skipped; and it pads every page but the last from a box that
    already holds the next page's first token, so only single-page spans and
    last pages have their bounds compared.
    """
    pages, start, end = case
    if end <= 1 or start >= end:
        return
    layout = LayoutIndex.from_pawls(copy.deepcopy(pages))
    assert layout is not None
    reference = build_translation_layer(copy.deepcopy(pages))
    theirs = {
        str(page): value
        for page, value in reference.convert_doc_span_to_opencontract_annotation_json(
            {"id": "span", "start": start, "end": end, "text": ""}
        ).items()
    }
    ours = layout.annotation_json_for_span(start, end)
    assert sorted(ours) == sorted(theirs)
    for key in ours:
        assert ours[key]["tokensJsons"] == theirs[key]["tokensJsons"]
        assert ours[key]["rawText"] == theirs[key]["rawText"]
    if ours:
        last = max(ours, key=int)
        assert ours[last]["bounds"] == theirs[last]["bounds"]


def test_projection_of_an_empty_span_is_empty() -> None:
    layout = LayoutIndex.from_pawls([{"page": {}, "tokens": [{"text": "word"}]}])
    assert layout is not None
    assert layout.annotation_json_for_span(2, 2) == {}
    assert layout.annotation_json_for_span(3, 1) == {}


def test_align_accepts_only_offset_neutral_differences() -> None:
    layout = LayoutIndex.from_pawls(
        [{"page": {}, "tokens": [{"text": "it\u00b4s"}, {"text": "\u2018quoted\u2019"}]}]
    )
    assert layout is not None
    assert layout.text == "it's \u2018quoted\u2019"  # only \u00b4 is consolidated
    # Older server text layers also folded curly quotes, and the stored text
    # can end with a newline: neither moves an offset.
    assert layout.align("it\u00b4s 'quoted'\n")
    assert not layout.align("its \u2018quoted\u2019")  # a character missing
    assert not layout.align("it's \u2018quotes\u2019")  # a character changed
    assert not layout.align("it's \u2018quoted\u2019 more")  # text past the tokens
    assert not layout.align("it's")
    source_text = "".join(["it's \u2018quoted\u2019", "\n"])
    fresh = LayoutIndex.from_pawls(
        [{"page": {}, "tokens": [{"text": "it\u00b4s"}, {"text": "\u2018quoted\u2019"}]}]
    )
    assert fresh is not None and fresh.align(source_text)
    assert fresh.text is source_text  # held once, the caller's copy
    assert fresh._token_text is None  # identical text: nothing kept besides
    # A folded document text still projects PlasmaPDF's token rawText.
    assert layout.align("it's 'quoted'")
    assert layout.annotation_json_for_span(0, 13)["0"]["rawText"] == "it's \u2018quoted\u2019"


_FOLDS = {"\u2018": "'", "\u2019": "'", "\u00b4": "'", "\u22c5": "."}


@PROPERTY
@given(_pages(), st.data())
def test_alignment_tolerates_folds_and_rejects_real_changes(
    pages: list[dict[str, Any]], data: st.DataObject
) -> None:
    layout = LayoutIndex.from_pawls(copy.deepcopy(pages))
    assert layout is not None
    text = layout.text
    folded = "".join(
        _FOLDS[c] if c in _FOLDS and data.draw(st.booleans()) else c for c in text
    ) + data.draw(st.sampled_from(["", "\n", " \n\n"]))
    fresh = LayoutIndex.from_pawls(copy.deepcopy(pages))
    assert fresh is not None and fresh.align(folded)
    # Offsets are untouched, so every token slices the same span.
    for g in range(fresh.token_count):
        start, end = fresh._starts[g], fresh._ends[g]
        assert len(folded[start:end]) == end - start
    if not text:
        return
    position = data.draw(st.integers(0, len(text) - 1))
    original = text[position]
    replacement = data.draw(
        st.sampled_from(list("xQ7 \u00e9")).filter(
            lambda c: c.translate(str.maketrans(_FOLDS))
            != original.translate(str.maketrans(_FOLDS))
        )
    )
    changed = text[:position] + replacement + text[position + 1 :]
    probe = LayoutIndex.from_pawls(copy.deepcopy(pages))
    assert probe is not None and not probe.align(changed)
    assert not probe.align(text[:position] + text[position + 1 :])  # deletion
    assert not probe.align(text[:position] + "x" + text[position:])  # insertion


def test_annotations_beyond_the_servers_decode_cap_are_not_truncated() -> None:
    from oc_extract.constants import COMPACT_JSON_MAX_TOTAL_TOKENS

    per_page = 20_000
    pages = [
        {"page": {}, "tokens": [{"text": "w"} for _ in range(per_page)]}
        for _ in range(3)
    ]
    assert 3 * per_page > COMPACT_JSON_MAX_TOTAL_TOKENS
    layout = LayoutIndex.from_pawls(pages)
    assert layout is not None
    whole_document = {
        "v": 2,
        "p": {str(p): {"b": [0, 0, 0, 0], "t": f"0-{per_page - 1}"} for p in range(3)},
    }
    # The server's own decoder stops at its cap ...
    assert len(list(iter_token_refs(whole_document))) < 3 * per_page
    # ... but the span needs only each run's ends, so nothing is cut off.
    assert layout.span_for_annotation(whole_document) == (0, len(layout.text))


def test_malformed_compact_entries_keep_every_later_position() -> None:
    compact = {
        "v": 2,
        "p": [
            "corrupt page",
            {"w": 612, "h": 792, "t": [["bad"], [1, 2, 3, 4, "kept"], [0, 0, 0, 0, "x", {"p": "i.png"}]]},
        ],
    }
    pages = expand_pawls_pages(compact)
    assert len(pages) == 2 and pages[0]["tokens"] == []
    tokens = pages[1]["tokens"]
    assert [t["text"] for t in tokens] == ["", "kept", "x"]  # placeholder first
    assert tokens[2]["is_image"] and tokens[2]["image_path"] == "i.png"
    layout = LayoutIndex.from_pawls(compact)
    assert layout is not None
    # Token 1 on page 1 is still "kept", as the annotation recorded it.
    start, end = layout.span_for_tokens([(1, 1)])
    assert layout.text[start:end] == "kept"


def test_runs_past_the_page_end_keep_their_in_range_tokens() -> None:
    layout = LayoutIndex.from_pawls(
        [{"page": {}, "tokens": [{"text": "a"}, {"text": ""}, {"text": "b"}, {"text": ""}]}]
    )
    assert layout is not None
    assert layout.text == "a  b "
    runs = {"v": 2, "p": {"0": {"t": "1-99"}}}
    start, end = layout.span_for_annotation(runs)
    assert layout.text[start:end] == "b"  # trimmed to text tokens, not clipped
    assert layout.span_for_annotation({"v": 2, "p": {"0": {"t": "3-3"}}}) is None
