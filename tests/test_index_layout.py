"""The document index with native OpenContracts positions and a PAWLS layer.

The index never drops an annotation or alters the text: native positions
are used only where they are verifiably about this text, and everything else
falls back to the existing text search.
"""

from __future__ import annotations

import copy
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st
from test_layout import _flat, _pages, _reference_text

from oc_extract.grounding import ground_value
from oc_extract.index import DocumentIndex, NativeLocation
from oc_extract.layout import LayoutIndex
from oc_extract.models import Annotation, Document

PDF = Document(id="d", file_type="application/pdf")
DOCX = Document(
    id="d",
    file_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
)
TEXT = Document(id="d", file_type="text/plain")


def _layout(*pages: list[str]) -> LayoutIndex:
    layout = LayoutIndex.from_pawls(
        [
            {
                "page": {"width": 612, "height": 792, "index": i},
                "tokens": [
                    {"x": 10.0 * j, "y": 5.0, "width": 8.0, "height": 4.0, "text": w}
                    for j, w in enumerate(words)
                ],
            }
            for i, words in enumerate(pages)
        ]
    )
    assert layout is not None
    return layout


def _tokens(page: int, *indices: int) -> dict[str, Any]:
    return {
        str(page): {
            "bounds": {"top": 0, "bottom": 0, "left": 0, "right": 0},
            "tokensJsons": [{"pageIndex": page, "tokenIndex": i} for i in indices],
            "rawText": "",
        }
    }


def test_a_layer_for_a_different_text_is_not_used():
    layout = _layout(["the", "parties", "agree"])
    text = "THE PARTIES agree, as follows."
    annotation = Annotation(id="a", raw_text="agree", annotation_json=_tokens(0, 2))
    index = DocumentIndex(PDF, [annotation], text, layout=layout)
    assert index.layout is None
    assert index.text is text  # the source's text, untouched
    assert len(index) == 1
    assert index.span("a") == (12, 17)  # located by its text instead
    assert index.native_location(12, 17) == NativeLocation(
        "SPAN_LABEL", None, {"start": 12, "end": 17, "text": "agree"}
    )


def test_a_pdf_without_text_takes_the_layer_text():
    layout = _layout(["Governing", "law"], ["Delaware"])
    annotation = Annotation(id="a", raw_text="wrong text", annotation_json=_tokens(1, 0))
    index = DocumentIndex(PDF, [annotation], "", layout=layout)
    assert not index.text_is_synthetic
    assert index.text == "Governing law Delaware"
    assert index.layout is layout
    assert index.span("a") == (14, 22)


def test_docx_pawls_never_stand_in_for_the_text():
    layout = _layout(["display", "only"])
    annotation = Annotation(id="a", raw_text="Clause one", structural=True)
    index = DocumentIndex(DOCX, [annotation], "", layout=layout)
    assert index.text_is_synthetic
    assert index.text == "Clause one"
    assert index.layout is None
    assert index.native_location(0, 6) is None  # rebuilt text: no native form


def test_span_json_is_used_only_when_it_matches_the_text():
    text = "Party: Acme. Party: Globex."
    annotations = [
        Annotation(
            id="exact",
            raw_text="Party",
            annotation_json={"start": 13, "end": 18, "text": "Party"},
        ),
        Annotation(
            id="no-text",
            raw_text="Party",
            annotation_json={"start": 13, "end": 18},
        ),
        Annotation(
            id="stale",
            raw_text="Globex",
            annotation_json={"start": 0, "end": 6, "text": "Globex"},
        ),
        Annotation(
            id="out-of-range",
            raw_text="Acme",
            annotation_json={"start": 7, "end": 999},
        ),
        Annotation(id="tokens-without-layer", raw_text="Acme", annotation_json=_tokens(0, 1)),
    ]
    index = DocumentIndex(TEXT, annotations, text)
    assert index.span("exact") == (13, 18)  # the second "Party", as stated
    assert index.span("no-text") == (13, 18)
    assert index.span("stale") == (20, 26)  # wrong offsets: found by text
    assert index.span("out-of-range") == (7, 11)
    assert index.span("tokens-without-layer") == (7, 11)
    assert len(index) == len(annotations)


def test_explicit_offsets_still_win():
    layout = _layout(["alpha", "beta"])
    annotation = Annotation(
        id="a", raw_text="", char_start=0, char_end=5, annotation_json=_tokens(0, 1)
    )
    index = DocumentIndex(PDF, [annotation], layout.text, layout=layout)
    assert index.span("a") == (0, 5)


def test_native_location_on_the_layer():
    layout = _layout(["one", "two"], ["three"])
    index = DocumentIndex(PDF, [], layout.text, layout=layout)
    location = index.native_location(4, 13)
    assert (location.annotation_type, location.page) == ("TOKEN_LABEL", 0)
    pages = location.annotation_json
    assert list(pages) == ["0", "1"]
    assert pages["0"]["rawText"] == "two" and pages["1"]["rawText"] == "three"
    assert location.page_sizes == {
        "0": {"width": 612.0, "height": 792.0},
        "1": {"width": 612.0, "height": 792.0},
    }
    assert index.native_location(3, 4) is None  # only the separating space
    assert index.native_location(5, 5) is None
    assert index.native_location(0, 99) is None


@st.composite
def _annotated(draw: st.DrawFn) -> tuple[list[dict[str, Any]], list[Annotation]]:
    pages = draw(_pages())
    flat = _flat(pages)
    annotations = []
    for n in range(draw(st.integers(0, 8)) if flat else 0):
        first = draw(st.integers(0, len(flat) - 1))
        last = draw(st.integers(first, min(len(flat) - 1, first + 6)))
        by_page: dict[str, Any] = {}
        for p, i, _ in flat[first : last + 1]:
            entry = by_page.setdefault(
                str(p), {"bounds": {}, "tokensJsons": [], "rawText": ""}
            )
            entry["tokensJsons"].append({"pageIndex": p, "tokenIndex": i})
        # rawText that matches nothing: only the native position can place it.
        annotations.append(
            Annotation(id=f"a{n}", raw_text="☃ not in text", annotation_json=by_page)
        )
    return pages, annotations


@settings(max_examples=150, deadline=None)
@given(_annotated())
def test_every_token_annotation_is_kept_and_placed_by_its_tokens(
    case: tuple[list[dict[str, Any]], list[Annotation]],
) -> None:
    pages, annotations = case
    layout = LayoutIndex.from_pawls(copy.deepcopy(pages))
    assert layout is not None
    text, ranges = _reference_text(pages)
    index = DocumentIndex(PDF, annotations, text, layout=layout)
    assert len(index) == len(annotations)
    if not text:
        # Only images and empty tokens: there is no text to place spans in,
        # so the index rebuilds one from the annotations, as without a layer.
        assert index.text_is_synthetic and index.layout is None
        return
    assert index.text is text
    global_index = {(p, i): g for g, (p, i, _) in enumerate(_flat(pages))}
    for annotation in annotations:
        covered = [
            ranges[global_index[(ref["pageIndex"], ref["tokenIndex"])]]
            for page in annotation.annotation_json.values()
            for ref in page["tokensJsons"]
        ]
        covered = [r for r in covered if r[0] < r[1]]
        segments = index.segments(annotation.id)
        if not covered:
            assert segments == ()  # only images/empty tokens: nothing to place
            continue
        assert segments == tuple(layout.segments_for_annotation(annotation.annotation_json))
        for start, end in covered:  # every referenced word, whole
            assert any(s <= start and end <= e for s, e in segments)
        # The text the index attributes to the annotation is exactly its own
        # tokens' text: nothing from tokens it did not reference.
        referenced = {
            global_index[(ref["pageIndex"], ref["tokenIndex"])]
            for page in annotation.annotation_json.values()
            for ref in page["tokensJsons"]
        }
        for g, (start, end) in enumerate(ranges):
            if start < end and g not in referenced:
                assert all(end <= s or start >= e for s, e in segments)
        assert index.span(annotation.id) == (segments[0][0], segments[-1][1])


def test_non_adjacent_tokens_cover_only_their_own_text():
    layout = _layout(["The", "Buyer", "shall", "not", "assign", "this", "Agreement"])
    # Tokens 1 and 4 only: "Buyer" ... "assign", deliberately skipping 2-3.
    annotation = Annotation(
        id="a", raw_text="Buyer assign", annotation_json=_tokens(0, 1, 4)
    )
    paragraph = Annotation(id="p", raw_text=layout.text, char_start=0, char_end=len(layout.text))
    index = DocumentIndex(PDF, [annotation, paragraph], layout.text, layout=layout)
    text = index.text
    assert [text[s:e] for s, e in index.segments("a")] == ["Buyer", "assign"]
    assert index.span("a") == (4, 26)  # the extent, for ordering only
    # A match inside the gap is not covered by the annotation ...
    gap = text.index("shall not")
    assert [a.id for a in index.annotations_covering(gap, gap + 9)] == ["p"]
    # ... while a match in one of its segments is.
    assert [a.id for a in index.annotations_covering(4, 9)] == ["a", "p"]
    # Grounding searches the cited annotation's segments, never its gap, so
    # "shall not" is found in the paragraph text instead.
    [span] = ground_value("shall not", index, ["a"])
    assert span.annotation_ids == ["p"]


def test_grounding_carries_page_sizes():
    layout = _layout(["Governing", "law"], ["Delaware"])
    index = DocumentIndex(PDF, [], layout.text, layout=layout)
    [span] = ground_value("law Delaware", index)
    assert sorted(span.annotation_json) == sorted(span.page_sizes) == ["0", "1"]
    assert span.page_sizes["1"] == {"width": 612.0, "height": 792.0}
    [text_span] = ground_value("Delaware", DocumentIndex(TEXT, [], "In Delaware."))
    assert text_span.page_sizes is None
