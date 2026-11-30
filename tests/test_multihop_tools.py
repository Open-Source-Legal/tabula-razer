"""The multi-hop tools, run through a real agent loop with a scripted model."""

from __future__ import annotations

import time

import pytest
from multihop_helpers import (
    BASE_RENT,
    BASE_RENT_DEFINITION,
    CREDIT,
    DEFINITIONS_HEADING,
    LEASE,
    MULTIHOP_BUNDLE,
    RENT_SCHEDULE_HEADING,
    RENT_TABLE,
    call_tool,
    extract,
    final,
    load_index,
    stored_document,
    tool_results,
)

from oc_extract import tools as tools_module
from oc_extract.constants import (
    CHUNK_ID_PREFIX,
    MAX_REFERENCE_TEXT_CHARS,
    MAX_REGEX_PATTERN_CHARS,
    MAX_SUBTREE_TEXT_CHARS,
    PROTOCOL_LEGACY,
)
from oc_extract.engine import DocumentContext
from oc_extract.index import DocumentIndex, TextSearchError
from oc_extract.layout import LayoutIndex
from oc_extract.models import Annotation, Column, Document, ExtractionStatus
from oc_extract.sources import SourceError
from oc_extract.sources.bundle import BundleSource

# ----------------------------------------------------------------------
# find_definition
# ----------------------------------------------------------------------


async def test_find_definition_returns_the_defining_text_and_cites_it():
    index = load_index()
    result, record, _ = await call_tool(index, "find_definition", {"term": "Base Rent"})
    [definition] = result["definitions"]
    assert definition["term"] == "Base Rent" and definition["kind"] == "means"
    assert definition["text"] == BASE_RENT_DEFINITION
    assert index.text[definition["start"] : definition["end"]] == BASE_RENT_DEFINITION
    assert definition["section_path"] == ["OFFICE LEASE", "2. DEFINITIONS"]
    assert index.get(definition["annotation_id"]).raw_text == BASE_RENT_DEFINITION
    # What the tool surfaced is the cell's citation.
    assert definition["annotation_id"] in record.sources


async def test_find_definition_handles_parentheticals_plurals_and_quotes():
    index = load_index()
    result, _, _ = await call_tool(index, "find_definition", {"term": "Landlord"})
    [definition] = result["definitions"]
    assert definition["kind"] == "parenthetical"
    assert "MERIDIAN WHARF PROPERTIES LLC" in definition["text"]
    assert definition["text"].startswith("This Office Lease")

    result, _, _ = await call_tool(index, "find_definition", {"term": '"Lease Years"'})
    assert [d["term"] for d in result["definitions"]] == ["Lease Year"]

    # Both ways a term is defined are returned, the "means" definition first.
    credit = load_index(CREDIT)
    result, _, _ = await call_tool(credit, "find_definition", {"term": "closing date"})
    assert [d["kind"] for d in result["definitions"]] == ["means"]
    assert "March 14, 2024" in result["definitions"][0]["text"]


async def test_find_definition_says_when_a_term_is_not_defined():
    result, record, _ = await call_tool(
        load_index(), "find_definition", {"term": "Rent Commencement Date"}
    )
    assert result["definitions"] == [] and "No definition" in result["note"]
    assert "Base Rent" in result["similar_defined_terms"]
    assert record.sources == []
    result, _, _ = await call_tool(load_index(), "find_definition", {"term": "Zebra"})
    assert "similar_defined_terms" not in result


def test_a_term_with_many_definitions_reports_how_many_more():
    text = "\n\n".join(f'"Fee" means amount number {n} in this part.' for n in range(8))
    index = DocumentIndex(Document(id="d", file_type="text/plain"), [], text, paragraph_fallback=True)
    assert len(index.find_definitions("Fee")) == 8
    assert index.defined_terms() == ["Fee"]


async def test_more_definitions_than_the_cap_are_counted():
    text = "\n\n".join(f'"Fee" means amount number {n} in this part.' for n in range(8))
    index = DocumentIndex(Document(id="d", file_type="text/plain"), [], text, paragraph_fallback=True)
    result, _, _ = await call_tool(index, "find_definition", {"term": "Fee"}, full_text_char_limit=0)
    assert len(result["definitions"]) == 5 and result["more_definitions"] == 3


# ----------------------------------------------------------------------
# resolve_reference
# ----------------------------------------------------------------------


async def test_resolve_reference_opens_sections_and_schedules():
    index = load_index()
    result, record, _ = await call_tool(index, "resolve_reference", {"reference": "Section 11.3"})
    [target] = result["targets"]
    assert target["text"].startswith("11.3 Tenant may, without Landlord's consent")
    assert index.text[target["start"] : target["end"]] == target["text"]
    assert target["truncated"] is False and "next_offset" not in target
    assert target["annotation_id"] in record.sources

    result, _, _ = await call_tool(index, "resolve_reference", {"reference": "Schedule 1"})
    [target] = result["targets"]
    assert target["annotation_id"] == RENT_SCHEDULE_HEADING
    assert target["heading"] == "SCHEDULE 1 BASE RENT SCHEDULE"
    assert "3 | $34.50" in target["text"] and "SCHEDULE 2" not in target["text"]


async def test_resolve_reference_narrows_to_a_sub_part():
    index = load_index(CREDIT)
    result, _, _ = await call_tool(
        index, "resolve_reference", {"reference": "Section 2.05(b)"}, full_text_char_limit=0
    )
    [target] = result["targets"]
    assert target["text"].startswith("(b) Mandatory; Dispositions.")
    assert "Applicable Prepayment Percentage" in target["text"]
    assert "(c) Mandatory; Overadvance" not in target["text"] and "note" not in target

    result, _, _ = await call_tool(
        index, "resolve_reference", {"reference": "section 2.05(z)"}, full_text_char_limit=0
    )
    [target] = result["targets"]
    assert "sub-part was not found" in target["note"]
    assert target["text"].startswith("Section 2.05 Prepayments") and "(c) Mandatory" in target["text"]


async def test_a_long_provision_is_cut_short_with_an_offset_to_continue_from():
    index = load_index(CREDIT)
    record, script = await extract(
        index,
        BASE_RENT,
        [
            ("resolve_reference", {"reference": "Article I"}),
            lambda messages: (
                "load_document_text",
                {"start": tool_results(messages)[0][1]["targets"][0]["next_offset"], "end": None},
            ),
            final(None),
        ],
        full_text_char_limit=0,
    )
    [(_, first), (_, rest)] = script.tool_results()
    [target] = first["targets"]
    assert target["heading"] == "ARTICLE I DEFINITIONS AND ACCOUNTING TERMS"
    assert target["truncated"] and len(target["text"]) == MAX_REFERENCE_TEXT_CHARS
    assert target["next_offset"] == target["start"] + MAX_REFERENCE_TEXT_CHARS
    assert rest["start"] == target["next_offset"]
    whole = index.text[target["start"] : target["end"]]
    assert whole.startswith(target["text"]) and whole.endswith("to preserve the original intent thereof.")
    assert (target["text"] + rest["text"]).startswith(whole)


async def test_resolve_reference_reports_what_it_cannot_find():
    for reference in ("Exhibit Q", "the Agreement", "Section 99.9"):
        result, record, _ = await call_tool(load_index(), "resolve_reference", {"reference": reference})
        assert result["targets"] == [] and "No provision" in result["note"]
        assert record.sources == []


def test_a_heading_outranks_its_table_of_contents_entry():
    text = (
        "TABLE OF CONTENTS\n"
        "Section 2.01 The Loans ........ 12\n"
        "Section 2.02 Fees ........ 14\n"
        "\n"
        "Section 2.01 The Loans\n"
        "Each Lender agrees to make loans.\n"
        "\n"
        "Section 2.02 Fees\n"
        "The Borrower shall pay fees.\n"
    )
    index = DocumentIndex(Document(id="d", file_type="text/plain"), [], text)
    body, contents = index.resolve_reference("Section 2.01")
    assert index.text[body.start : body.end] == (
        "Section 2.01 The Loans\nEach Lender agrees to make loans."
    )
    assert body.heading == "Section 2.01 The Loans" and body.annotation_id is None
    assert contents.heading.endswith("12")
    assert index.resolve_reference("") == [] and index.resolve_reference("2.03") == []


async def test_several_candidates_are_listed_with_the_likeliest_in_full():
    text = "Section 2.01 Loans ........ 12\n\nSection 2.01 Loans\nEach Lender agrees to lend.\n"
    index = DocumentIndex(Document(id="d", file_type="text/plain"), [], text, paragraph_fallback=True)
    result, _, _ = await call_tool(index, "resolve_reference", {"reference": "2.01"}, full_text_char_limit=0)
    first, second = result["targets"]
    assert first["text"] == "Section 2.01 Loans\nEach Lender agrees to lend."
    assert "text" not in second and second["start"] == 0
    assert "Several places match" in result["note"]


def test_a_sub_part_is_looked_for_inside_its_own_provision_only():
    # No line breaks, as in a PDF text layer: 2.05 has no (b), 2.06 does.
    clauses = [
        "2.05 Prepayments. (a) The Borrower may prepay at any time.",
        "2.06 Fees. (a) A commitment fee accrues. (b) An agency fee is payable.",
    ]
    text = " ".join(clauses)
    annotations = [
        Annotation(id=f"c{n}", raw_text=clause, structural=True, char_start=text.index(clause), char_end=text.index(clause) + len(clause))
        for n, clause in enumerate(clauses, start=1)
    ]
    index = DocumentIndex(Document(id="d", file_type="text/plain"), annotations, text)
    [hit] = index.resolve_reference("Section 2.05(b)")
    assert not hit.subpart_found and index.text[hit.start : hit.end] == clauses[0]
    [hit] = index.resolve_reference("Section 2.06(b)")
    assert hit.subpart_found and index.text[hit.start : hit.end] == "(b) An agency fee is payable."
    [hit] = index.resolve_reference("2.05(a)")
    assert index.text[hit.start : hit.end] == "(a) The Borrower may prepay at any time."


def test_a_provision_ends_where_its_text_says_when_the_tree_is_only_a_guess():
    text = (
        "Section 2.05 Prepayments\n"
        "\n"
        "The Borrower may prepay.\n"
        "\n"
        "2.06 The fee accrues at the rate stated in the fee letter delivered on the closing date.\n"
        "\n"
        "It is payable quarterly.\n"
    )
    # The paragraph fallback does not see "2.06 ..." as a heading (it reads
    # as a sentence), so its tree would run Section 2.05 on to the end.
    index = DocumentIndex(Document(id="d", file_type="text/plain"), [], text, paragraph_fallback=True)
    [hit] = index.resolve_reference("Section 2.05")
    assert index.text[hit.start : hit.end] == "Section 2.05 Prepayments\n\nThe Borrower may prepay."
    # A source's own tree is trusted over the shapes of the lines.
    paragraphs = [block for block in text.split("\n\n") if block.strip()]
    annotations = [
        Annotation(id=f"p{n}", raw_text=block.strip(), structural=True, parent_id=None if n == 0 else "p0", char_start=text.index(block.strip()), char_end=text.index(block.strip()) + len(block.strip()))
        for n, block in enumerate(paragraphs)
    ]
    sourced = DocumentIndex(Document(id="d", file_type="text/plain"), annotations, text)
    [hit] = sourced.resolve_reference("Section 2.05")
    assert sourced.text[hit.start : hit.end].endswith("It is payable quarterly.")


def test_a_provision_inside_a_line_is_found_through_its_annotation():
    # A PDF text layer has no line breaks: only the annotation marks the start.
    text = "MASTER AGREEMENT 4.1 Scope. Services are as ordered. 4.2 Fees. The fee is ten dollars. 4.3 Term. Five years."
    clauses = ["4.1 Scope. Services are as ordered.", "4.2 Fees. The fee is ten dollars.", "4.3 Term. Five years."]
    annotations = [
        Annotation(id=f"c{n}", raw_text=clause, structural=True, char_start=text.index(clause), char_end=text.index(clause) + len(clause))
        for n, clause in enumerate(clauses, start=1)
    ]
    index = DocumentIndex(Document(id="d", file_type="text/plain"), annotations, text)
    [hit] = index.resolve_reference("clause 4.2")
    assert hit.annotation_id == "c2" and index.text[hit.start : hit.end].startswith("4.2 Fees.")


# ----------------------------------------------------------------------
# search_text
# ----------------------------------------------------------------------


async def test_search_text_gives_offsets_context_and_a_place_to_resume():
    index = load_index()
    result, record, _ = await call_tool(
        index, "search_text", {"pattern": r"\$\d+\.\d{2}", "limit": 2}
    )
    assert [m["match"] for m in result["matches"]] == ["$32.00", "$33.00"]
    for match in result["matches"]:
        assert index.text[match["start"] : match["end"]] == match["match"]
        assert match["annotation_id"] == RENT_TABLE
        assert match["match"] in match["context"]
        assert index.text[match["context_start"] :].startswith(match["context"])
    assert index.text[result["next_start"] :].startswith("$34.50")
    assert result["text_is_synthetic"] is False
    assert RENT_TABLE in record.sources

    result, _, _ = await call_tool(
        index, "search_text", {"pattern": r"\$\d+\.\d{2}", "start": result["next_start"]}
    )
    assert [m["match"] for m in result["matches"]] == ["$34.50", "$35.50", "$36.75"]
    assert "next_start" not in result


async def test_search_text_literal_case_and_errors():
    index = load_index()
    result, _, _ = await call_tool(
        index, "search_text", {"pattern": "one-twelfth (1/12)", "regex": False}
    )
    assert [m["match"] for m in result["matches"]] == ["one-twelfth (1/12)"]
    result, _, _ = await call_tool(
        index, "search_text", {"pattern": "OFFICE LEASE", "ignore_case": False}
    )
    assert [m["start"] for m in result["matches"]] == [0]
    result, _, _ = await call_tool(index, "search_text", {"pattern": "office lease"})
    assert len(result["matches"]) > 1

    for pattern, problem in (
        ("(", "Not a valid regular expression"),
        ("", "The pattern is empty"),
        ("x" * (MAX_REGEX_PATTERN_CHARS + 1), "longer than"),
    ):
        result, _, _ = await call_tool(index, "search_text", {"pattern": pattern})
        assert problem in result["error"]
    with pytest.raises(TextSearchError):
        index.search_text("[")
    # Repeated groups are ordinary patterns.
    grouped = index.search_text(r"\$(\d+,)*\d+", limit=2).matches
    assert [index.text[m.start : m.end] for m in grouped] == ["$2,000,000", "$32"]
    # An offset past the end (or absurdly large) finds nothing; it does not raise.
    assert index.search_text("Lease", start=2**70).matches == []
    assert index.search_text("Lease", start=-5).matches[0].start == index.text.index("LEASE")
    # Empty matches are skipped rather than returned one per character.
    assert index.search_text("(?:zebra)*", limit=5).matches == []


async def test_a_pattern_that_takes_too_long_is_cut_off(monkeypatch):
    # The model writes the pattern after reading untrusted text, so a
    # pattern that backtracks without end must not stall the run.
    monkeypatch.setattr("oc_extract.index.TEXT_SEARCH_TIMEOUT_SECONDS", 0.2)
    text = "a" * 40 + "! " + "Fees are payable monthly. " * 200
    index = DocumentIndex(Document(id="d", file_type="text/plain"), [], text, paragraph_fallback=True)
    started = time.monotonic()
    result, record, _ = await call_tool(
        index, "search_text", {"pattern": "(a|aa)+$"}, full_text_char_limit=0
    )
    assert time.monotonic() - started < 5
    assert "took longer than 0.2 seconds" in result["error"]
    assert record.status is ExtractionStatus.NOT_FOUND
    with pytest.raises(TextSearchError, match="took longer"):
        index.search_text("(a|aa)+$")


async def test_search_text_stops_after_a_bounded_number_of_matches(monkeypatch):
    index = load_index()
    monkeypatch.setattr("oc_extract.index.MAX_TEXT_SEARCH_SCANNED", 5)
    # In scope: only the two tables. Every earlier match is counted and skipped.
    found = index.search_text(r"\d+", scope=index.scope("Table"))
    assert found.matches == [] and found.out_of_scope == 5 and not found.timed_out
    assert 0 < found.next_start < index.span(RENT_TABLE)[0]
    result, _, _ = await call_tool(
        index, "search_text", {"pattern": r"\d+", "start": index.span(RENT_TABLE)[0]}, column=TABLES_ONLY
    )
    assert len(result["matches"]) == 5 and result["next_start"] > index.span(RENT_TABLE)[0]

    # A match that runs on for pages is clipped, in its context too.
    result, _, _ = await call_tool(index, "search_text", {"pattern": r"[\s\S]+"})
    [match] = result["matches"]
    assert match["end"] - match["start"] == len(index.text) and len(match["match"]) <= 303
    assert len(match["context"]) <= 300 + 150

    # The time limit also ends a search that keeps finding matches.
    ticks = iter(range(100))
    monkeypatch.setattr("oc_extract.index._now", lambda: float(next(ticks)))
    result, _, _ = await call_tool(index, "search_text", {"pattern": "Lease", "limit": 50})
    assert len(result["matches"]) == 2 and "ran out of time" in result["note"]
    assert result["next_start"] == result["matches"][-1]["end"]


# ----------------------------------------------------------------------
# get_subtree_text continuation
# ----------------------------------------------------------------------


async def test_a_truncated_subtree_read_continues_from_next_offset():
    index = load_index(CREDIT)
    heading = "credit-001"  # the title: its subtree is the whole agreement
    whole, _ = index.subtree_text(heading, 10**9)
    assert len(whole) > 2 * MAX_SUBTREE_TEXT_CHARS

    def read_on(messages):
        previous = tool_results(messages)[-1][1]
        if previous["truncated"]:
            return "get_subtree_text", {"annotation_id": heading, "offset": previous["next_offset"]}
        return final(None)

    record, script = await extract(
        index,
        BASE_RENT,
        [("get_subtree_text", {"annotation_id": heading}), read_on],
        full_text_char_limit=0,
    )
    parts = [content for _, content in script.tool_results()]
    assert len(parts) == 3 and [p["truncated"] for p in parts] == [True, True, False]
    assert parts[0]["offset"] == 0 and parts[0]["next_offset"] == MAX_SUBTREE_TEXT_CHARS
    assert parts[1]["offset"] == MAX_SUBTREE_TEXT_CHARS and "next_offset" not in parts[2]
    assert "".join(p["text"] for p in parts) == whole
    assert {p["total_chars"] for p in parts} == {len(whole)}
    assert heading in record.sources

    result, _, _ = await call_tool(index, "get_subtree_text", {"annotation_id": "nope"})
    assert "No annotation with id 'nope'" in result["error"]
    # The first window is what the unpaged read has always returned.
    assert index.subtree_excerpt(heading, 500) == index.subtree_page(heading, 500)[:3]
    assert index.subtree_page(heading, 500, -5)[0] == whole[:500]


# ----------------------------------------------------------------------
# read_table
# ----------------------------------------------------------------------


async def test_read_table_parses_a_text_table_into_rows():
    index = load_index()
    result, record, _ = await call_tool(index, "read_table", {"annotation_id": RENT_TABLE})
    [table] = result["tables"]
    assert table["source"] == "text" and table["annotation_id"] == RENT_TABLE
    assert table["rows"][0] == ["Lease Year", "Annual Rate per Rentable Square Foot"]
    assert table["rows"][3] == ["3", "$34.50"]
    assert (table["row_count"], table["truncated"]) == (6, False)
    # The document's own wording rides along, to quote from.
    assert table["text"] == index.text[table["start"] : table["end"]]
    assert RENT_TABLE in record.sources

    # A schedule heading leads to the table under it.
    result, _, _ = await call_tool(index, "read_table", {"annotation_id": RENT_SCHEDULE_HEADING})
    assert [t["annotation_id"] for t in result["tables"]] == [RENT_TABLE]
    # An unlabelled block can be read as a table by its offsets.
    start, end = index.span(RENT_TABLE)
    result, record, _ = await call_tool(index, "read_table", {"start": start, "end": end + 10**6})
    [table] = result["tables"]
    assert table["annotation_id"] is None and table["rows"][1] == ["1", "$32.00"]
    assert RENT_TABLE in record.sources


async def test_read_table_errors_and_limits(monkeypatch):
    index = load_index()
    result, _, _ = await call_tool(index, "read_table", {"annotation_id": "nope"})
    assert "No annotation with id" in result["error"]
    for args in ({}, {"start": 5}, {"start": 9, "end": 3}):
        result, _, _ = await call_tool(index, "read_table", args)
        assert result["error"] == "Give an annotation_id, or both start and end offsets."

    unplaced = DocumentIndex(
        Document(id="d", file_type="text/plain"),
        [Annotation(id="t", raw_text="a | b", label="Table")],
        "Text that does not hold the table.",
    )
    result, _, _ = await call_tool(unplaced, "read_table", {"annotation_id": "t"})
    assert "has no position in the document text" in result["error"]

    monkeypatch.setattr(tools_module, "MAX_TABLE_CHARS", 60)
    result, _, _ = await call_tool(index, "read_table", {"annotation_id": DEFINITIONS_HEADING})
    # No table under the definitions heading: it is read as one, and cut short.
    [table] = result["tables"]
    assert table["annotation_id"] == DEFINITIONS_HEADING and table["truncated"] is False
    result, _, _ = await call_tool(index, "read_table", {"annotation_id": index.document and "lease-001"})
    [first, *_] = result["tables"]
    assert first["truncated"] is True and len(result["tables"]) <= 2


def pdf_table_index() -> DocumentIndex:
    """A one-page PDF whose text layer flattens a three-column table."""
    rows = [
        ["Lease Year", "Annual Rate", "Monthly Rent"],
        ["1", "$32.00", "$33,333.33"],
        ["2", "$33.00", "$34,375.00"],
    ]
    columns = [50.0, 200.0, 350.0]
    tokens = [{"x": 50, "y": 60, "width": 60, "height": 10, "text": "SCHEDULE"}]
    for row_number, row in enumerate(rows):
        for column, cell in zip(columns, row):
            x = column
            for word in cell.split():
                # Baselines wobble by a fraction of a point, as in real PDFs.
                tokens.append({"x": x, "y": 100 + 15 * row_number + (0.4 if x > 300 else 0), "width": 6 * len(word), "height": 10, "text": word})
                x += 6 * len(word) + 3
    layout = LayoutIndex.from_pawls([{"page": {"width": 612, "height": 792, "index": 0}, "tokens": tokens}])
    refs = [{"pageIndex": 0, "tokenIndex": i} for i in range(1, len(tokens))]
    table = Annotation(
        id="pdf-table",
        raw_text="",
        label="Table",
        structural=True,
        annotation_json={"0": {"bounds": {"top": 95, "bottom": 145, "left": 45, "right": 450}, "tokensJsons": refs, "rawText": ""}},
    )
    return DocumentIndex(Document(id="pdf", file_type="application/pdf"), [table], layout=layout)


async def test_read_table_rebuilds_rows_from_token_boxes():
    index = pdf_table_index()
    assert index.layout is not None
    # The text layer runs the cells together.
    assert "Lease Year Annual Rate Monthly Rent 1 $32.00 $33,333.33 2" in index.text
    result, _, _ = await call_tool(index, "read_table", {"annotation_id": "pdf-table"})
    [table] = result["tables"]
    assert table["source"] == "tokens" and "text" not in table
    assert table["rows"] == [
        ["Lease Year", "Annual Rate", "Monthly Rent"],
        ["1", "$32.00", "$33,333.33"],
        ["2", "$33.00", "$34,375.00"],
    ]
    # By offsets too, and a span with no tokens falls back to the text.
    start, end = index.span("pdf-table")
    assert index.table_rows(start, end) == (table["rows"], "tokens")
    assert index.layout.rows_for_span(5, 5) == []
    assert index.layout.page_at(0) == 0 and index.layout.page_at(10**6) == 0
    assert LayoutIndex.from_pawls([{"page": {"width": 1, "height": 1, "index": 0}, "tokens": []}]).page_at(3) == 0


# ----------------------------------------------------------------------
# calculate
# ----------------------------------------------------------------------


async def test_calculate_returns_the_result_or_says_why_not():
    result, record, _ = await call_tool(load_index(), "calculate", {"expression": " 0.5 * 49440 * 18 "})
    assert result == {"expression": "0.5 * 49440 * 18", "result": 444960.0}
    # Recorded even though the agent then said nothing about it.
    [step] = record.reasoning
    assert step.kind == "computation" and step.computation.result == 444960.0
    result, _, _ = await call_tool(load_index(), "calculate", {"expression": "48,000 * 12"})
    assert "error" in result
    result, _, _ = await call_tool(load_index(), "calculate", {"expression": "__import__('os')"})
    assert "Unsupported function" in result["error"]


# ----------------------------------------------------------------------
# Enforced limit_to_label and must_contain_text
# ----------------------------------------------------------------------

TABLES_ONLY = Column(
    id="c",
    name="Rate",
    query="What is the Annual Rate for the third Lease Year?",
    output_type="float",
    limit_to_label="Table",
)


async def test_limit_to_label_keeps_search_inside_the_labelled_content():
    index = load_index()
    scope = index.scope("Table")
    assert RENT_TABLE in scope and RENT_SCHEDULE_HEADING in scope and "lease-001" in scope
    definition = index.find_definitions("Annual Rate")[0]
    definition_id = index.most_specific(definition.term_start, definition.term_start + 1)
    assert definition_id not in scope

    # Unconstrained, the definition is the best hit.
    hits, _, _ = await call_tool(index, "search_annotations", {"query": "Annual Rate"})
    assert hits[0]["annotation_id"] == definition_id
    hits, record, _ = await call_tool(
        index, "search_annotations", {"query": "Annual Rate"}, column=TABLES_ONLY
    )
    assert hits and {hit["annotation_id"] for hit in hits} <= scope
    assert RENT_TABLE in [hit["annotation_id"] for hit in hits]
    assert set(record.sources) <= scope

    # Regex matches outside the scope are counted, not shown.
    result, _, _ = await call_tool(
        index, "search_text", {"pattern": "Annual Rate"}, column=TABLES_ONLY
    )
    assert [m["annotation_id"] for m in result["matches"]] == [RENT_TABLE]
    assert "further match(es) were left out" in result["note"]
    assert "labelled 'Table'" in result["note"]

    async def semantic(query: str, limit: int):
        return [(definition_id, 0.9), (RENT_TABLE, 0.8), ("missing", 0.7)]

    record, script = await extract(
        index,
        TABLES_ONLY,
        [("similarity_search", {"query": "annual rate"}), final(None)],
        semantic=semantic,
    )
    [(_, hits)] = script.tool_results()
    assert [hit["annotation_id"] for hit in hits] == [RENT_TABLE]

    # The legacy protocol states the constraint without enforcing it.
    record, script = await extract(
        index,
        TABLES_ONLY,
        [("search_annotations", {"query": "Annual Rate"}), ("final_result", {"response": None})],
        protocol=PROTOCOL_LEGACY,
    )
    assert script.tool_results()[0][1][0]["annotation_id"] == definition_id


async def test_a_label_no_annotation_carries_narrows_nothing():
    index = load_index()
    assert index.scope("Governing Law Clause") is None and index.scope() is None
    column = TABLES_ONLY.model_copy(update={"limit_to_label": "Governing Law Clause"})
    hits, _, _ = await call_tool(index, "search_annotations", {"query": "Annual Rate"}, column=column)
    assert isinstance(hits, list) and len(hits) > 1


async def test_must_contain_text_keeps_search_inside_sections_that_contain_it():
    index = load_index()
    scope = index.scope(None, "Permitted  TRANSFEREE")
    by_text = {a.raw_text[:4]: a.id for a in index.annotations}
    # The clauses of Article 11 and the definitions (one defines the term) are in.
    assert {by_text["11.1"], by_text["11.2"], by_text["11.3"], DEFINITIONS_HEADING} <= scope
    assert by_text["13.1"] not in scope and RENT_TABLE not in scope
    # Both constraints together: nothing is both a table and in such a section.
    both = index.scope("Table", "Permitted Transferee")
    assert both is not None and RENT_TABLE not in both

    column = Column(id="c", name="Assign", query="May Tenant assign?", output_type="bool", must_contain_text="Permitted Transferee")
    hits, _, _ = await call_tool(index, "search_annotations", {"query": "laws State Washington governed"}, column=column)
    assert hits == []
    hits, _, _ = await call_tool(index, "search_annotations", {"query": "assign Lease consent"}, column=column)
    assert hits and {hit["annotation_id"] for hit in hits} <= scope


async def test_text_that_appears_nowhere_leaves_nothing_in_scope():
    index = load_index()
    assert index.scope(None, "zebra crossing") == frozenset()
    column = Column(id="c", name="n", query="q", output_type="str", must_contain_text="zebra crossing")
    for tool, args in (("search_annotations", {"query": "rent"}), ("similarity_search", {"query": "rent"})):
        record, script = await extract(
            index, column, [(tool, args), final(None)], semantic=lambda q, k: None
        )
        [(_, result)] = script.tool_results()
        assert "in a section containing 'zebra crossing'" in result["note"]
        assert "Nothing in this document meets that" in result["note"]
        assert record.status is ExtractionStatus.NOT_FOUND


async def test_similarity_search_reports_unavailability_and_failures():
    index = load_index()
    result, _, _ = await call_tool(index, "search_annotations", {"query": "rent", "limit": 1})
    assert len(result) == 1

    async def failing(query: str, limit: int):
        raise SourceError("embedding service down")

    record, script = await extract(
        index, BASE_RENT, [("similarity_search", {"query": "rent"}), final(None)], semantic=failing
    )
    assert "embedding service down" in script.tool_results()[0][1]["error"]

    async def denied(query: str, limit: int):
        raise PermissionError("forbidden")

    record, _ = await extract(
        index, BASE_RENT, [("similarity_search", {"query": "rent"}), final(None)], semantic=denied
    )
    assert record.status is ExtractionStatus.FAILED and "PermissionError" in record.error

    deps = tools_module.ExtractionDeps(index=index)

    class Context:
        pass

    context = Context()
    context.deps = deps
    assert "unavailable" in (await tools_module.similarity_search_scoped(context, "rent"))["error"]


# ----------------------------------------------------------------------
# Definition-aware ranking
# ----------------------------------------------------------------------


def test_search_ranks_the_definition_of_a_named_term_first():
    paragraphs = [
        "The Borrower shall pay the Commitment Fee quarterly in arrears.",
        "The Commitment Fee accrues from the Closing Date.",
        '"Commitment Fee" means 0.25% per annum of the unused Commitments.',
        "Notices shall be in writing.",
    ]
    text = "\n\n".join(paragraphs)
    annotations = [
        Annotation(id=f"p{n}", raw_text=p, structural=True, char_start=text.index(p), char_end=text.index(p) + len(p))
        for n, p in enumerate(paragraphs, start=1)
    ]
    index = DocumentIndex(Document(id="d", file_type="text/plain"), annotations, text)
    assert [a.id for a, _ in index.search("what is the Commitment Fee")] == ["p1", "p2", "p3"]
    boosted = index.search("what is the Commitment Fee", definition_boost=True)
    assert [a.id for a, _ in boosted] == ["p3", "p1", "p2"]
    assert boosted[0][1] > boosted[1][1]
    # A query that names no defined term is ranked as before.
    assert index.search("writing notices", definition_boost=True) == index.search("writing notices")
    assert index.search("Commitment Fee", definition_boost=True, scope={"p1"})[0][0].id == "p1"


async def test_the_multi_hop_search_tool_uses_the_definition_boost():
    index = load_index(CREDIT)
    hits, _, _ = await call_tool(
        index, "search_annotations", {"query": "Pricing Level", "limit": 3}, full_text_char_limit=0
    )
    assert hits[0]["text"].startswith('"Pricing Level" means')
    assert hits[0]["score"] > hits[1]["score"]


# ----------------------------------------------------------------------
# Paragraph-chunk fallback
# ----------------------------------------------------------------------


async def test_a_document_without_annotations_gets_paragraph_annotations():
    index = load_index(annotations=False, paragraph_fallback=True)
    assert len(index) > 40 and not index.text_is_synthetic
    assert index.synthetic_annotation_ids == {a.id for a in index.annotations}
    assert all(a.id.startswith(CHUNK_ID_PREFIX) and a.structural for a in index.annotations)
    for annotation in index.annotations:
        start, end = index.span(annotation.id)
        assert index.text[start:end] == annotation.raw_text
    # Headings are recognised and parent what follows them.
    outline = [(depth, a.raw_text) for depth, a in index.outline(0)]
    assert (0, "2. DEFINITIONS") in outline and (0, "SCHEDULE 1 BASE RENT SCHEDULE") in outline
    definitions = next(a for a in index.annotations if a.raw_text == "2. DEFINITIONS")
    assert definitions.label == "Section Header"
    assert any(c.raw_text.startswith('"Base Rent" means') or '"Base Rent" means' in c.raw_text for c in index.children(definitions.id))

    record, script = await extract(
        index,
        BASE_RENT,
        [
            ("search_annotations", {"query": "Base Rent Annual Rate"}),
            ("find_definition", {"term": "Base Rent"}),
            final(431250.0, [{"quote": BASE_RENT_DEFINITION}]),
        ],
    )
    (_, hits), (_, found) = script.tool_results()
    assert hits and all(hit["annotation_id"].startswith(CHUNK_ID_PREFIX) for hit in hits)
    assert found["definitions"][0]["annotation_id"].startswith(CHUNK_ID_PREFIX)
    # The chunks exist only in this index, so they are not reported as sources.
    assert record.sources == []
    [entry] = record.evidence
    assert entry.verified and entry.annotation_ids[0].startswith(CHUNK_ID_PREFIX)

    assert len(load_index(annotations=False)) == 0
    assert len(load_index(annotations=True, paragraph_fallback=True).synthetic_annotation_ids) == 0


async def test_the_fallback_is_on_when_loading_a_document_and_off_for_legacy(tmp_path):
    stored = stored_document(LEASE)
    bundle = tmp_path / "bundle.json"
    bundle.write_text(
        '{"documents": [{"id": "plain", "title": "Lease", "file_type": "text/plain", "text": '
        + __import__("json").dumps(stored["text"])
        + "}]}",
        encoding="utf-8",
    )
    source = BundleSource.from_path(bundle)
    document = Document(id="plain", title="Lease", file_type="text/plain")
    context = await DocumentContext.load(source, document, None)
    assert len(context.index) > 40
    legacy = await DocumentContext.load(source, document, None, paragraph_fallback=False)
    assert len(legacy.index) == 0
    assert await BundleSource.from_path(MULTIHOP_BUNDLE).list_extract_ids() == ["ex-credit", "ex-msa", "ex-lease"]


def test_fallback_chunks_of_a_pdf_know_their_page():
    pages = [
        {"page": {"width": 612, "height": 792, "index": n}, "tokens": [{"x": 50 + 40 * i, "y": 100, "width": 35, "height": 10, "text": word} for i, word in enumerate(words)]}
        for n, words in enumerate((["First", "page", "text."], ["Second", "page", "text."]))
    ]
    layout = LayoutIndex.from_pawls(pages)
    index = DocumentIndex(Document(id="pdf", file_type="application/pdf"), [], layout=layout, paragraph_fallback=True)
    assert index.text == "First page text. Second page text." and len(index) == 1
    assert layout.page_at(index.text.index("Second")) == 1
    # A document with neither text nor annotations stays empty.
    empty = DocumentIndex(Document(id="e"), [], "", paragraph_fallback=True)
    assert len(empty) == 0 and empty.text_is_synthetic
