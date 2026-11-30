"""Definitions, cross-references, paragraph chunks and text tables, and the
calculator, as pure functions."""

from __future__ import annotations

import time

import pytest

from oc_extract.calc import (
    CalculationError,
    evaluate,
    normalize_expression,
    results_agree,
)
from oc_extract.constants import MAX_CALCULATION_EXPONENT, MAX_EXPRESSION_CHARS
from oc_extract.layout import rows_from_boxes
from oc_extract.structure import (
    Reference,
    chunk_paragraphs,
    find_definitions,
    find_reference_targets,
    find_subpart,
    heading_level,
    match_definitions,
    parse_reference,
    parse_text_table,
    target_end,
    term_key,
)

# ----------------------------------------------------------------------
# Definitions
# ----------------------------------------------------------------------

CONTRACT = (
    'This Agreement is made between Acme Corp (the "Supplier") and Widget LLC '
    '(together with its Affiliates, the "Buyer" and, with the Supplier, the "Parties"). '
    "Terms have the meanings below.\n"
    "\n"
    '"Affiliate" means any entity that controls a Party. The words "include", '
    '"includes" and "including" are not limiting.\n'
    "\n"
    "“Net Sales” shall mean gross invoiced sales less returns.\n"
    "\n"
    '"Territory" has the meaning given in Schedule A.\n'
    "\n"
    'The price list (as amended from time to time and published on the portal of the Supplier under the heading "Prices") applies.\n'
)


def test_definitions_are_found_in_both_forms():
    definitions = find_definitions(CONTRACT)
    assert [(d.term, d.kind) for d in definitions] == [
        ("Supplier", "parenthetical"),
        ("Buyer", "parenthetical"),
        ("Parties", "parenthetical"),
        ("Affiliate", "means"),
        ("Net Sales", "means"),
        ("Territory", "means"),
    ]
    by_term = {d.term: d for d in definitions}
    affiliate = by_term["Affiliate"]
    # A "means" definition runs to the end of its paragraph.
    assert CONTRACT[affiliate.start : affiliate.end].startswith('"Affiliate" means any entity')
    assert CONTRACT[affiliate.start : affiliate.end].endswith("are not limiting.")
    assert CONTRACT[affiliate.term_start] == '"'
    # Curly quotes and "shall mean" are a definition too.
    net_sales = by_term["Net Sales"]
    assert CONTRACT[net_sales.start : net_sales.end] == "“Net Sales” shall mean gross invoiced sales less returns."
    # A parenthetical definition is the sentence it sits in.
    buyer = by_term["Buyer"]
    assert CONTRACT[buyer.start : buyer.end].startswith("This Agreement is made between")
    assert CONTRACT[buyer.start : buyer.end].endswith('the "Parties").')
    assert CONTRACT[buyer.term_start :].startswith('"Buyer"')
    # Quoted words that are not terms, and long asides, define nothing.
    assert "include" not in by_term and "Prices" not in by_term


def test_definitions_without_paragraph_breaks_end_at_the_next_definition():
    text = '"Fee" means ten dollars. "Term" means five years from signing. "Area" means the premises.'
    fee, term, area = find_definitions(text)
    assert text[fee.start : fee.end] == '"Fee" means ten dollars.'
    assert text[term.start : term.end] == '"Term" means five years from signing.'
    assert text[area.start : area.end] == '"Area" means the premises.'
    long_text = '"Fee" means ' + "x" * 5000
    [capped] = find_definitions(long_text)
    assert capped.end - capped.start == 1500
    assert find_definitions("No quoted terms here.") == []


def test_definitions_are_matched_by_term():
    definitions = find_definitions(CONTRACT)
    assert [d.term for d in match_definitions(definitions, "affiliates")] == ["Affiliate"]
    assert [d.term for d in match_definitions(definitions, ' "NET  sales" ')] == ["Net Sales"]
    assert [d.term for d in match_definitions(definitions, "Party")] == ["Parties"]
    # No exact match: terms that contain the words, closest in length first.
    assert [d.term for d in match_definitions(definitions, "Sales")] == ["Net Sales"]
    assert match_definitions(definitions, "Royalty") == []
    assert match_definitions(definitions, "") == [] and match_definitions(definitions, "of") == []
    assert term_key("  Net   SALES. ") == "net sales"


# ----------------------------------------------------------------------
# Cross-references
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Section 2.05(b)", Reference("section", "2.05", ("b",))),
        ("the Sections 4.1", Reference("section", "4.1")),
        ("§ 9.4", Reference("section", "9.4")),
        ("clause 12.3(a)(ii).", Reference("clause", "12.3", ("a", "ii"))),
        ("Schedule 1.01", Reference("schedule", "1.01")),
        ("EXHIBIT A-1", Reference("exhibit", "A-1")),
        ("Article VII", Reference("article", "VII")),
        ("9.4", Reference(None, "9.4")),
        ("paragraph 5", Reference("paragraph", "5")),
    ],
)
def test_references_are_parsed(text, expected):
    assert parse_reference(text) == expected


@pytest.mark.parametrize("text", ["the Agreement", "Confidential Information", "", "Section", "see Section 5 and 6"])
def test_text_that_is_not_a_reference_is_rejected(text):
    assert parse_reference(text) is None


AGREEMENT = (
    "ARTICLE II FEES\n"
    "\n"
    "2.1 Fees. The Customer shall pay the fees in Schedule B.\n"
    "\n"
    "2.10 Taxes. Fees exclude taxes.\n"
    "\n"
    "2.2 Late Payment.\n"
    "(a) Interest accrues at 1% per month.\n"
    "(b) The Provider may suspend the Services.\n"
    "\n"
    "ARTICLE III TERM\n"
    "\n"
    "3.1 Term. Three years.\n"
    "\n"
    "SCHEDULE B FEES\n"
    "\n"
    "Tier | Fee\n"
    "Basic | $10\n"
    "\n"
    "Schedule B-1 Discounts\n"
    "\n"
    "None.\n"
)


def resolve(reference: str) -> str:
    parsed = parse_reference(reference)
    [target, *_] = find_reference_targets(AGREEMENT, parsed)
    end = target_end(AGREEMENT, parsed, target)
    if parsed.parts:
        narrowed = find_subpart(AGREEMENT, target.start, end, parsed.parts)
        assert narrowed is not None
        return AGREEMENT[narrowed[0] : narrowed[1]]
    return AGREEMENT[target.start : end].strip()


BODY_NUMBERS = (
    "2.05 Prepayments\n"
    "(a) Optional. The Borrower may prepay:\n"
    "(i) in whole; or\n"
    "(ii) in part, on\n"
    "30 days notice and within\n"
    "3 Business Days after the request is made by the Agent in writing to the Borrower.\n"
    "Price | Quantity\n"
    "1 | $30.00\n"
    "(b) Mandatory. On a sale.\n"
    "\n"
    "2.06 Fees\n"
    "(a) A fee.\n"
    "(b) Another.\n"
    "\n"
    "3. TERM\n"
    "Three years.\n"
)


def provision(text: str, reference: str) -> str | None:
    parsed = parse_reference(reference)
    [target, *_] = find_reference_targets(text, parsed)
    end = target_end(text, parsed, target)
    if not parsed.parts:
        return text[target.start : end].strip()
    narrowed = find_subpart(text, target.start, end, parsed.parts)
    return None if narrowed is None else text[narrowed[0] : narrowed[1]]


def test_numbers_in_the_body_do_not_end_a_provision():
    # "30 days", "3 Business Days" and the table row "1 | $30.00" start
    # lines without starting a provision; "2.06" and "3. TERM" do.
    whole = provision(BODY_NUMBERS, "Section 2.05")
    assert whole.startswith("2.05 Prepayments") and whole.endswith("(b) Mandatory. On a sale.")
    assert provision(BODY_NUMBERS, "2.06") == "2.06 Fees\n(a) A fee.\n(b) Another."
    assert provision(BODY_NUMBERS, "Section 3") == "3. TERM\nThree years."


def test_a_sub_part_keeps_its_own_nested_parts():
    part = provision(BODY_NUMBERS, "2.05(a)")
    assert part.startswith("(a) Optional.") and "(ii) in part" in part and "1 | $30.00" in part
    assert "(b) Mandatory" not in part
    assert provision(BODY_NUMBERS, "2.05(a)(i)") == "(i) in whole; or"
    assert provision(BODY_NUMBERS, "2.05(a)(ii)").startswith("(ii) in part, on\n30 days notice")
    assert provision(BODY_NUMBERS, "2.05(b)") == "(b) Mandatory. On a sale."
    assert provision(BODY_NUMBERS, "Section 2.06(b)") == "(b) Another."
    assert provision(BODY_NUMBERS, "2.06(c)") is None
    # "(i)" may be the letter after (h) or the first numeral: both followers end it.
    lettered = "9.1 List\n(h) eighth\n(i) ninth\n(j) tenth\n"
    assert provision(lettered, "9.1(i)") == "(i) ninth"
    numbered = "9.2 List\n(1) first\n(2) second\n(3) third\n"
    assert provision(numbered, "9.2(2)") == "(2) second"


def test_contents_entries_and_long_lines():
    text = "2.05 Prepayments\t12\n2.05 Prepayments ..... 12\n2.05 Prepayments    12\n\n2.05 Prepayments\nBody.\n"
    targets = find_reference_targets(text, parse_reference("2.05"))
    assert [t.score for t in targets] == [3, 0, 0, 0]
    assert text[targets[0].start :].startswith("2.05 Prepayments\nBody.")
    # A heading that ends in a number is not a contents entry.
    assert find_reference_targets("Schedule 1\nRates.", parse_reference("Schedule 1"))[0].score == 3
    # Neither a very long line nor a text without blank lines is slow to read.
    started = time.monotonic()
    find_reference_targets("2.05" + " " * 20_000 + "x", parse_reference("2.05"))
    assert len(find_definitions('"Fee" means ten dollars. ' * 20_000)) == 20_000
    assert time.monotonic() - started < 5


def test_reference_targets_span_the_whole_provision():
    # "2.1" is not "2.10", and a provision ends at its next sibling.
    assert resolve("Section 2.1") == "2.1 Fees. The Customer shall pay the fees in Schedule B."
    assert resolve("2.10") == "2.10 Taxes. Fees exclude taxes."
    assert resolve("clause 2.2").endswith("(b) The Provider may suspend the Services.")
    assert resolve("Section 2.2(b)") == "(b) The Provider may suspend the Services."
    assert resolve("Section 2.2(a)") == "(a) Interest accrues at 1% per month."
    # An article runs to the next article; a schedule to the next schedule.
    assert resolve("Article II").startswith("ARTICLE II FEES") and "ARTICLE III" not in resolve("Article II")
    assert resolve("article iii") == "ARTICLE III TERM\n\n3.1 Term. Three years."
    assert resolve("Schedule B") == "SCHEDULE B FEES\n\nTier | Fee\nBasic | $10"
    assert resolve("Schedule B-1") == "Schedule B-1 Discounts\n\nNone."
    # A sentence that merely mentions the schedule is not its heading.
    assert len(find_reference_targets(AGREEMENT, parse_reference("Schedule B"))) == 1
    assert find_reference_targets(AGREEMENT, parse_reference("Exhibit C")) == []
    assert find_subpart(AGREEMENT, 0, len(AGREEMENT), ("z",)) is None
    assert find_reference_targets("Annexure 2 Pricing\nRates.", parse_reference("Annex 2"))


# ----------------------------------------------------------------------
# Paragraph chunks
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "line, level",
    [
        ("ARTICLE I DEFINITIONS", 1),
        ("Schedule 7.11 Minimum Ratio", 1),
        ("Exhibit A", 1),
        ("Section 2.05 Prepayments", 2),
        ("Section 1.01.2 Terms", 3),
        ("1. DEFINITIONS", 1),
        ("2.1 Fees", 2),
        ("10.2.3 Notices", 3),
        ("GOVERNING LAW", 1),
        ("MUTUAL NON-DISCLOSURE AGREEMENT", 1),
        ("2.1 The Customer shall pay the fees set out in the Order Form.", None),
        ("The parties agree as follows:", None),
        ("", None),
        ("OK", None),
        ("two\nlines", None),
        ("A" * 400, None),
        ("ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE TEN ELEVEN TWELVE THIRTEEN FOURTEEN FIFTEEN", None),
    ],
)
def test_headings_are_recognised_by_shape(line, level):
    assert heading_level(line) == level


def test_chunks_are_exact_slices_with_headings_split_off():
    text = (
        "SUPPLY AGREEMENT\n"
        "\n"
        "1. TERM\n"
        "This Agreement lasts three years from the Effective Date and renews for one year at a time unless either party objects in writing at least ninety days before the end of the term then running.\n"
        "\n"
        "Short one.\n"
        "\n"
        "Short two.\n"
        "\n"
        "   \n"
        "\n"
        "2. FEES\n"
        "\n" + "Fees are payable monthly. " * 120
    )
    chunks = chunk_paragraphs(text, max_chars=600, min_chars=100)
    pieces = [text[c.start : c.end] for c in chunks]
    assert all(piece == piece.strip() and piece for piece in pieces)
    assert all(a.end <= b.start for a, b in zip(chunks, chunks[1:]))
    assert [(text[c.start : c.end], c.heading_level) for c in chunks[:3]] == [
        ("SUPPLY AGREEMENT", 1),
        ("1. TERM", 1),
        (pieces[2], None),
    ]
    assert pieces[2].startswith("This Agreement lasts three years")
    # Two short paragraphs join; a heading never joins its neighbours.
    assert pieces[3] == "Short one.\n\nShort two."
    assert pieces[4] == "2. FEES" and chunks[4].heading_level == 1
    # The long paragraph is cut at sentence ends, within the limit.
    body = pieces[5:]
    assert len(body) > 4 and all(len(piece) <= 600 for piece in body)
    assert all(piece.endswith("monthly.") for piece in body)
    assert "".join(piece + " " for piece in body).strip() == ("Fees are payable monthly. " * 120).strip()
    assert chunk_paragraphs("") == [] and chunk_paragraphs(" \n\n ") == []


def test_long_text_without_sentences_is_still_cut():
    by_lines = "\n".join(f"line {n} " + "word " * 20 for n in range(40))
    assert all(c.end - c.start <= 500 for c in chunk_paragraphs(by_lines, max_chars=500))
    by_spaces = "word " * 400
    chunks = chunk_paragraphs(by_spaces, max_chars=300)
    assert len(chunks) > 5 and all(c.end - c.start <= 300 for c in chunks)
    assert all(by_spaces[c.start : c.end].endswith("word") for c in chunks)
    unbroken = "x" * 1000
    chunks = chunk_paragraphs(unbroken, max_chars=300)
    assert [c.end - c.start for c in chunks] == [300, 300, 300, 100]


# ----------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------


def test_text_tables_are_split_into_cells():
    assert parse_text_table("Lease Year | Annual Rate\n1 | $32.00\n\n2 | $33.00") == [
        ["Lease Year", "Annual Rate"],
        ["1", "$32.00"],
        ["2", "$33.00"],
    ]
    markdown = "| Year | Revenue |\n|---|---:|\n| 2023 | 1,500 |\n"
    assert parse_text_table(markdown) == [["Year", "Revenue"], ["2023", "1,500"]]
    assert parse_text_table("Year\tRevenue\n2023\t1,500") == [["Year", "Revenue"], ["2023", "1,500"]]
    assert parse_text_table("Year   Total revenue\n2023   1,500") == [["Year", "Total revenue"], ["2023", "1,500"]]
    assert parse_text_table("") == [] and parse_text_table(" \n ") == []


def test_rows_are_rebuilt_from_token_boxes():
    def token(x, y, text, height=10.0):
        return (float(x), float(y), 6.0 * len(text), height, text)

    tokens = [
        token(300, 100, "Rate"),
        token(50, 100.5, "Lease"),
        token(83, 100, "Year"),
        token(50, 130, "2"),
        token(300, 130, "$33.00"),
        token(50, 115, "1"),
        token(300, 114.6, "$32.00"),
    ]
    assert rows_from_boxes(tokens) == [["Lease Year", "Rate"], ["1", "$32.00"], ["2", "$33.00"]]
    assert rows_from_boxes([]) == []
    # Tokens without a size each make their own row.
    assert rows_from_boxes([(0.0, 0.0, 0.0, 0.0, "a"), (0.0, 5.0, 0.0, 0.0, "b")]) == [["a"], ["b"]]


# ----------------------------------------------------------------------
# Calculator
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("12500 * 34.5", 431250.0),
        (" 0.003 * (250000000 - 130000000) * 92 / 360 ", 92000.0),
        ("min(0.25 * 48000, 0.15 * 48000)", 7200.0),
        ("0.1 + 0.2", 0.3),
        ("-(3) + +2", -1),
        ("2 ** 10", 1024),
        ("7 // 2", 3),
        ("round(57421.875, 2)", 57421.88),
        ("round(1234567, -3)", 1235000),
        ("round(2.5)", 2),
        ("abs(-5)", 5),
        ("max(1, 2.5, 2)", 2.5),
        ("sum([1, 2, 3])", 6),
        ("sum(0.1, 0.2, 0.3)", 0.6),
        ("floor(3.7) + ceil(3.2)", 7),
        ("sqrt(16)", 4.0),
        ("1_000_000 / 4", 250000.0),
    ],
)
def test_arithmetic_is_evaluated(expression, expected):
    result = evaluate(expression)
    assert result == expected and type(result) is type(expected)


@pytest.mark.parametrize(
    "expression, problem",
    [
        ("", "empty"),
        ("1 / 0", "Division by zero"),
        ("48,000 * 12 +", "Not a valid expression"),
        ("$48000 * 12", "Not a valid expression"),
        ("5%", "% is not supported"),
        # Read as modulo this would silently give 0.
        ("48000 * 5% - 100", "% is not supported"),
        ("7 % 2", "% is not supported"),
        # Would spend minutes building a power of ten.
        ("round(5, -10000000)", "whole number of digits"),
        ("round(5, 10 ** 9)", "whole number of digits"),
        ("round(5.5, 1.5)", "whole number of digits"),
        ("__import__('os').system('true')", "Unsupported"),
        ("os.getcwd()", "Unsupported function"),
        ("rate * 12", "Unsupported syntax (Name)"),
        ("'a' * 3", "Only numbers"),
        ("True + 1", "Only numbers"),
        ("[1, 2][0]", "Unsupported syntax (Subscript)"),
        ("1 if 2 else 3", "Unsupported syntax (IfExp)"),
        ("round(2.5, ndigits=1)", "Keyword arguments"),
        ("max()", "needs at least one number"),
        ("~5", "Unsupported operator Invert"),
        ("5 | 3", "Unsupported operator BitOr"),
        (f"2 ** {MAX_CALCULATION_EXPONENT + 1}", "exponent is too large"),
        ("10.0 ** 1000", "too large"),
        ("9 ** 999", "too large"),
        ("((9 ** 99) ** 99) ** 99", "too large"),
        ("-(10 ** 31)", "too large"),
        ("(-8) ** 0.5", "not a real number"),
        ("sqrt(-1)", "Cannot evaluate"),
        ("1" + "+1" * 120, "too many terms"),
        ("9" * (MAX_EXPRESSION_CHARS + 1), "longer than"),
        ("(" * 220 + "1" + ")" * 220, "Not a valid expression"),
    ],
)
def test_anything_else_is_refused(expression, problem):
    with pytest.raises(CalculationError, match=problem.replace("(", r"\(").replace(")", r"\)")):
        evaluate(expression)


def test_results_and_expressions_are_compared_loosely():
    # A result restated to the cent still agrees; a different amount does not.
    assert results_agree(57421.875, 57421.88) and not results_agree(57421.875, 57430)
    assert normalize_expression(" 12500 *  34.5\n") == "12500*34.5"
