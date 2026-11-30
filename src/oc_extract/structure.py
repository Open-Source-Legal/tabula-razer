"""Read contract structure out of plain text.

Pure functions over a document's text, used by
:class:`~oc_extract.index.DocumentIndex` and the multi-hop tools:

* :func:`find_definitions` — where defined terms are given their meaning
  (``"Term" means ...`` and ``(the "Term")``);
* :func:`parse_reference` / :func:`find_reference_targets` — where a
  cross-reference such as ``Section 2.05(b)`` or ``Schedule 1`` points;
* :func:`chunk_paragraphs` — paragraph-sized pieces of a text that came
  without annotations, with headings recognised so they still form a tree;
* :func:`parse_text_table` — rows and cells of a table written as text.

Every offset is a character offset into the text that was passed in.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from oc_extract.constants import (
    MAX_CHUNK_CHARS,
    MAX_DEFINED_TERM_CHARS,
    MAX_DEFINITION_CHARS,
    MAX_HEADING_LINE_CHARS,
    MIN_CHUNK_CHARS,
)

# ----------------------------------------------------------------------
# Defined terms
# ----------------------------------------------------------------------

_OPEN_QUOTES = "\"“"
_CLOSE_QUOTES = "\"”"
_TERM = (
    f"[{_OPEN_QUOTES}]"
    f"([^{_OPEN_QUOTES}{_CLOSE_QUOTES}\\n]{{2,{MAX_DEFINED_TERM_CHARS}}})"
    f"[{_CLOSE_QUOTES}]"
)
_TERM_RE = re.compile(_TERM)
#: ``"Term" means ...`` and its variants.
_MEANS_RE = re.compile(
    _TERM
    + r"\s*(?:\([^)\n]{0,40}\)\s*)?"
    + r"(?:(?:shall|will)\s+(?:mean|have|be|include|refer)\b"
    + r"|means?\b|has\s+the\s+meaning|have\s+the\s+meaning"
    + r"|is\s+defined|are\s+defined|refers?\s+to\b|includes?\b|:)",
    re.IGNORECASE,
)
_PARENTHESIS_RE = re.compile(r"\(([^()\n]{0,240})\)")
_PARAGRAPH_BREAK_RE = re.compile(r"\n[ \t]*\n")
_SENTENCE_END_RE = re.compile(r"[.;!?]\s+(?=[\"“(A-Z0-9])")
#: Unquoted words allowed inside a defining parenthetical, e.g.
#: ``(collectively, the "Lenders" and individually, a "Lender")``.
_MAX_PARENTHETICAL_FILLER_CHARS = 90
#: How far around a parenthetical definition its sentence is looked for.
_SENTENCE_LOOKBACK_CHARS = 600
_SENTENCE_LOOKAHEAD_CHARS = 400

KIND_MEANS = "means"
KIND_PARENTHETICAL = "parenthetical"


@dataclass(frozen=True)
class Definition:
    """A defined term and the text that gives its meaning."""

    term: str
    #: ``means`` (``"Term" means ...``) or ``parenthetical`` (``(the "Term")``).
    kind: str
    #: The defining text: ``text[start:end]``.
    start: int
    end: int
    #: Where the quoted term itself begins.
    term_start: int


def term_key(term: str) -> str:
    """Case- and spacing-insensitive form of a term, for lookups."""
    return " ".join(term.lower().split()).strip(" .,;:")


def _singular(key: str) -> str:
    if key.endswith("ies") and len(key) > 4:
        return key[:-3] + "y"
    if key.endswith("s") and not key.endswith("ss") and len(key) > 3:
        return key[:-1]
    return key


def _is_term(term: str) -> bool:
    """A quoted string that can be a defined term (not ``", "``)."""
    stripped = term.strip()
    return bool(stripped) and stripped[0].isalnum() and bool(term_key(stripped))


def _paragraph_end(text: str, start: int) -> int:
    match = _PARAGRAPH_BREAK_RE.search(text, start)
    return match.start() if match else len(text)


def _paragraph_start(text: str, position: int) -> int:
    start = 0
    for match in _PARAGRAPH_BREAK_RE.finditer(text, max(0, position - _SENTENCE_LOOKBACK_CHARS), position):
        start = match.end()
    if start == 0 and position > _SENTENCE_LOOKBACK_CHARS:
        start = position - _SENTENCE_LOOKBACK_CHARS
    return start


def _sentence_around(text: str, start: int, end: int) -> tuple[int, int]:
    """The sentence holding ``text[start:end]``, within its paragraph."""
    low = _paragraph_start(text, start)
    for match in _SENTENCE_END_RE.finditer(text, low, start):
        low = match.end()
    high_limit = min(_paragraph_end(text, end), end + _SENTENCE_LOOKAHEAD_CHARS)
    following = _SENTENCE_END_RE.search(text, end, high_limit)
    high = following.start() + 1 if following else high_limit
    return low, high


def find_definitions(text: str) -> list[Definition]:
    """Every place ``text`` defines a quoted term, in document order.

    A ``means`` definition runs from the term to the end of its paragraph
    (or to the next such definition, in a text without paragraph breaks),
    capped at ``MAX_DEFINITION_CHARS``. A ``parenthetical`` definition is
    the sentence the parenthesis sits in.
    """
    means = [match for match in _MEANS_RE.finditer(text) if _is_term(match.group(1))]
    definitions: list[Definition] = []
    means_spans: list[tuple[int, int]] = []
    for position, match in enumerate(means):
        start = match.start()
        end = _paragraph_end(text, match.end())
        if position + 1 < len(means):
            end = min(end, means[position + 1].start())
        end = min(end, start + MAX_DEFINITION_CHARS)
        while end > start and text[end - 1].isspace():
            end -= 1
        means_spans.append((start, match.end()))
        definitions.append(Definition(match.group(1).strip(), KIND_MEANS, start, end, start))

    for parenthesis in _PARENTHESIS_RE.finditer(text):
        inner = parenthesis.group(1)
        terms = [term for term in _TERM_RE.finditer(inner) if _is_term(term.group(1))]
        if not terms:
            continue
        filler = len(inner) - sum(len(term.group(0)) for term in terms)
        if filler > _MAX_PARENTHETICAL_FILLER_CHARS:
            continue
        offset = parenthesis.start(1)
        start, end = _sentence_around(text, parenthesis.start(), parenthesis.end())
        for term in terms:
            term_start = offset + term.start()
            if any(low <= term_start < high for low, high in means_spans):
                continue
            definitions.append(
                Definition(term.group(1).strip(), KIND_PARENTHETICAL, start, end, term_start)
            )
    definitions.sort(key=lambda definition: (definition.term_start, definition.kind))
    return definitions


def match_definitions(definitions: list[Definition], term: str) -> list[Definition]:
    """Definitions of ``term``: exact (singular/plural-insensitive), else near.

    ``means`` definitions come before parenthetical ones. With no exact
    match, definitions whose term contains ``term`` (or the reverse) are
    returned, closest in length first.
    """
    wanted = term_key(term.strip(_OPEN_QUOTES + _CLOSE_QUOTES + "'‘’ "))
    if not wanted:
        return []
    wanted_singular = _singular(wanted)

    def order(definition: Definition) -> tuple[int, int]:
        return (0 if definition.kind == KIND_MEANS else 1, definition.term_start)

    exact = [d for d in definitions if _singular(term_key(d.term)) == wanted_singular]
    if exact:
        return sorted(exact, key=order)
    near = [
        d
        for d in definitions
        if len(wanted) >= 4
        and (wanted_singular in term_key(d.term) or _singular(term_key(d.term)) in wanted)
    ]
    return sorted(near, key=lambda d: (abs(len(term_key(d.term)) - len(wanted)), *order(d)))


# ----------------------------------------------------------------------
# Cross-references
# ----------------------------------------------------------------------

#: Words that introduce a numbered provision; the word may be missing in
#: the heading itself ("2.05 Prepayments").
_CLAUSE_WORDS = ("section", "sections", "clause", "clauses", "paragraph", "paragraphs", "§")
#: Words that name an attachment or division; its heading always carries
#: the word ("SCHEDULE 1.01", "Exhibit A", "ARTICLE VII").
_NAMED_WORDS = (
    "article",
    "schedule",
    "exhibit",
    "annex",
    "annexure",
    "appendix",
    "attachment",
    "part",
)
_REFERENCE_RE = re.compile(
    r"^\s*(?:the\s+)?(?P<kind>" + "|".join(_CLAUSE_WORDS + _NAMED_WORDS) + r")?\.?\s*"
    r"(?P<number>[A-Za-z0-9]+(?:[.\-][A-Za-z0-9]+)*)"
    r"(?P<parts>(?:\s*\([A-Za-z0-9]+\))*)\s*$",
    re.IGNORECASE,
)
_PART_RE = re.compile(r"\(([A-Za-z0-9]+)\)")
_DIVISION_LINE_RE = re.compile(
    r"^[ \t]*(?:" + "|".join(_NAMED_WORDS) + r")\s+[A-Za-z0-9]", re.IGNORECASE
)
_NUMBERED_LINE_RE = re.compile(r"^[ \t]*(?:(?:section|clause|§)\s*)?(\d+(?:\.\d+)*)\.?(?=\s|$)", re.IGNORECASE)
_TOC_LINE_RE = re.compile(r"(?:\.{3,}|\s{2,}|\t)\s*\d+\s*$")
_LINE_RE = re.compile(r"[^\n]+")


@dataclass(frozen=True)
class Reference:
    """A parsed cross-reference such as ``Section 2.05(b)``."""

    #: Lowercase kind word (``section``, ``schedule``, ...) or ``None``.
    kind: str | None
    number: str
    #: Sub-parts in order, without parentheses: ``("b", "ii")``.
    parts: tuple[str, ...] = ()

    @property
    def is_named(self) -> bool:
        """Whether the target's heading must carry the kind word."""
        return self.kind in _NAMED_WORDS


@dataclass(frozen=True)
class ReferenceTarget:
    """A place in the text a reference may point at."""

    #: The heading line: ``text[start:line_end]``.
    start: int
    line_end: int
    #: Higher is likelier to be the provision itself.
    score: int


def parse_reference(reference: str) -> Reference | None:
    """Parse ``reference``; ``None`` when it is not a provision reference."""
    match = _REFERENCE_RE.match(reference.strip().rstrip(".,;:"))
    if not match:
        return None
    kind = match.group("kind")
    kind = kind.lower() if kind else None
    if kind == "§" or (kind and kind.endswith("s") and kind[:-1] in _CLAUSE_WORDS):
        kind = "section" if kind == "§" else kind[:-1]
    number = match.group("number")
    if kind is None and not any(char.isdigit() for char in number):
        # A bare word is not a reference ("Agreement"); a bare number is.
        return None
    return Reference(kind, number, tuple(_PART_RE.findall(match.group("parts") or "")))


def heading_pattern(reference: Reference) -> re.Pattern[str]:
    """Matches the start of a line (or annotation) that heads the target."""
    number = re.escape(reference.number)
    if reference.is_named:
        assert reference.kind is not None
        words = [reference.kind]
        if reference.kind == "annex":
            words.append("annexure")
        prefix = r"(?:" + "|".join(words) + r")\s+"
    else:
        prefix = r"(?:(?:section|clause|paragraph|§)\s*)?"
    # The number must end there: "2.05" is neither "2.050" nor "2.05.1",
    # and "Schedule B" is not "Schedule B-1".
    return re.compile(
        r"[ \t]*" + prefix + number + r"(?![A-Za-z0-9])(?![-.][A-Za-z0-9])", re.IGNORECASE
    )


def find_reference_targets(text: str, reference: Reference) -> list[ReferenceTarget]:
    """Lines of ``text`` that head ``reference``'s target, best first.

    A short line (a heading) outranks a line that carries the provision's
    own text; a table-of-contents entry ranks last. Ties keep document
    order.
    """
    pattern = heading_pattern(reference)
    targets: list[ReferenceTarget] = []
    for line in _LINE_RE.finditer(text):
        if not pattern.match(line.group()):
            continue
        content = line.group().strip()
        score = 2 if len(content) <= MAX_HEADING_LINE_CHARS else 1
        if _TOC_LINE_RE.search(content):
            score = 0
        start = line.start() + (len(line.group()) - len(line.group().lstrip()))
        targets.append(ReferenceTarget(start, line.end(), score))
    targets.sort(key=lambda target: (-target.score, target.start))
    return targets


def _depth(number: str) -> int:
    return number.count(".") + 1


def target_end(text: str, reference: Reference, target: ReferenceTarget) -> int:
    """Where the provision that starts at ``target`` ends.

    A named division (Article, Schedule, Exhibit...) runs to the next
    division heading. A numbered provision runs to the next provision
    numbered at the same depth or shallower, or the next division heading.
    """
    depth = None if reference.is_named else _depth(reference.number)
    for line in _LINE_RE.finditer(text, target.line_end):
        content = line.group()
        if len(content.strip()) <= MAX_HEADING_LINE_CHARS and _DIVISION_LINE_RE.match(content):
            return line.start()
        if depth is not None:
            numbered = _NUMBERED_LINE_RE.match(content)
            if numbered and _depth(numbered.group(1)) <= depth:
                return line.start()
    return len(text)


def find_subpart(text: str, start: int, end: int, parts: tuple[str, ...]) -> tuple[int, int] | None:
    """Narrow ``text[start:end]`` to the sub-part ``(a)(ii)...``, if marked.

    Each part is looked up in turn as ``(x)`` at the start of a line or
    after whitespace; the part ends at the next marker of the same style
    that starts a line, or at ``end``.
    """
    low, high = start, end
    for part in parts:
        marker = re.compile(r"(?:^|(?<=\s))\(" + re.escape(part) + r"\)", re.IGNORECASE | re.MULTILINE)
        match = marker.search(text, low, high)
        if not match:
            return None
        low = match.start()
        sibling = re.compile(
            r"^[ \t]*\((?:[a-z]{1,4}|[A-Z]{1,4}|\d{1,3})\)", re.MULTILINE
        )
        following = sibling.search(text, match.end(), high)
        if following:
            high = following.start()
    while high > low and text[high - 1].isspace():
        high -= 1
    return low, high


# ----------------------------------------------------------------------
# Paragraph chunks
# ----------------------------------------------------------------------

_NAMED_HEADING_RE = re.compile(
    r"^(?:" + "|".join(_NAMED_WORDS) + r")\s+[A-Za-z0-9][\w.\-]*", re.IGNORECASE
)
_SECTION_HEADING_RE = re.compile(r"^(?:section|clause)\s+(\d+(?:\.\d+)*)", re.IGNORECASE)
_NUMBERED_HEADING_RE = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+\S")
_CHUNK_SENTENCE_RE = re.compile(r"(?<=[.;:!?])\s+")
_WHITESPACE_RE = re.compile(r"\s+")
_MAX_HEADING_WORDS = 14


@dataclass(frozen=True)
class Chunk:
    """A paragraph-sized piece of text: ``text[start:end]``."""

    start: int
    end: int
    #: Heading depth (1 = top), or ``None`` for body text.
    heading_level: int | None = None


def heading_level(line: str) -> int | None:
    """Depth of a heading line, or ``None`` when the line is body text."""
    content = line.strip()
    if not content or "\n" in content or len(content) > MAX_HEADING_LINE_CHARS:
        return None
    words = content.split()
    if len(words) > _MAX_HEADING_WORDS:
        return None
    if _NAMED_HEADING_RE.match(content):
        return 1
    section = _SECTION_HEADING_RE.match(content)
    if section:
        return max(2, _depth(section.group(1)))
    ends_like_sentence = content[-1] in ".;,:" and len(words) > 4
    numbered = _NUMBERED_HEADING_RE.match(content)
    if numbered and not ends_like_sentence:
        return _depth(numbered.group(1))
    letters = [char for char in content if char.isalpha()]
    if len(letters) >= 4 and all(char.isupper() for char in letters) and not ends_like_sentence:
        return 1
    return None


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _split_long(text: str, start: int, end: int, limit: int) -> list[tuple[int, int]]:
    """Cut ``text[start:end]`` into pieces of at most ``limit`` characters.

    Cuts fall after a line, else after a sentence, else at whitespace, and
    only as a last resort mid-word.
    """
    if end - start <= limit:
        return [(start, end)]
    pieces: list[tuple[int, int]] = []
    cursor = start
    while end - cursor > limit:
        window_end = cursor + limit
        cut = text.rfind("\n", cursor + limit // 2, window_end)
        if cut == -1:
            cut = max(
                (match.start() for match in _CHUNK_SENTENCE_RE.finditer(text, cursor + limit // 2, window_end)),
                default=-1,
            )
        if cut == -1:
            cut = max(
                (match.start() for match in _WHITESPACE_RE.finditer(text, cursor + limit // 2, window_end)),
                default=-1,
            )
        if cut == -1:
            cut = window_end
        pieces.append((cursor, cut))
        cursor = cut
    pieces.append((cursor, end))
    return pieces


def chunk_paragraphs(
    text: str, *, max_chars: int = MAX_CHUNK_CHARS, min_chars: int = MIN_CHUNK_CHARS
) -> list[Chunk]:
    """Split ``text`` into heading and paragraph chunks, in order.

    Paragraphs are separated by blank lines. A heading line is its own
    chunk; a paragraph longer than ``max_chars`` is cut at line or sentence
    ends; a paragraph shorter than ``min_chars`` joins the one after it
    unless either is a heading. No chunk starts or ends with whitespace and
    none overlap, so every chunk is an exact slice of the text.
    """
    blocks: list[tuple[int, int]] = []
    cursor = 0
    for match in _PARAGRAPH_BREAK_RE.finditer(text):
        blocks.append((cursor, match.start()))
        cursor = match.end()
    blocks.append((cursor, len(text)))

    pieces: list[Chunk] = []
    for raw_start, raw_end in blocks:
        start, end = _trim(text, raw_start, raw_end)
        if start >= end:
            continue
        # A heading directly above its text, with no blank line between.
        first_line_end = text.find("\n", start, end)
        if first_line_end != -1:
            level = heading_level(text[start:first_line_end])
            if level is not None:
                pieces.append(Chunk(*_trim(text, start, first_line_end), level))
                start, end = _trim(text, first_line_end, end)
                if start >= end:
                    continue
        level = heading_level(text[start:end])
        if level is not None:
            pieces.append(Chunk(start, end, level))
            continue
        for piece_start, piece_end in _split_long(text, start, end, max_chars):
            piece_start, piece_end = _trim(text, piece_start, piece_end)
            if piece_start < piece_end:
                pieces.append(Chunk(piece_start, piece_end))

    merged: list[Chunk] = []
    for piece in pieces:
        previous = merged[-1] if merged else None
        if (
            previous is not None
            and previous.heading_level is None
            and piece.heading_level is None
            and previous.end - previous.start < min_chars
            and piece.end - previous.start <= max_chars
        ):
            merged[-1] = Chunk(previous.start, piece.end)
        else:
            merged.append(piece)
    return merged


# ----------------------------------------------------------------------
# Text tables
# ----------------------------------------------------------------------

_MARKDOWN_RULE_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_WIDE_GAP_RE = re.compile(r"\s{2,}|\t")


def parse_text_table(text: str) -> list[list[str]]:
    """Rows of cells from a table written as text.

    Cells are split on ``|`` when most lines have one, else on tabs, else
    on runs of two or more spaces. Markdown rule lines (``|---|---|``) are
    dropped, as are the empty cells a leading or trailing ``|`` produces.
    """
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return []
    piped = sum("|" in line for line in lines)
    tabbed = sum("\t" in line for line in lines)
    rows: list[list[str]] = []
    for line in lines:
        if _MARKDOWN_RULE_RE.match(line):
            continue
        if piped * 2 >= len(lines):
            cells = [cell.strip() for cell in line.split("|")]
            if cells and not cells[0]:
                cells = cells[1:]
            if cells and not cells[-1]:
                cells = cells[:-1]
        elif tabbed * 2 >= len(lines):
            cells = [cell.strip() for cell in line.split("\t")]
        else:
            cells = [cell.strip() for cell in _WIDE_GAP_RE.split(line.strip())]
        if any(cells):
            rows.append(cells)
    return rows
