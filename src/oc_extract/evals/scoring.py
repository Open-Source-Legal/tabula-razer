"""Compare a run's JSONL records with a gold file.

Reported for the gold items:

* **answer accuracy**, overall and per gold ``answer_type``;
* **evidence character precision and recall**: how much of the text a record
  points at is gold evidence, and how much of the gold evidence it points
  at. A record's evidence is its verified ``evidence`` spans; a record
  without any (one written by an earlier version, or under the legacy
  protocol) is scored on its ``grounding`` spans instead. Both the mean
  over questions ("macro", the LegalBench-RAG convention) and the pooled
  character totals ("micro") are given;
* **abstention accuracy**: whether the record answered exactly when the
  document holds an answer;
* **declared-hop accuracy**, where the gold lists step answers;
* **requests and tokens**, summed and per question.

A cell with no record, or a failed one, counts as a wrong answer with no
evidence.
"""

from __future__ import annotations

import json
import re
import string
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from oc_extract.constants import JSONL_SUFFIX
from oc_extract.evals.gold import GoldFile, GoldItem

EvidenceSource = Literal["auto", "evidence", "grounding", "union"]

#: Relative tolerance for numeric answers when the gold item sets none.
DEFAULT_NUMBER_TOLERANCE = 0.001
#: Token F1 at or above which a ``span`` answer counts as correct.
SPAN_F1_THRESHOLD = 0.5
#: Fewest words of a gold passage an answer must quote to match it by
#: lying inside it.
SPAN_MIN_CONTAINED_WORDS = 3
#: An answer that contains a gold passage matches only if it is at most this
#: many times as long as the gold passages together: a section that holds
#: the clause counts, the whole document does not.
SPAN_MAX_CONTAINING_RATIO = 10

_NUMBER_RE = re.compile(r"-?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?")
_ACCOUNTING_NEGATIVE_RE = re.compile(r"^\s*\(\s*[^()]*\d[^()]*\)\s*$")
_WORD_RE = re.compile(r"\w+")
_STRIP_CHARS = string.punctuation + string.whitespace
_TRUE_WORDS = frozenset({"true", "yes", "y"})
_FALSE_WORDS = frozenset({"false", "no", "n"})

Span = tuple[int, int]
RecordKey = tuple[str, str]


class Tally(BaseModel):
    correct: int = 0
    total: int = 0

    @property
    def accuracy(self) -> float | None:
        return self.correct / self.total if self.total else None

    def add(self, correct: bool) -> None:
        self.total += 1
        self.correct += int(correct)


class EvidenceScore(BaseModel):
    """Character precision and recall of predicted evidence."""

    #: Questions with gold evidence, which is where evidence is scored.
    scored_items: int = 0
    precision_macro: float | None = None
    recall_macro: float | None = None
    precision_micro: float | None = None
    recall_micro: float | None = None
    predicted_chars: int = 0
    gold_chars: int = 0
    overlap_chars: int = 0
    #: How many scored records took their evidence from each record field.
    sources: dict[str, int] = Field(default_factory=dict)


class AbstentionScore(BaseModel):
    """Whether cells answered exactly when the document holds an answer."""

    accuracy: float | None = None
    total: int = 0
    correct: int = 0
    #: Gold says "not in the document".
    gold_absent: int = 0
    #: Records that committed to "not in the document".
    predicted_absent: int = 0
    correct_abstentions: int = 0
    #: Abstained although the document holds the answer.
    wrong_abstentions: int = 0
    #: Answered although the document holds no answer.
    missed_abstentions: int = 0


class UsageSummary(BaseModel):
    cells: int = 0
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    mean_requests: float | None = None
    mean_input_tokens: float | None = None
    mean_output_tokens: float | None = None
    #: Present when prices were supplied.
    estimated_cost: float | None = None


class Prices(BaseModel):
    """Prices per million tokens, for a cost estimate.

    ``input_tokens`` in a record counts every prompt token, cached or not,
    so cached tokens are re-priced rather than added.
    """

    input: float
    output: float
    cache_read: float | None = None
    cache_write: float | None = None

    def cost(self, usage: dict[str, Any]) -> float:
        cache_read = int(usage.get("cache_read_tokens") or 0)
        cache_write = int(usage.get("cache_write_tokens") or 0)
        plain_input = max(int(usage.get("input_tokens") or 0) - cache_read - cache_write, 0)
        read_price = self.input if self.cache_read is None else self.cache_read
        write_price = self.input if self.cache_write is None else self.cache_write
        return (
            plain_input * self.input
            + cache_read * read_price
            + cache_write * write_price
            + int(usage.get("output_tokens") or 0) * self.output
        ) / 1_000_000


class ItemResult(BaseModel):
    id: str
    document_id: str
    column_id: str
    answer_type: str
    status: str
    failure_mode: str | None = None
    correct: bool = False
    expected: Any = None
    predicted: Any = None
    evidence_source: str | None = None
    evidence_precision: float | None = None
    evidence_recall: float | None = None
    steps_correct: int | None = None
    steps_total: int | None = None
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class EvalReport(BaseModel):
    gold_name: str = ""
    items: int = 0
    statuses: dict[str, int] = Field(default_factory=dict)
    failure_modes: dict[str, int] = Field(default_factory=dict)
    answer_accuracy: Tally = Field(default_factory=Tally)
    answer_accuracy_by_type: dict[str, Tally] = Field(default_factory=dict)
    evidence: EvidenceScore = Field(default_factory=EvidenceScore)
    abstention: AbstentionScore = Field(default_factory=AbstentionScore)
    steps: Tally = Field(default_factory=Tally)
    usage: UsageSummary = Field(default_factory=UsageSummary)
    per_item: list[ItemResult] = Field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        """The report as JSON data, with each tally's accuracy spelled out."""
        data: dict[str, Any] = self.model_dump(mode="json")

        def with_accuracy(tally: Tally) -> dict[str, Any]:
            return {**tally.model_dump(), "accuracy": tally.accuracy}

        data["answer_accuracy"] = with_accuracy(self.answer_accuracy)
        data["answer_accuracy_by_type"] = {
            name: with_accuracy(tally)
            for name, tally in self.answer_accuracy_by_type.items()
        }
        data["steps"] = with_accuracy(self.steps)
        return data


# ----------------------------------------------------------------------
# Reading a run
# ----------------------------------------------------------------------


def load_records(run_dir: str | Path) -> dict[RecordKey, dict[str, Any]]:
    """Every record under ``run_dir``, keyed by ``(document_id, column_id)``.

    JSONL files are read recursively, so a directory holding one run per
    extract works too. A later line for the same cell replaces an earlier
    one, as a resumed run appends its retries.

    Raises:
        ValueError: ``run_dir`` is not a directory or holds no JSONL file.
    """
    root = Path(run_dir)
    if not root.is_dir():
        raise ValueError(f"{root} is not a directory")
    paths = sorted(root.rglob(f"*{JSONL_SUFFIX}"))
    if not paths:
        raise ValueError(f"No {JSONL_SUFFIX} files under {root}")
    records: dict[RecordKey, dict[str, Any]] = {}
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                key = (str(record["document_id"]), str(record["column_id"]))
            except (ValueError, KeyError, TypeError):
                continue
            records[key] = record
    return records


# ----------------------------------------------------------------------
# Answers
# ----------------------------------------------------------------------


def to_number(value: Any) -> float | None:
    """A number from a numeric value or a string such as ``"$1,250.50"``."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        match = _NUMBER_RE.search(value.replace(",", ""))
        if match:
            number = float(match.group())
            # Accounting notation: (1,250) is minus 1,250.
            return -number if _ACCOUNTING_NEGATIVE_RE.match(value) and number > 0 else number
    return None


def to_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        word = value.strip(_STRIP_CHARS).lower()
        if word in _TRUE_WORDS:
            return True
        if word in _FALSE_WORDS:
            return False
    return None


def normalize_answer(value: Any) -> str:
    """Lowercase, single-spaced, without surrounding punctuation."""
    return " ".join(str(value).lower().split()).strip(_STRIP_CHARS)


def _token_f1(predicted: str, expected: str) -> float:
    predicted_tokens = Counter(_WORD_RE.findall(predicted.lower()))
    expected_tokens = Counter(_WORD_RE.findall(expected.lower()))
    overlap = sum((predicted_tokens & expected_tokens).values())
    if not overlap:
        return 0.0
    precision = overlap / sum(predicted_tokens.values())
    recall = overlap / sum(expected_tokens.values())
    return 2 * precision * recall / (precision + recall)


def _strings(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value if item is not None]
    if isinstance(value, dict):
        return [str(item) for item in value.values() if item is not None]
    return [str(value)]


def _contains_words(haystack: Sequence[str], needle: Sequence[str]) -> bool:
    """Whether the words ``needle`` occur in ``haystack`` as one run."""
    size = len(needle)
    first = needle[0]
    return any(
        haystack[i] == first and haystack[i : i + size] == needle
        for i in range(len(haystack) - size + 1)
    )


def _span_matches(predicted: Any, expected: Any) -> bool:
    """A predicted passage is right when it is drawn from the gold passages.

    That is, against one gold passage or all of them together: its token F1
    reaches the threshold; or it is a run of at least
    ``SPAN_MIN_CONTAINED_WORDS`` words of the gold passage; or it contains
    the gold passage and is at most ``SPAN_MAX_CONTAINING_RATIO`` times as
    long as the gold passages together. Whole words are compared, so a
    fragment of a word matches nothing.
    """
    predicted_text = normalize_answer(" ".join(_strings(predicted)))
    predicted_words = _WORD_RE.findall(predicted_text)
    gold_texts = [normalize_answer(text) for text in _strings(expected)]
    gold_texts = [text for text in gold_texts if _WORD_RE.search(text)]
    if not predicted_words or not gold_texts:
        return False
    longest = SPAN_MAX_CONTAINING_RATIO * sum(
        len(_WORD_RE.findall(text)) for text in gold_texts
    )
    for gold_text in [*gold_texts, " ".join(gold_texts)]:
        gold_words = _WORD_RE.findall(gold_text)
        if _token_f1(predicted_text, gold_text) >= SPAN_F1_THRESHOLD:
            return True
        if len(predicted_words) >= len(gold_words):
            if len(predicted_words) <= longest and _contains_words(predicted_words, gold_words):
                return True
        elif len(predicted_words) >= SPAN_MIN_CONTAINED_WORDS and _contains_words(
            gold_words, predicted_words
        ):
            return True
    return False


def answers_match(
    predicted: Any,
    expected: Any,
    answer_type: str,
    *,
    tolerance: float | None = None,
    aliases: Sequence[str] = (),
) -> bool:
    """Whether ``predicted`` is the gold answer under ``answer_type``."""
    if predicted is None or expected is None:
        return False
    if answer_type == "number":
        got, want = to_number(predicted), to_number(expected)
        if got is None or want is None:
            return False
        allowed = DEFAULT_NUMBER_TOLERANCE if tolerance is None else tolerance
        return abs(got - want) <= max(allowed * abs(want), 1e-9)
    if answer_type == "bool":
        got_bool, want_bool = to_bool(predicted), to_bool(expected)
        return got_bool is not None and got_bool == want_bool
    if answer_type == "span":
        return _span_matches(predicted, expected)
    if answer_type == "list":
        return sorted(normalize_answer(v) for v in _strings(predicted)) == sorted(
            normalize_answer(v) for v in _strings(expected)
        )
    accepted = {normalize_answer(expected), *(normalize_answer(a) for a in aliases)}
    return normalize_answer(predicted) in accepted


def _step_type(output_type: str) -> str:
    spec = output_type.strip().lower()
    if spec in {"int", "float"}:
        return "number"
    if spec == "bool":
        return "bool"
    if spec.startswith("list"):
        return "list"
    return "string"


# ----------------------------------------------------------------------
# Evidence
# ----------------------------------------------------------------------


def merge_spans(spans: Iterable[Span]) -> list[Span]:
    """Sorted, non-overlapping union of ``spans``; empty spans are dropped."""
    merged: list[Span] = []
    for start, end in sorted(span for span in spans if span[0] < span[1]):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def span_length(spans: Iterable[Span]) -> int:
    return sum(end - start for start, end in spans)


def overlap_length(left: Sequence[Span], right: Sequence[Span]) -> int:
    """Characters covered by both of two merged span lists."""
    total = 0
    i = j = 0
    while i < len(left) and j < len(right):
        start = max(left[i][0], right[j][0])
        end = min(left[i][1], right[j][1])
        if start < end:
            total += end - start
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    return total


def _char_spans(entries: Any, *, verified_only: bool) -> list[Span]:
    spans: list[Span] = []
    for entry in entries if isinstance(entries, list) else ():
        if not isinstance(entry, dict):
            continue
        if verified_only and not entry.get("verified"):
            continue
        start, end = entry.get("char_start"), entry.get("char_end")
        if isinstance(start, int) and isinstance(end, int):
            spans.append((start, end))
    return spans


def predicted_evidence(
    record: dict[str, Any] | None, source: EvidenceSource = "auto"
) -> tuple[list[Span], str]:
    """The character spans a record offers as evidence, and where from.

    A failed cell offers none, whatever it gathered before it failed.
    """
    if record is None or record.get("status") == "failed":
        return [], "none"
    evidence = _char_spans(record.get("evidence"), verified_only=True)
    grounding = _char_spans(record.get("grounding"), verified_only=False)
    if source == "evidence":
        return merge_spans(evidence), "evidence"
    if source == "grounding":
        return merge_spans(grounding), "grounding"
    if source == "union":
        return merge_spans([*evidence, *grounding]), "union"
    if evidence:
        return merge_spans(evidence), "evidence"
    return merge_spans(grounding), "grounding" if grounding else "none"


# ----------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------


def _is_absent(record: dict[str, Any] | None) -> bool:
    """Whether a record committed to "not in this document"."""
    if record is None:
        return False
    status = record.get("status")
    return status == "not_found" or (status == "completed" and record.get("data") is None)


def _score_steps(item: GoldItem, record: dict[str, Any] | None) -> tuple[int, int] | None:
    if not item.steps:
        return None
    raw = record.get("steps") if record and record.get("status") != "failed" else None
    recorded = raw if isinstance(raw, list) else []
    correct = 0
    for position, step in enumerate(item.steps):
        entry = recorded[position] if position < len(recorded) else None
        if not isinstance(entry, dict):
            continue
        value = entry.get("value")
        if step.answer is None:
            # The gold says this hop has no answer in the document.
            correct += int(value is None)
            continue
        correct += int(
            answers_match(
                value,
                step.answer,
                _step_type(step.output_type),
                tolerance=item.tolerance,
            )
        )
    return correct, len(item.steps)


def score_run(
    gold: GoldFile,
    records: dict[RecordKey, dict[str, Any]],
    *,
    evidence_source: EvidenceSource = "auto",
    prices: Prices | None = None,
) -> EvalReport:
    """Score ``records`` against ``gold``; records outside the gold are ignored."""
    report = EvalReport(gold_name=gold.name, items=len(gold.items))
    statuses: Counter[str] = Counter()
    failure_modes: Counter[str] = Counter()
    evidence_sources: Counter[str] = Counter()
    precisions: list[float] = []
    recalls: list[float] = []
    cost = 0.0

    for item in gold.items:
        record = records.get((item.document_id, item.column_id))
        status = str(record.get("status")) if record else "missing"
        statuses[status] += 1
        failure_mode = record.get("failure_mode") if record else None
        if status == "failed" and failure_mode:
            failure_modes[str(failure_mode)] += 1
        absent = _is_absent(record)
        predicted = record.get("data") if record and status == "completed" else None

        if item.expects_answer:
            correct = answers_match(
                predicted,
                item.answer,
                item.answer_type,
                tolerance=item.tolerance,
                aliases=item.aliases,
            )
        else:
            correct = absent
        report.answer_accuracy.add(correct)
        report.answer_accuracy_by_type.setdefault(item.answer_type, Tally()).add(correct)

        abstention = report.abstention
        abstention.total += 1
        abstention.gold_absent += int(not item.expects_answer)
        abstention.predicted_absent += int(absent)
        answered = status == "completed" and not absent
        if item.expects_answer:
            abstention.correct += int(answered)
            abstention.wrong_abstentions += int(absent)
        else:
            abstention.correct += int(absent)
            abstention.correct_abstentions += int(absent)
            abstention.missed_abstentions += int(answered)

        result = ItemResult(
            id=item.id,
            document_id=item.document_id,
            column_id=item.column_id,
            answer_type=item.answer_type,
            status=status,
            failure_mode=str(failure_mode) if failure_mode else None,
            correct=correct,
            expected=item.answer,
            predicted=predicted,
        )

        gold_spans = merge_spans((e.start, e.end) for e in item.evidence)
        if gold_spans:
            spans, source = predicted_evidence(record, evidence_source)
            overlap = overlap_length(spans, gold_spans)
            predicted_chars, gold_chars = span_length(spans), span_length(gold_spans)
            precision = overlap / predicted_chars if predicted_chars else 0.0
            recall = overlap / gold_chars
            precisions.append(precision)
            recalls.append(recall)
            evidence_sources[source] += 1
            report.evidence.predicted_chars += predicted_chars
            report.evidence.gold_chars += gold_chars
            report.evidence.overlap_chars += overlap
            result.evidence_source = source
            result.evidence_precision = round(precision, 4)
            result.evidence_recall = round(recall, 4)

        step_score = _score_steps(item, record)
        if step_score is not None:
            result.steps_correct, result.steps_total = step_score
            report.steps.correct += step_score[0]
            report.steps.total += step_score[1]

        usage = record.get("usage") if record else None
        if isinstance(usage, dict):
            summary = report.usage
            summary.cells += 1
            result.requests = int(usage.get("requests") or 0)
            result.input_tokens = int(usage.get("input_tokens") or 0)
            result.output_tokens = int(usage.get("output_tokens") or 0)
            summary.requests += result.requests
            summary.input_tokens += result.input_tokens
            summary.output_tokens += result.output_tokens
            summary.cache_read_tokens += int(usage.get("cache_read_tokens") or 0)
            summary.cache_write_tokens += int(usage.get("cache_write_tokens") or 0)
            if prices is not None:
                cost += prices.cost(usage)
        report.per_item.append(result)

    report.statuses = dict(statuses)
    report.failure_modes = dict(failure_modes)
    evidence = report.evidence
    evidence.scored_items = len(precisions)
    evidence.sources = dict(evidence_sources)
    if precisions:
        evidence.precision_macro = sum(precisions) / len(precisions)
        evidence.recall_macro = sum(recalls) / len(recalls)
        evidence.precision_micro = (
            evidence.overlap_chars / evidence.predicted_chars
            if evidence.predicted_chars
            else 0.0
        )
        evidence.recall_micro = evidence.overlap_chars / evidence.gold_chars
    if report.abstention.total:
        report.abstention.accuracy = report.abstention.correct / report.abstention.total
    usage_summary = report.usage
    if usage_summary.cells:
        usage_summary.mean_requests = usage_summary.requests / usage_summary.cells
        usage_summary.mean_input_tokens = usage_summary.input_tokens / usage_summary.cells
        usage_summary.mean_output_tokens = usage_summary.output_tokens / usage_summary.cells
    if prices is not None:
        usage_summary.estimated_cost = round(cost, 4)
    return report


# ----------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def format_report(report: EvalReport) -> str:
    """A plain-text summary of ``report``."""
    answers = report.answer_accuracy
    lines = [
        f"{report.gold_name or 'Evaluation'}: {report.items} question(s)",
        "statuses: "
        + (", ".join(f"{name}={count}" for name, count in sorted(report.statuses.items())) or "none"),
    ]
    if report.failure_modes:
        lines.append(
            "failure modes: "
            + ", ".join(f"{name}={count}" for name, count in sorted(report.failure_modes.items()))
        )
    lines.append(
        f"answer accuracy: {_percent(answers.accuracy)} ({answers.correct}/{answers.total})"
    )
    for name, tally in sorted(report.answer_accuracy_by_type.items()):
        lines.append(f"  {name}: {_percent(tally.accuracy)} ({tally.correct}/{tally.total})")
    evidence = report.evidence
    lines.append(
        f"evidence (characters, {evidence.scored_items} question(s) with gold evidence): "
        f"precision {_percent(evidence.precision_macro)} / recall {_percent(evidence.recall_macro)} per question; "
        f"precision {_percent(evidence.precision_micro)} / recall {_percent(evidence.recall_micro)} pooled"
    )
    if evidence.sources:
        lines.append(
            "  evidence taken from: "
            + ", ".join(f"{name}={count}" for name, count in sorted(evidence.sources.items()))
        )
    abstention = report.abstention
    lines.append(
        f"abstention accuracy: {_percent(abstention.accuracy)} ({abstention.correct}/{abstention.total}); "
        f"{abstention.correct_abstentions}/{abstention.gold_absent} unanswerable question(s) declined, "
        f"{abstention.wrong_abstentions} answerable question(s) declined"
    )
    if report.steps.total:
        lines.append(
            f"declared-hop accuracy: {_percent(report.steps.accuracy)} "
            f"({report.steps.correct}/{report.steps.total})"
        )
    usage = report.usage
    lines.append(
        f"usage over {usage.cells} cell(s): {usage.requests} request(s), "
        f"{usage.input_tokens} input token(s) "
        f"({usage.cache_read_tokens} read from cache, {usage.cache_write_tokens} written to cache), "
        f"{usage.output_tokens} output token(s)"
    )
    if usage.cells:
        lines.append(
            f"  per cell: {usage.mean_requests:.2f} request(s), "
            f"{usage.mean_input_tokens:.0f} input, {usage.mean_output_tokens:.0f} output token(s)"
        )
    if usage.estimated_cost is not None:
        lines.append(f"  estimated cost: ${usage.estimated_cost:.2f}")
    return "\n".join(lines)
