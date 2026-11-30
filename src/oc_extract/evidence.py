"""What the multi-hop agent commits, and how it is checked.

Under the multi-hop protocol the ``final_result`` tool takes more than the
value: the passages the answer rests on, the steps from those passages to
the answer and, for a column with declared hops, each hop's answer. This
module builds that tool's schema for a column (:func:`build_answer_model`)
and turns what the agent sent into the record's ``evidence``, ``reasoning``
and ``steps``:

* every quote is located in the document with the grounding aligner
  (exact, then whitespace/case-normalised, then fuzzy at a strict
  threshold), first inside the annotation the agent cited, then anywhere.
  A quote that is found is *verified* and carries its character span and
  OpenContracts-native location;
* a computation step is checked against the ``calculate`` calls of the run,
  or re-evaluated; calculations the agent ran but did not mention are
  appended, so they are always on record.

The evidence, reasoning and declared-step fields are read leniently:
anything malformed in them is dropped (a step's value becomes null) rather
than rejected, so only the value itself can fail validation. Checking is
bounded in time, since quotes and expressions are the model's and the model
reads untrusted text.
"""

from __future__ import annotations

import dataclasses
import difflib
import math
import time
from collections.abc import Callable, Sequence
from typing import Annotated, Any, Optional, cast

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    create_model,
)
from pydantic.json_schema import SkipJsonSchema

from oc_extract.calc import (
    CalculationError,
    Number,
    evaluate,
    normalize_expression,
    results_agree,
)
from oc_extract.constants import (
    DEFAULT_EVIDENCE_ROLE,
    DEFAULT_REASONING_KIND,
    EVIDENCE_FUZZY_THRESHOLD,
    EVIDENCE_RETRY_QUOTE_CHARS,
    EVIDENCE_ROLES,
    EVIDENCE_VERIFY_BUDGET_SECONDS,
    MAX_EVIDENCE_FUZZY_LOOKUPS,
    MAX_EVIDENCE_FUZZY_SEGMENTS,
    MAX_EVIDENCE_RETRY_QUOTES,
    MAX_GROUNDABLE_STRINGS,
    MIN_ALIGNMENT_QUERY_LENGTH,
    REASONING_KIND_COMPUTATION,
    REASONING_KINDS,
)
from oc_extract.grounding import AlignmentResult, MatchType, align_text_to_document
from oc_extract.index import DocumentIndex
from oc_extract.models import (
    Column,
    Computation,
    Evidence,
    ReasoningStep,
    StepResult,
)
from oc_extract.output_types import OutputTypeError, parse_output_type

#: Field of the answer that holds the column's value. pydantic-ai gives a
#: bare value the same name, so both protocols read ``{"response": ...}``.
RESPONSE_FIELD = "response"
_STEP_FIELD_PREFIX = "step_"


class EvidenceClaim(BaseModel):
    """A passage the agent says its answer rests on."""

    model_config = ConfigDict(extra="ignore")

    id: str = Field(default="", description='A short id for this passage, e.g. "e1".')
    quote: str = Field(
        description="The passage, copied character for character from the "
        "document or a tool result. One sentence, clause or table row."
    )
    annotation_id: Optional[str] = Field(
        default=None, description="The annotation the quote came from, if known."
    )
    role: str = Field(
        default=DEFAULT_EVIDENCE_ROLE,
        description="What the passage does for the answer: " + ", ".join(EVIDENCE_ROLES) + ".",
    )


class ReasoningClaim(BaseModel):
    """One step from the evidence to the answer."""

    model_config = ConfigDict(extra="ignore")

    statement: str = Field(description="What this step establishes, in a sentence.")
    kind: str = Field(
        default=DEFAULT_REASONING_KIND,
        description="The kind of step: " + ", ".join(REASONING_KINDS) + ".",
    )
    evidence: list[str] = Field(
        default_factory=list, description="Ids of the evidence this step uses."
    )
    expression: Optional[str] = Field(
        default=None,
        description="For a computation step: the arithmetic, as given to `calculate`.",
    )
    result: Optional[float] = Field(
        default=None, description="For a computation step: the number it produced."
    )


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _id_list(value: Any) -> list[str]:
    if isinstance(value, (str, int)) and not isinstance(value, bool):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return []
    return [str(item) for item in value if isinstance(item, (str, int)) and not isinstance(item, bool)]


def _coerce_evidence(value: Any) -> list[dict[str, Any]]:
    """Keep what can be read as evidence; drop the rest."""
    if isinstance(value, (str, dict)):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return []
    claims: list[dict[str, Any]] = []
    for item in value:
        if isinstance(item, str):
            item = {"quote": item}
        if not isinstance(item, dict):
            continue
        quote = _text(item.get("quote") or item.get("text"))
        if not quote.strip():
            continue
        annotation_id = item.get("annotation_id")
        claims.append(
            {
                "id": str(item["id"]) if isinstance(item.get("id"), (str, int)) else "",
                "quote": quote,
                "annotation_id": annotation_id if isinstance(annotation_id, str) else None,
                "role": _text(item.get("role")).strip().lower() or DEFAULT_EVIDENCE_ROLE,
            }
        )
    return claims


def _coerce_reasoning(value: Any) -> list[dict[str, Any]]:
    """Keep what can be read as reasoning steps; drop the rest."""
    if isinstance(value, (str, dict)):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return []
    claims: list[dict[str, Any]] = []
    for item in value:
        if isinstance(item, str):
            item = {"statement": item}
        if not isinstance(item, dict):
            continue
        statement = _text(item.get("statement") or item.get("step") or item.get("text"))
        expression = _text(item.get("expression")).strip() or None
        if not statement.strip() and expression is None:
            continue
        result = item.get("result")
        if isinstance(result, str):
            try:
                result = float(result.replace(",", "").strip().rstrip("%").lstrip("$"))
            except ValueError:
                result = None
        if isinstance(result, bool) or not isinstance(result, (int, float)):
            result = None
        else:
            try:
                result = float(result)
            except OverflowError:
                result = None
            if result is not None and not math.isfinite(result):
                result = None
        claims.append(
            {
                "statement": statement.strip() or f"Computed {expression}.",
                "kind": _text(item.get("kind")).strip().lower()
                or (REASONING_KIND_COMPUTATION if expression else DEFAULT_REASONING_KIND),
                "evidence": _id_list(item.get("evidence") or item.get("evidence_ids")),
                "expression": expression,
                "result": result,
            }
        )
    return claims


#: An optional note kept on a parsed step and left out of the tool's schema.
_HIDDEN_NOTE: Any = Annotated[Optional[str], cast(Any, SkipJsonSchema)()]

EvidenceField = Annotated[list[EvidenceClaim], BeforeValidator(_coerce_evidence)]
ReasoningField = Annotated[list[ReasoningClaim], BeforeValidator(_coerce_reasoning)]
StepEvidenceField = Annotated[list[str], BeforeValidator(_id_list)]


def step_type(output_type: str) -> Any:
    """The Python type of a declared hop's answer.

    Raises:
        ValueError: the hop's type is not a primitive or a list of one.
    """
    try:
        parsed = parse_output_type(output_type)
    except OutputTypeError as exc:
        raise ValueError(f"Unsupported step type {output_type!r}: {exc}") from exc
    if isinstance(parsed, type) and issubclass(parsed, BaseModel):
        raise ValueError(
            f"Unsupported step type {output_type!r}: a step is a primitive or a list"
        )
    return parsed


def build_answer_model(target: Any, column: Column) -> type[BaseModel]:
    """The ``final_result`` arguments for ``column`` under the multi-hop protocol.

    ``evidence`` and ``reasoning`` come before ``response`` so the agent
    lays out its support before it writes the value. ``response`` is the
    only required field of a column without declared steps, and has the
    column's own type, exactly as under the legacy protocol. With declared
    steps, ``steps`` holds one typed ``step_<n>`` per hop.

    Raises:
        ValueError: a declared step has an unusable type or no question.
    """
    fields: dict[str, Any] = {
        "evidence": (
            EvidenceField,
            Field(
                default_factory=list,
                description="The passages the answer rests on, quoted verbatim.",
            ),
        ),
        "reasoning": (
            ReasoningField,
            Field(
                default_factory=list,
                description="The steps from the evidence to the answer, in order.",
            ),
        ),
    }
    config: ConfigDict | None = None
    if column.steps:
        step_fields: dict[str, Any] = {}
        adapters: list[TypeAdapter[Any]] = []
        for number, step in enumerate(column.steps, start=1):
            if not step.question.strip():
                raise ValueError(f"Step {number} has no question")
            value_type: Any = Optional[step_type(step.output_type)]
            adapters.append(TypeAdapter(value_type))
            step_model = create_model(
                f"StepAnswer{number}",
                value=(
                    value_type,
                    Field(default=None, description=f"The answer to: {step.question}"),
                ),
                evidence=(
                    StepEvidenceField,
                    Field(
                        default_factory=list,
                        description="Ids of the evidence that support this answer.",
                    ),
                ),
                # Why the value is null although the agent gave something.
                problem=(_HIDDEN_NOTE, None),
            )
            step_fields[f"{_STEP_FIELD_PREFIX}{number}"] = (step_model, ...)
        steps_model: Any = Annotated[
            create_model("DeclaredSteps", **step_fields),
            BeforeValidator(_step_coercer(adapters)),
        ]
        fields["steps"] = (
            steps_model,
            Field(
                default_factory=dict,
                validate_default=True,
                description="The answer to each declared sub-question, in order.",
            ),
        )

        def require_steps(schema: dict[str, Any]) -> None:
            # Read leniently, but presented to the model as required.
            schema.setdefault("required", []).append("steps")

        config = ConfigDict(json_schema_extra=require_steps)
    fields[RESPONSE_FIELD] = (
        Optional[target],
        Field(
            description="The extracted value, matching the target type exactly; "
            "null if the document does not hold it."
        ),
    )
    return create_model("ExtractionAnswer", __config__=config, **fields)


def _step_coercer(adapters: Sequence[TypeAdapter[Any]]) -> Callable[[Any], dict[str, Any]]:
    """Read whatever the agent sent as ``steps`` into one entry per step.

    Accepts the ``step_<n>`` mapping, a list in step order, and bare values
    in place of ``{"value": ...}``. A step that is missing, or whose value
    does not fit its type, gets a null value and a ``problem`` saying why,
    so the agent can be asked once to correct it and the cell completes
    either way.
    """

    def coerce(raw: Any) -> dict[str, Any]:
        if isinstance(raw, (list, tuple)):
            raw = {f"{_STEP_FIELD_PREFIX}{n}": item for n, item in enumerate(raw, start=1)}
        if not isinstance(raw, dict):
            raw = {}
        entries: dict[str, Any] = {}
        for number, adapter in enumerate(adapters, start=1):
            key = f"{_STEP_FIELD_PREFIX}{number}"
            if key not in raw:
                entries[key] = {"value": None, "problem": "no answer was given"}
                continue
            item = raw[key]
            if not isinstance(item, dict) or "value" not in item:
                item = {"value": item}
            entry: dict[str, Any] = {"evidence": _id_list(item.get("evidence"))}
            try:
                entry["value"] = adapter.validate_python(item["value"])
            except ValidationError as exc:
                entry["value"] = None
                entry["problem"] = "the value does not fit the step's type: " + "; ".join(
                    error["msg"] for error in exc.errors()[:2]
                )
            entries[key] = entry
        return entries

    return coerce


def step_problems(column: Column, answer: BaseModel) -> list[str]:
    """What is wrong with the declared steps of ``answer``, one line per step."""
    declared = getattr(answer, "steps", None)
    problems: list[str] = []
    for number in range(1, len(column.steps) + 1 if declared is not None else 1):
        problem = getattr(getattr(declared, f"{_STEP_FIELD_PREFIX}{number}", None), "problem", None)
        if problem:
            problems.append(f"{_STEP_FIELD_PREFIX}{number}: {problem}")
    return problems


# ----------------------------------------------------------------------
# Verifying quotes
# ----------------------------------------------------------------------


def _shift(hit: AlignmentResult, offset: int) -> AlignmentResult:
    return dataclasses.replace(
        hit, char_start=hit.char_start + offset, char_end=hit.char_end + offset
    )


def _accept(hit: AlignmentResult) -> bool:
    """Whether a match is close enough to count as the document's wording."""
    return hit.match_type is not MatchType.FUZZY or hit.match_quality >= EVIDENCE_FUZZY_THRESHOLD


def _verbatim_in(
    index: DocumentIndex, quote: str, segments: Sequence[tuple[int, int]]
) -> AlignmentResult | None:
    """``quote`` inside one of ``segments``: exactly, else normalised."""
    document = index.text
    for start, end in segments:
        position = document.find(quote, start, end)
        if position != -1:
            return AlignmentResult(
                quote, quote, position, position + len(quote), 1.0, MatchType.EXACT
            )
    if len(quote) < MIN_ALIGNMENT_QUERY_LENGTH:
        return None
    for start, end in segments:
        span = index.normalized_text.find(quote, start)
        if span is not None and span[1] <= end:
            matched = document[span[0] : span[1]]
            quality = difflib.SequenceMatcher(None, quote, matched, autojunk=False).ratio()
            return AlignmentResult(quote, matched, span[0], span[1], quality, MatchType.NORMALIZED)
    return None


def locate_quote(
    index: DocumentIndex,
    quote: str,
    annotation_ids: Sequence[str] = (),
    *,
    fuzzy: bool = True,
) -> AlignmentResult | None:
    """Where ``quote`` occurs in the document, or ``None``.

    The text of ``annotation_ids`` is tried first, so a quote that occurs
    more than once is placed where the agent read it; then the whole text.
    Exact and normalised matches are looked for everywhere before the fuzzy
    tier runs at all. That tier scans, so it is kept to the first few
    annotation segments and then the whole text (``fuzzy=False`` skips it).

    A quote shorter than the aligner's minimum says too little to be
    searched for across the document: it is accepted only as an exact match
    inside ``annotation_ids``.
    """
    text = quote.strip()
    if not text or not index.text:
        return None
    segments = [
        segment
        for segment in dict.fromkeys(
            segment
            for annotation_id in annotation_ids
            for segment in index.segments(annotation_id)
        )
        if segment != (0, len(index.text))
    ]
    hit = _verbatim_in(index, text, segments)
    if hit is not None or len(text) < MIN_ALIGNMENT_QUERY_LENGTH:
        return hit
    for hit in align_text_to_document(
        [text], index.text, enable_fuzzy=False, normalized=index.normalized_text
    ):
        return hit
    if not fuzzy:
        return None
    for start, end in segments[:MAX_EVIDENCE_FUZZY_SEGMENTS]:
        for hit in align_text_to_document(
            [text], index.text[start:end], fuzzy_threshold=EVIDENCE_FUZZY_THRESHOLD
        ):
            if _accept(hit):
                return _shift(hit, start)
    for hit in align_text_to_document(
        [text],
        index.text,
        fuzzy_threshold=EVIDENCE_FUZZY_THRESHOLD,
        normalized=index.normalized_text,
    ):
        if _accept(hit):
            return hit
    return None


def verify_evidence(
    index: DocumentIndex,
    claims: Sequence[EvidenceClaim],
    read_annotation_ids: Sequence[str] = (),
) -> list[Evidence]:
    """Check each claimed quote against the document.

    Ids are made unique (``e1``, ``e2``, ... where the agent gave none).
    ``read_annotation_ids`` are the annotations the agent opened, searched
    after the one a claim names. Only the first
    ``MAX_EVIDENCE_FUZZY_LOOKUPS`` quotes that are not found verbatim get a
    fuzzy search, and none once ``EVIDENCE_VERIFY_BUDGET_SECONDS`` have
    passed, which bounds the time one answer can take to check.
    """
    evidence: list[Evidence] = []
    used: set[str] = set()
    fuzzy_left = MAX_EVIDENCE_FUZZY_LOOKUPS
    deadline = time.monotonic() + EVIDENCE_VERIFY_BUDGET_SECONDS
    for number, claim in enumerate(claims[:MAX_GROUNDABLE_STRINGS], start=1):
        evidence_id = claim.id.strip() or f"e{number}"
        while evidence_id in used:
            evidence_id += "'"
        used.add(evidence_id)
        cited = claim.annotation_id if claim.annotation_id in index else None
        preferred = [cited] if cited else []
        nearby = [*preferred, *read_annotation_ids]
        hit = locate_quote(index, claim.quote, nearby, fuzzy=False)
        if hit is None and fuzzy_left > 0 and time.monotonic() < deadline:
            fuzzy_left -= 1
            hit = locate_quote(index, claim.quote, nearby)
        entry = Evidence(
            id=evidence_id,
            annotation_id=cited,
            quote=claim.quote,
            role=claim.role or DEFAULT_EVIDENCE_ROLE,
        )
        if hit is not None:
            native = index.native_location(hit.char_start, hit.char_end)
            entry = entry.model_copy(
                update={
                    "verified": True,
                    "char_start": hit.char_start,
                    "char_end": hit.char_end,
                    "matched_text": hit.matched_text,
                    "match_type": hit.match_type.value,
                    "match_quality": round(hit.match_quality, 4),
                    "annotation_ids": [
                        annotation.id
                        for annotation in index.annotations_covering(
                            hit.char_start, hit.char_end
                        )
                    ],
                    "annotation_type": native.annotation_type if native else None,
                    "page": native.page if native else None,
                    "annotation_json": native.annotation_json if native else None,
                    "page_sizes": native.page_sizes if native else None,
                }
            )
        evidence.append(entry)
    return evidence


def retry_message(
    unverified: Sequence[Evidence], *, missing: bool, steps: Sequence[str] = ()
) -> str:
    """What to tell the agent about evidence or steps that did not check out."""
    parts: list[str] = []
    if unverified:
        listed = "\n".join(
            f'- {entry.id}: "{entry.quote[:EVIDENCE_RETRY_QUOTE_CHARS]}"'
            for entry in unverified[:MAX_EVIDENCE_RETRY_QUOTES]
        )
        parts.append(
            "These evidence quotes could not be found in the document:\n"
            f"{listed}\n"
            "A quote must be copied character for character from the document or a "
            "tool result: no paraphrase, no ellipsis, no passages joined together. "
            "Re-read the passage if you need to, then call the result tool again "
            "with corrected quotes (split a joined quote into separate evidence "
            "items, and drop any passage you cannot quote exactly). Keep the "
            "response unless the correct quote changes the answer."
        )
    elif missing:
        parts.append(
            "The answer needs evidence. Call the result tool again with the same "
            "response and, in `evidence`, the passages it rests on, each quoted "
            "character for character from the document."
        )
    if steps:
        parts.append(
            "These declared steps could not be read:\n"
            + "\n".join(f"- {problem}" for problem in steps)
            + "\nCall the result tool again with `steps` holding one entry per "
            'sub-question, `step_1` first, each as {"value": ..., "evidence": [...]} '
            "with a value of the stated type (null if the document does not give it)."
        )
    return "\n\n".join(parts)


# ----------------------------------------------------------------------
# Reasoning and declared steps
# ----------------------------------------------------------------------


def _number(value: float | None) -> Number | None:
    if value is None:
        return None
    return int(value) if float(value).is_integer() else value


def build_reasoning(
    claims: Sequence[ReasoningClaim],
    evidence_ids: Sequence[str],
    calculations: Sequence[tuple[str, Number]],
) -> list[ReasoningStep]:
    """The record's reasoning: the agent's steps, then unmentioned calculations.

    References to evidence ids that do not exist are dropped. A computation
    step is verified when its expression was run through ``calculate`` (the
    tool's result is recorded), or when re-evaluating it gives the result
    the agent states.
    """
    known = set(evidence_ids)
    ran = {normalize_expression(expression): result for expression, result in calculations}
    mentioned: set[str] = set()
    steps: list[ReasoningStep] = []
    for claim in claims:
        computation: Computation | None = None
        if claim.expression:
            key = normalize_expression(claim.expression)
            claimed = _number(claim.result)
            if key in ran:
                mentioned.add(key)
                computation = Computation(
                    expression=claim.expression, result=ran[key], verified=True
                )
            else:
                try:
                    computed: Number | None = evaluate(claim.expression)
                except CalculationError:
                    computed = None
                if computed is None:
                    computation = Computation(expression=claim.expression, result=claimed)
                else:
                    computation = Computation(
                        expression=claim.expression,
                        result=computed if claimed is None else claimed,
                        verified=claimed is None or results_agree(computed, claimed),
                    )
        steps.append(
            ReasoningStep(
                index=len(steps) + 1,
                kind=claim.kind
                or (REASONING_KIND_COMPUTATION if computation else DEFAULT_REASONING_KIND),
                statement=claim.statement,
                evidence_ids=[i for i in dict.fromkeys(claim.evidence) if i in known],
                computation=computation,
            )
        )
    for expression, result in calculations:
        key = normalize_expression(expression)
        if key in mentioned:
            continue
        mentioned.add(key)
        steps.append(
            ReasoningStep(
                index=len(steps) + 1,
                kind=REASONING_KIND_COMPUTATION,
                statement=f"Calculated {expression} = {result}.",
                computation=Computation(expression=expression, result=result, verified=True),
            )
        )
    return steps


def build_step_results(
    column: Column, answer: BaseModel, evidence_ids: Sequence[str]
) -> list[StepResult]:
    """The record's ``steps`` from the answer's declared-hop fields."""
    declared = getattr(answer, "steps", None)
    if not column.steps or declared is None:
        return []
    known = set(evidence_ids)
    results: list[StepResult] = []
    for number, step in enumerate(column.steps, start=1):
        entry = getattr(declared, f"{_STEP_FIELD_PREFIX}{number}", None)
        value = getattr(entry, "value", None)
        cited = getattr(entry, "evidence", None) or []
        results.append(
            StepResult(
                index=number,
                question=step.question,
                output_type=step.output_type,
                value=TypeAdapter(Any).dump_python(value, mode="json"),
                evidence_ids=[i for i in dict.fromkeys(cited) if i in known],
            )
        )
    return results
