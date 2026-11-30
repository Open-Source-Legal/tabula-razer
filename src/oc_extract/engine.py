"""Extract one column from one document with a pydantic-ai agent.

This is the standalone counterpart of the server's ``doc_extract_query_task``:
same prompt assembly, model temperature rules, request budget, output
retries and failure-mode vocabulary. What differs is the substrate — the
agent's tools read a :class:`~oc_extract.index.DocumentIndex` built from an
API instead of the server's ORM and vector store — and the result, which is
an :class:`~oc_extract.models.ExtractionRecord` rather than a ``Datacell``.

The structured output is a forced ``final_result`` tool whose argument is
``Optional[<column type>]``: the agent can always commit to an explicit
null, so "not in this document" is a first-class answer rather than an
ambiguous ``None``.

Under the default multi-hop protocol the same tool also takes the evidence
and reasoning behind the value (:mod:`oc_extract.evidence`). Each quote is
checked against the document as the agent commits; one that cannot be found
is sent back once for correction, and after that the answer is accepted
with the quote marked unverified. Evidence can only fail a cell when
``EngineConfig.require_evidence`` is set. ``protocol="legacy"`` runs the
0.1.0b2 prompts, tools and result schema instead.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional, TypeVar, cast

from pydantic import BaseModel
from pydantic_ai import (
    Agent,
    AgentRetries,
    ModelRetry,
    RunContext,
    ToolOutput,
    capture_run_messages,
)
from pydantic_ai.exceptions import UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.messages import (
    CachePoint,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    UserPromptPart,
)
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import UsageLimits

from oc_extract.constants import (
    DEFAULT_EVIDENCE_RETRIES,
    DEFAULT_EXTRACT_MODEL,
    DEFAULT_HIERARCHY_LABELS,
    DEFAULT_SIMILARITY_TOP_K,
    EXTRACT_AGENT_REQUEST_LIMIT,
    EXTRACT_FULL_TEXT_CHAR_LIMIT,
    FAILURE_MODE_EVIDENCE_UNVERIFIED,
    FAILURE_MODE_EXCEPTION,
    FAILURE_MODE_INSUFFICIENT_TEXT,
    FAILURE_MODE_INVALID_COLUMN,
    NONE_RESULT_AGENT_COMMITTED,
    NONE_RESULT_INVALID_OUTPUT,
    NONE_RESULT_USAGE_LIMIT,
    OUTPUT_TOOL_NAME,
    PROTOCOL_LEGACY,
    PROTOCOL_MULTI_HOP,
    PROTOCOLS,
    REASONING_EFFORTS,
    STRUCTURED_OUTPUT_RETRIES,
)
from oc_extract.diagnostics import (
    classify_none_result,
    failure_message,
    usage_from_messages,
)
from oc_extract.evidence import (
    RESPONSE_FIELD,
    build_answer_model,
    build_reasoning,
    build_step_results,
    retry_message,
    step_problems,
    verify_evidence,
)
from oc_extract.grounding import ground_value
from oc_extract.index import DocumentIndex
from oc_extract.layout import LayoutIndex, RawPawls
from oc_extract.llm import (
    ModelSpec,
    is_anthropic_api_model,
    model_label,
    prepare_model,
    reasoning_settings,
    rejects_sampling_settings,
    resolve_model,
    resolve_temperature,
)
from oc_extract.models import (
    Annotation,
    Column,
    DocumentRelationship,
    Evidence,
    Relationship,
    Document,
    ExtractionRecord,
    ExtractionStatus,
    GroundedSpan,
)
from oc_extract.output_types import resolve_target_type, to_jsonable
from oc_extract.prompts import (
    build_extraction_prompt,
    build_prompt_parts,
    build_system_prompt,
)
from oc_extract.sources.base import DocumentSource, SourceError
from oc_extract.tools import ExtractionDeps, SemanticSearchFn, build_tools

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EngineConfig:
    """Run-wide extraction settings."""

    model: ModelSpec = DEFAULT_EXTRACT_MODEL
    #: ``None`` = 0 for Anthropic models, the package default otherwise.
    temperature: float | None = None
    max_tokens: int | None = None
    request_limit: int = EXTRACT_AGENT_REQUEST_LIMIT
    output_retries: int = STRUCTURED_OUTPUT_RETRIES
    similarity_top_k: int = DEFAULT_SIMILARITY_TOP_K
    full_text_char_limit: int = EXTRACT_FULL_TEXT_CHAR_LIMIT
    semantic_search: bool = True
    ground_results: bool = True
    include_llm_log: bool = False
    #: Read the source's PAWLS token layer to place PDF annotations exactly
    #: and give grounded values bounding boxes.
    layout: bool = True
    #: Relationship labels read as parent → child edges where annotations
    #: have no ``parent_id``.
    hierarchy_labels: tuple[str, ...] = DEFAULT_HIERARCHY_LABELS
    #: ``"multi_hop"``: resolve defined terms and cross-references before
    #: committing, and record evidence and reasoning. ``"legacy"``: the
    #: prompts, tools and result schema of 0.1.0b2, unchanged.
    protocol: str = PROTOCOL_MULTI_HOP
    #: Fail a cell (``evidence_unverified``) whose answer has no evidence,
    #: or evidence that cannot be found in the document. Off by default:
    #: evidence then never costs a cell its answer.
    require_evidence: bool = False
    #: Times the agent is asked to correct evidence that cannot be verified.
    evidence_retries: int = DEFAULT_EVIDENCE_RETRIES
    #: Reasoning / thinking effort: ``minimal``, ``low``, ``medium``,
    #: ``high``, ``xhigh`` or ``max``. ``None`` leaves the model's default.
    reasoning_effort: str | None = None
    #: Mark the document as a prompt-cache breakpoint (multi-hop protocol),
    #: and let Anthropic cache the growing conversation.
    prompt_cache: bool = True

    def __post_init__(self) -> None:
        if self.protocol not in PROTOCOLS:
            raise ValueError(
                f"Unknown protocol {self.protocol!r}; choose one of {', '.join(PROTOCOLS)}."
            )
        if self.reasoning_effort is not None and self.reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(
                f"Unknown reasoning effort {self.reasoning_effort!r}; choose one of "
                f"{', '.join(REASONING_EFFORTS)}."
            )
        if self.evidence_retries < 0:
            raise ValueError("evidence_retries cannot be negative.")


@dataclass
class DocumentContext:
    """Everything the agent may read for one document, loaded once."""

    document: Document
    index: DocumentIndex
    semantic_search: SemanticSearchFn | None = None

    @classmethod
    async def load(
        cls,
        source: DocumentSource,
        document: Document,
        corpus_id: str | None,
        *,
        semantic_search: bool = True,
        layout: bool = True,
        hierarchy_labels: Collection[str] = DEFAULT_HIERARCHY_LABELS,
        paragraph_fallback: bool = True,
    ) -> DocumentContext:
        """Fetch and index everything about ``document``.

        ``paragraph_fallback`` gives a document that has text but no
        annotations paragraph annotations made from the text, so search
        and traversal work on it. Pass ``False`` for the 0.1.0b2 behaviour
        (an empty index, read only through ``load_document_text``).
        """
        text, annotations, pawls, relationships, links = await asyncio.gather(
            source.get_document_text(document),
            source.get_annotations(document, corpus_id),
            _load_pawls(source, document) if layout else _no_pawls(),
            _load_optional(source.get_relationships, document, corpus_id, "relationships"),
            _load_optional(
                source.get_document_relationships, document, corpus_id, "document relationships"
            ),
        )
        # Indexing tokens and locating thousands of annotations is CPU-bound.
        index = await asyncio.to_thread(
            _build_index,
            document,
            annotations,
            text,
            pawls,
            relationships,
            hierarchy_labels,
            links,
            paragraph_fallback,
        )

        async def search(query: str, limit: int) -> list[tuple[str, float]]:
            return await source.semantic_search(
                document, query, corpus_id=corpus_id, limit=limit
            )

        enabled = semantic_search and source.supports_semantic_search
        return cls(
            document=document,
            index=index,
            semantic_search=search if enabled else None,
        )


async def _load_pawls(source: DocumentSource, document: Document) -> RawPawls | None:
    try:
        return await source.get_pawls_pages(document)
    except SourceError as exc:
        logger.warning(
            "No PAWLS layer for document %s (%s); token positions are not used",
            document.id,
            exc,
        )
        return None


async def _no_pawls() -> None:
    return None


_Item = TypeVar("_Item")


async def _load_optional(
    fetch: Callable[[Document, str | None], Awaitable[list[_Item]]],
    document: Document,
    corpus_id: str | None,
    what: str,
) -> list[_Item]:
    try:
        return await fetch(document, corpus_id)
    except SourceError as exc:
        logger.warning(
            "No %s for document %s (%s); indexing without them",
            what,
            document.id,
            exc,
        )
        return []


def _build_index(
    document: Document,
    annotations: list[Annotation],
    text: str,
    pawls: RawPawls | None,
    relationships: list[Relationship],
    hierarchy_labels: Collection[str],
    document_relationships: list[DocumentRelationship],
    paragraph_fallback: bool = False,
) -> DocumentIndex:
    # Only the compact token index outlives this call, not the PAWLS pages.
    layout = LayoutIndex.from_pawls(pawls) if pawls else None
    return DocumentIndex(
        document,
        annotations,
        text,
        layout=layout,
        relationships=relationships,
        hierarchy_labels=hierarchy_labels,
        document_relationships=document_relationships,
        paragraph_fallback=paragraph_fallback,
    )


def _now() -> datetime:
    return datetime.now(timezone.utc)


def failed_record(
    *,
    fieldset_id: str,
    column: Column,
    document: Document,
    failure_mode: str,
    error: str,
    model: ModelSpec,
    started_at: datetime | None = None,
    **extra: Any,
) -> ExtractionRecord:
    """A ``failed`` record for a cell that could not be extracted."""
    return ExtractionRecord(
        fieldset_id=fieldset_id,
        column_id=column.id,
        column_name=column.name,
        document_id=document.id,
        document_title=document.title,
        status=ExtractionStatus.FAILED,
        output_type=column.output_type,
        extract_is_list=column.extract_is_list,
        failure_mode=failure_mode,
        error=error,
        model=model_label(model),
        started_at=started_at or _now(),
        completed_at=_now(),
        **extra,
    )


def _llm_log(messages: list[ModelMessage]) -> list[Any]:
    log: list[Any] = json.loads(ModelMessagesTypeAdapter.dump_json(messages))
    return log


@dataclass
class _Commit:
    """The latest answer the agent committed that matched the column's type."""

    answer: BaseModel | None = None
    evidence: list[Evidence] = field(default_factory=list)
    evidence_retries: int = 0


def _sources(deps: ExtractionDeps) -> list[str]:
    """Cited annotation ids, without the index's own paragraph chunks."""
    synthetic = deps.index.synthetic_annotation_ids
    return [i for i in deps.cited_annotation_ids if i not in synthetic]


def _model_settings(model: ModelSpec, config: EngineConfig) -> ModelSettings:
    settings: dict[str, Any] = {}
    # A model that refuses sampling settings gets none unless asked.
    if config.temperature is not None or not rejects_sampling_settings(model):
        settings["temperature"] = resolve_temperature(model, config.temperature)
    if config.max_tokens is not None:
        settings["max_tokens"] = config.max_tokens
    settings.update(reasoning_settings(model, config.reasoning_effort))
    if (
        config.protocol != PROTOCOL_LEGACY
        and config.prompt_cache
        and is_anthropic_api_model(model)
    ):
        # Cache the conversation as it grows, so each request re-reads the
        # earlier tool results at the cached price.
        settings["anthropic_cache"] = True
    return cast(ModelSettings, settings)


async def extract_column(
    context: DocumentContext,
    column: Column,
    *,
    fieldset_id: str,
    config: EngineConfig = EngineConfig(),
) -> ExtractionRecord:
    """Extract ``column`` from ``context.document``; never raises for a cell."""
    started_at = _now()
    model = resolve_model(config.model)
    document = context.document
    index = context.index
    legacy = config.protocol == PROTOCOL_LEGACY
    full_text = "" if index.text_is_synthetic else index.text

    user_prompt: str
    history: list[ModelMessage] | None = None
    try:
        target = resolve_target_type(column)
        output_type: Any = Optional[target]
        if legacy:
            user_prompt = build_extraction_prompt(
                column, full_text, full_text_char_limit=config.full_text_char_limit
            ).text
        else:
            parts = build_prompt_parts(
                column, full_text, full_text_char_limit=config.full_text_char_limit
            )
            user_prompt = parts.question
            if parts.document is not None:
                # The document goes first, in a message of its own that
                # ends at a cache point: every request of this cell, and
                # every other column of the document with the same result
                # type, shares the prefix up to there.
                document_part: list[Any] = [parts.document]
                if config.prompt_cache:
                    document_part.append(CachePoint())
                history = [ModelRequest(parts=[UserPromptPart(content=document_part)])]
            output_type = build_answer_model(target, column)
    except ValueError as exc:
        return failed_record(
            fieldset_id=fieldset_id,
            column=column,
            document=document,
            failure_mode=FAILURE_MODE_INVALID_COLUMN,
            error=str(exc),
            model=model,
            started_at=started_at,
        )

    semantic = context.semantic_search if config.semantic_search else None
    deps = ExtractionDeps(
        index=index,
        semantic_search=semantic,
        similarity_top_k=config.similarity_top_k,
        limit_to_label=None if legacy else column.limit_to_label,
        must_contain_text=None if legacy else column.must_contain_text,
    )
    commit = _Commit()

    messages: list[ModelMessage] = []
    output: Any = None
    run_failure: str | None = None
    try:
        model = prepare_model(model)
        agent = Agent(
            model,
            instructions=build_system_prompt(
                document,
                semantic_search=bool(semantic),
                text_is_synthetic=index.text_is_synthetic,
                relationships=index.has_relationships,
                document_relationships=bool(index.document_relationships),
                protocol=config.protocol,
            ),
            # ``output_type`` is built at runtime, so its static type is unknown.
            output_type=ToolOutput(cast(Any, output_type), name=OUTPUT_TOOL_NAME),
            deps_type=ExtractionDeps,
            tools=build_tools(
                semantic_search=bool(semantic),
                relationships=index.has_relationships,
                document_relationships=bool(index.document_relationships),
                protocol=config.protocol,
            ),
            model_settings=_model_settings(model, config),
            retries=AgentRetries(output=config.output_retries),
        )

        if not legacy:

            @agent.output_validator
            async def check_evidence(ctx: RunContext[ExtractionDeps], answer: Any) -> Any:
                evidence = await asyncio.to_thread(
                    verify_evidence,
                    index,
                    answer.evidence,
                    ctx.deps.grounding_annotation_ids(),
                )
                # Kept even if a retry is asked for: should the run then end
                # without a better answer, this one still stands.
                commit.answer, commit.evidence = answer, evidence
                unverified = [entry for entry in evidence if not entry.verified]
                missing = (
                    config.require_evidence
                    and getattr(answer, RESPONSE_FIELD) is not None
                    and not evidence
                )
                unread_steps = step_problems(column, answer)
                if (
                    (unverified or missing or unread_steps)
                    and commit.evidence_retries < config.evidence_retries
                    # Never spend the last output retry on evidence.
                    and ctx.retry < ctx.max_retries
                ):
                    commit.evidence_retries += 1
                    raise ModelRetry(
                        retry_message(unverified, missing=missing, steps=unread_steps)
                    )
                return answer

        with capture_run_messages() as messages:
            result = await agent.run(
                user_prompt,
                message_history=history,
                deps=deps,
                usage_limits=UsageLimits(request_limit=config.request_limit),
            )
        output = result.output
    except UsageLimitExceeded as exc:
        logger.warning(
            "Request budget hit for %s / %s: %s", document.id, column.name, exc
        )
        run_failure = NONE_RESULT_USAGE_LIMIT
    except UnexpectedModelBehavior as exc:
        logger.warning("Agent gave up on %s / %s: %s", document.id, column.name, exc)
        run_failure = classify_none_result(messages, config.request_limit)
        if run_failure == NONE_RESULT_AGENT_COMMITTED:
            # It did call the result tool — but never with a valid value.
            run_failure = NONE_RESULT_INVALID_OUTPUT
    except Exception as exc:  # noqa: BLE001 - one bad cell must not stop a run
        if commit.answer is None:
            logger.exception("Extraction failed for %s / %s", document.id, column.name)
            return failed_record(
                fieldset_id=fieldset_id,
                column=column,
                document=document,
                failure_mode=FAILURE_MODE_EXCEPTION,
                error=f"{type(exc).__name__}: {exc}",
                model=model,
                started_at=started_at,
                sources=_sources(deps),
                usage=usage_from_messages(messages),
                llm_call_log=_llm_log(messages) if config.include_llm_log else None,
            )
        # The provider (or anything else) failed while the agent was correcting
        # its evidence. The answer it had already committed stands.
        logger.warning(
            "Run for %s / %s ended with %s after an answer was committed",
            document.id,
            column.name,
            type(exc).__name__,
        )
        run_failure = FAILURE_MODE_EXCEPTION

    common: dict[str, Any] = dict(
        fieldset_id=fieldset_id,
        column_id=column.id,
        column_name=column.name,
        document_id=document.id,
        document_title=document.title,
        output_type=column.output_type,
        extract_is_list=column.extract_is_list,
        sources=_sources(deps),
        model=model_label(model),
        usage=usage_from_messages(messages),
        started_at=started_at,
        llm_call_log=_llm_log(messages) if config.include_llm_log else None,
    )

    evidence: list[Evidence] = []
    if not legacy:
        # The answer model is built per column, so its fields are untyped here.
        answer: Any = commit.answer
        if run_failure is not None and answer is not None:
            # The run ended while the agent was correcting its evidence (or
            # after it had). The value it committed matched the column's
            # type, so the cell completes as it would have without evidence.
            logger.info(
                "Keeping the committed answer for %s / %s after %s",
                document.id,
                column.name,
                run_failure,
            )
            run_failure = None
        if run_failure is None and answer is not None:
            output = getattr(answer, RESPONSE_FIELD)
            evidence = commit.evidence
            evidence_ids = [entry.id for entry in evidence]
            common.update(
                evidence=evidence,
                reasoning=build_reasoning(
                    answer.reasoning, evidence_ids, deps.calculations
                ),
                steps=build_step_results(column, answer, evidence_ids),
            )

    if run_failure is not None:
        return ExtractionRecord(
            **common,
            status=ExtractionStatus.FAILED,
            failure_mode=run_failure,
            error=failure_message(run_failure, config.request_limit),
            completed_at=_now(),
        )
    if output is None:
        if index.text_is_synthetic:
            return ExtractionRecord(
                **common,
                status=ExtractionStatus.FAILED,
                failure_mode=FAILURE_MODE_INSUFFICIENT_TEXT,
                error="The source did not supply full document text to verify absence.",
                completed_at=_now(),
            )
        return ExtractionRecord(
            **common,
            status=ExtractionStatus.NOT_FOUND,
            failure_mode=NONE_RESULT_AGENT_COMMITTED,
            completed_at=_now(),
        )
    if not legacy and config.require_evidence:
        unverified = [entry.id for entry in evidence if not entry.verified]
        if not evidence or unverified:
            return ExtractionRecord(
                **common,
                status=ExtractionStatus.FAILED,
                failure_mode=FAILURE_MODE_EVIDENCE_UNVERIFIED,
                error=(
                    "The agent committed an answer whose evidence could not be "
                    "verified against the document ("
                    + (
                        "unverified quotes: " + ", ".join(unverified)
                        if unverified
                        else "no evidence given"
                    )
                    + "). Rerun without require_evidence to keep such answers."
                ),
                completed_at=_now(),
            )

    data = to_jsonable(output, target)
    grounding: list[GroundedSpan] = []
    if config.ground_results:
        try:
            grounding = await asyncio.to_thread(
                ground_value, data, index, deps.grounding_annotation_ids()
            )
        except Exception:  # noqa: BLE001 - grounding is best-effort
            logger.warning(
                "Grounding failed for %s / %s", document.id, column.name, exc_info=True
            )
    return ExtractionRecord(
        **common,
        status=ExtractionStatus.COMPLETED,
        data=data,
        grounding=grounding,
        completed_at=_now(),
    )
