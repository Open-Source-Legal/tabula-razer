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
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional, TypeVar, cast

from pydantic_ai import Agent, AgentRetries, ToolOutput, capture_run_messages
from pydantic_ai.exceptions import UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import UsageLimits

from oc_extract.constants import (
    DEFAULT_EXTRACT_MODEL,
    DEFAULT_HIERARCHY_LABELS,
    DEFAULT_SIMILARITY_TOP_K,
    EXTRACT_AGENT_REQUEST_LIMIT,
    EXTRACT_FULL_TEXT_CHAR_LIMIT,
    FAILURE_MODE_EXCEPTION,
    FAILURE_MODE_INSUFFICIENT_TEXT,
    FAILURE_MODE_INVALID_COLUMN,
    NONE_RESULT_AGENT_COMMITTED,
    NONE_RESULT_INVALID_OUTPUT,
    NONE_RESULT_USAGE_LIMIT,
    OUTPUT_TOOL_NAME,
    STRUCTURED_OUTPUT_RETRIES,
)
from oc_extract.diagnostics import (
    classify_none_result,
    failure_message,
    usage_from_messages,
)
from oc_extract.grounding import ground_value
from oc_extract.index import DocumentIndex
from oc_extract.layout import LayoutIndex, RawPawls
from oc_extract.llm import ModelSpec, model_label, resolve_model, resolve_temperature
from oc_extract.models import (
    Annotation,
    Column,
    DocumentRelationship,
    Relationship,
    Document,
    ExtractionRecord,
    ExtractionStatus,
    GroundedSpan,
)
from oc_extract.output_types import resolve_target_type, to_jsonable
from oc_extract.prompts import build_extraction_prompt, build_system_prompt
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
    ) -> DocumentContext:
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

    try:
        target = resolve_target_type(column)
        prompt = build_extraction_prompt(
            column,
            "" if context.index.text_is_synthetic else context.index.text,
            full_text_char_limit=config.full_text_char_limit,
        )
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
        index=context.index,
        semantic_search=semantic,
        similarity_top_k=config.similarity_top_k,
    )
    settings: ModelSettings = {
        "temperature": resolve_temperature(model, config.temperature)
    }
    if config.max_tokens is not None:
        settings["max_tokens"] = config.max_tokens

    messages: list[ModelMessage] = []
    output: Any = None
    run_failure: str | None = None
    try:
        agent = Agent(
            model,
            instructions=build_system_prompt(
                document,
                semantic_search=bool(semantic),
                text_is_synthetic=context.index.text_is_synthetic,
                relationships=context.index.has_relationships,
                document_relationships=bool(context.index.document_relationships),
            ),
            # ``target`` is built at runtime, so its static type is unknown.
            output_type=ToolOutput(cast(Any, Optional[target]), name=OUTPUT_TOOL_NAME),
            deps_type=ExtractionDeps,
            tools=build_tools(
                semantic_search=bool(semantic),
                relationships=context.index.has_relationships,
                document_relationships=bool(context.index.document_relationships),
            ),
            model_settings=settings,
            retries=AgentRetries(output=config.output_retries),
        )
        with capture_run_messages() as messages:
            result = await agent.run(
                prompt.text,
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
        logger.exception("Extraction failed for %s / %s", document.id, column.name)
        return failed_record(
            fieldset_id=fieldset_id,
            column=column,
            document=document,
            failure_mode=FAILURE_MODE_EXCEPTION,
            error=f"{type(exc).__name__}: {exc}",
            model=model,
            started_at=started_at,
            sources=deps.cited_annotation_ids,
            usage=usage_from_messages(messages),
            llm_call_log=_llm_log(messages) if config.include_llm_log else None,
        )

    common: dict[str, Any] = dict(
        fieldset_id=fieldset_id,
        column_id=column.id,
        column_name=column.name,
        document_id=document.id,
        document_title=document.title,
        output_type=column.output_type,
        extract_is_list=column.extract_is_list,
        sources=deps.cited_annotation_ids,
        model=model_label(model),
        usage=usage_from_messages(messages),
        started_at=started_at,
        llm_call_log=_llm_log(messages) if config.include_llm_log else None,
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
        if context.index.text_is_synthetic:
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

    data = to_jsonable(output, target)
    grounding: list[GroundedSpan] = []
    if config.ground_results:
        try:
            grounding = await asyncio.to_thread(
                ground_value, data, context.index, deps.grounding_annotation_ids()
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
