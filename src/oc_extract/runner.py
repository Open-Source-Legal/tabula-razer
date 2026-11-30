"""Run a fieldset over a set of documents and write one JSONL per column.

The standalone counterpart of the server's ``run_extract`` orchestrator:
it fans the fieldset's columns out over the selected documents, but loads
each document's text and annotation hierarchy once and shares it across
that document's columns, and writes results to disk instead of Datacells.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable, Coroutine, Iterable, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any

from pydantic_ai.models import infer_model

from oc_extract import __version__
from oc_extract.constants import (
    DEFAULT_CONCURRENCY,
    DEFAULT_EXTRACT_TASK_NAME,
    FAILURE_MODE_DOCUMENT_LOAD,
    FAILURE_MODE_EXCEPTION,
    JSONL_SUFFIX,
    MANIFEST_FILENAME,
    PROTOCOL_LEGACY,
    RECORD_SCHEMA_VERSION,
    TOOL_NAME,
)
from oc_extract.engine import (
    DocumentContext,
    EngineConfig,
    extract_column,
    failed_record,
)
from oc_extract.llm import (
    is_anthropic_api_model,
    model_label,
    prepare_model,
    resolve_model,
)
from oc_extract.models import Column, Document, ExtractionRecord, Fieldset, SkipReason
from oc_extract.sources.base import DocumentSelection, DocumentSource
from oc_extract.writer import JsonlWriters, atomic_text_writer

logger = logging.getLogger(__name__)

RecordCallback = Callable[[ExtractionRecord], None]


class ConfigurationError(ValueError):
    """The run cannot start (bad model spec, mismatched resume directory...)."""


@dataclass(frozen=True)
class ColumnOutput:
    column: Column
    path: Path
    counts: dict[str, int]


@dataclass(frozen=True)
class RunResult:
    fieldset: Fieldset
    output_dir: Path
    manifest_path: Path
    document_count: int
    columns: list[ColumnOutput] = field(default_factory=list)
    skipped_columns: list[tuple[Column, SkipReason]] = field(default_factory=list)

    @property
    def files(self) -> list[Path]:
        """The JSONL files, one per extracted column, in fieldset order."""
        return [output.path for output in self.columns]

    @property
    def failed_count(self) -> int:
        return sum(output.counts.get("failed", 0) for output in self.columns)


def plan_columns(
    fieldset: Fieldset,
) -> tuple[list[Column], list[tuple[Column, SkipReason]]]:
    """Split a fieldset into columns this package runs and ones it skips."""
    runnable: list[Column] = []
    skipped: list[tuple[Column, SkipReason]] = []
    for column in fieldset.columns:
        if column.is_manual_entry:
            skipped.append((column, SkipReason.MANUAL_ENTRY))
        elif column.task_name != DEFAULT_EXTRACT_TASK_NAME:
            skipped.append((column, SkipReason.CUSTOM_TASK))
        elif not (column.query or column.match_text):
            skipped.append((column, SkipReason.NO_PROMPT))
        else:
            runnable.append(column)
    return runnable, skipped


def shares_cached_document(context: DocumentContext, config: EngineConfig) -> bool:
    """Whether this document's cells can reuse one cached copy of its text.

    True under the multi-hop protocol, with prompt caching on, for a model
    on the Anthropic API, when the text is short enough to ride along in
    the prompt: the cells then share the prompt up to the cache point after
    the document.
    """
    index = context.index
    return (
        config.protocol != PROTOCOL_LEGACY
        and config.prompt_cache
        and is_anthropic_api_model(config.model)
        and not index.text_is_synthetic
        and 0 < len(index.text) <= config.full_text_char_limit
    )


def cache_groups(columns: Sequence[Column]) -> list[list[Column]]:
    """Columns grouped by what their requests have in common before the question.

    The cached prefix covers the tool definitions, and the result tool's
    schema follows the column's type and declared steps. Columns of one
    group therefore share a prefix; columns of different groups do not.
    """
    groups: dict[tuple[Any, ...], list[Column]] = {}
    for column in columns:
        key = (column.output_type.strip(), column.extract_is_list, column.steps)
        groups.setdefault(key, []).append(column)
    return list(groups.values())


def _prepare_model(config: EngineConfig) -> EngineConfig:
    """Build the model once, so a bad spec or missing key fails before work."""
    try:
        model = prepare_model(infer_model(resolve_model(config.model)))
    except Exception as exc:  # noqa: BLE001 - provider SDKs raise assorted types
        raise ConfigurationError(f"Cannot use model {config.model!r}: {exc}") from exc
    return replace(config, model=model)


def _fieldset_fingerprint(fieldset: Fieldset) -> str:
    """Digest of a fieldset's definition, for the resume check.

    A fieldset without declared steps hashes exactly as it did before
    columns could have them, so output directories written by 0.1.0b2 stay
    resumable.
    """
    if any(column.steps for column in fieldset.columns):
        payload = fieldset.model_dump_json()
    else:
        payload = fieldset.model_dump_json(exclude={"columns": {"__all__": {"steps"}}})
    return sha256(payload.encode()).hexdigest()


def _check_resume_target(path: Path, identity: dict[str, Any]) -> None:
    if identity["source"] is None:
        raise ConfigurationError("This document source does not support resume.")
    unverifiable = (
        f"Cannot verify the resume checkpoint in {path.parent}; "
        "choose a new output directory."
    )
    try:
        previous = json.loads(path.read_text(encoding="utf-8"))["run_identity"]
    except FileNotFoundError:
        if any(
            column_file.stat().st_size
            for column_file in path.parent.glob(f"*{JSONL_SUFFIX}")
        ):
            raise ConfigurationError(unverifiable) from None
        return
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ConfigurationError(unverifiable) from exc
    if not isinstance(previous, dict) or previous.keys() != identity.keys():
        raise ConfigurationError(unverifiable)
    differences = [key for key in identity if identity[key] != previous[key]]
    if differences:
        raise ConfigurationError(
            f"{path.parent} holds results for a different extraction scope "
            f"({', '.join(differences)}); choose another output directory."
        )


def _write_manifest(path: Path, payload: dict[str, Any]) -> None:
    with atomic_text_writer(path) as handle:
        json.dump(payload, handle, indent=2, default=str)


async def _run_tasks(coroutines: Iterable[Coroutine[Any, Any, None]]) -> None:
    tasks = [asyncio.create_task(coroutine) for coroutine in coroutines]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        # A failed write or callback must not leave tasks using closed writers.
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


async def run_extraction(
    source: DocumentSource,
    *,
    output_dir: str | Path,
    fieldset_id: str | None = None,
    selection: DocumentSelection | None = None,
    extract_id: str | None = None,
    config: EngineConfig = EngineConfig(),
    concurrency: int = DEFAULT_CONCURRENCY,
    resume: bool = False,
    on_record: RecordCallback | None = None,
) -> RunResult:
    """Extract every runnable column of a fieldset from every selected document.

    Select documents with ``selection`` (a corpus and/or document ids) or
    ``extract_id`` (an existing server extract, which also supplies the
    fieldset unless ``fieldset_id`` overrides it).
    """
    if (selection is None) == (extract_id is None):
        raise ConfigurationError("Pass exactly one of selection or extract_id.")
    if concurrency < 1:
        raise ConfigurationError("concurrency must be at least 1.")
    output_path = Path(output_dir)
    started_at = datetime.now(timezone.utc)

    documents: Sequence[Document]
    resolved_extract_id = None
    if extract_id is not None:
        target = await source.get_extract(extract_id)
        resolved_extract_id = target.id
        fieldset_id = fieldset_id or target.fieldset_id
        corpus_id = target.corpus_id
        documents = target.documents
    else:
        assert selection is not None
        corpus_id = selection.corpus_id
        documents = await source.list_documents(selection)
    if corpus_id is not None:
        corpus_id = source.canonical_corpus_id(corpus_id)
    documents_by_id = {document.id: document for document in documents}
    documents = list(documents_by_id.values())
    if not fieldset_id:
        raise ConfigurationError("A fieldset id is required.")

    fieldset = await source.get_fieldset(fieldset_id)
    runnable, skipped = plan_columns(fieldset)
    for column, reason in skipped:
        logger.warning("Skipping column %r (%s)", column.name, reason.value)

    manifest_path = output_path / MANIFEST_FILENAME
    identity = {
        "source": source.checkpoint_identity(),
        "fieldset": fieldset.id,
        "fieldset_definition": _fieldset_fingerprint(fieldset),
        "extract": resolved_extract_id,
        "corpus": corpus_id,
        "documents": sorted(documents_by_id),
    }
    if resume:
        _check_resume_target(manifest_path, identity)
    if runnable and documents:
        config = _prepare_model(config)

    manifest: dict[str, Any] = {
        "schema_version": RECORD_SCHEMA_VERSION,
        "tool": {"name": TOOL_NAME, "version": __version__},
        "run_identity": identity,
        "fieldset": {"id": fieldset.id, "name": fieldset.name},
        "extract_id": extract_id,
        "corpus_id": corpus_id,
        "document_count": len(documents),
        "model": model_label(config.model),
        "config": {
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
            "request_limit": config.request_limit,
            "output_retries": config.output_retries,
            "similarity_top_k": config.similarity_top_k,
            "full_text_char_limit": config.full_text_char_limit,
            "semantic_search": config.semantic_search,
            "ground_results": config.ground_results,
            "layout": config.layout,
            "hierarchy_labels": list(config.hierarchy_labels),
            "protocol": config.protocol,
            "require_evidence": config.require_evidence,
            "evidence_retries": config.evidence_retries,
            "reasoning_effort": config.reasoning_effort,
            "prompt_cache": config.prompt_cache,
        },
        "started_at": started_at.isoformat(),
        "finished_at": None,
    }
    if not resume:
        # Invalidate the old identity before clearing any of its rows. A
        # restart between these steps cannot adopt them under a new identity.
        manifest_path.unlink(missing_ok=True)
    writers = JsonlWriters(output_path, runnable, resume=resume)
    documents_sem = asyncio.Semaphore(concurrency)
    cells_sem = asyncio.Semaphore(concurrency)

    def emit(record: ExtractionRecord) -> None:
        writers.write(record)
        if on_record is not None:
            on_record(record)

    async def run_cell(context: DocumentContext, column: Column) -> None:
        async with cells_sem:
            try:
                record = await extract_column(
                    context, column, fieldset_id=fieldset.id, config=config
                )
            except Exception as exc:  # noqa: BLE001 - keep the run going
                logger.exception("Unexpected error extracting %r", column.name)
                record = failed_record(
                    fieldset_id=fieldset.id,
                    column=column,
                    document=context.document,
                    failure_mode=FAILURE_MODE_EXCEPTION,
                    error=f"{type(exc).__name__}: {exc}",
                    model=config.model,
                )
        emit(record)

    async def run_document(document: Document) -> None:
        pending = [c for c in runnable if not writers.is_settled(c.id, document.id)]
        if not pending:
            return
        async with documents_sem:
            try:
                context = await DocumentContext.load(
                    source,
                    document,
                    corpus_id,
                    semantic_search=config.semantic_search,
                    layout=config.layout,
                    hierarchy_labels=config.hierarchy_labels,
                    paragraph_fallback=config.protocol != PROTOCOL_LEGACY,
                )
            except Exception as exc:  # noqa: BLE001 - recorded per cell
                logger.error("Could not load document %s: %s", document.id, exc)
                for column in pending:
                    emit(
                        failed_record(
                            fieldset_id=fieldset.id,
                            column=column,
                            document=document,
                            failure_mode=FAILURE_MODE_DOCUMENT_LOAD,
                            error=f"{type(exc).__name__}: {exc}",
                            model=config.model,
                        )
                    )
                return
            if not shares_cached_document(context, config):
                await _run_tasks(run_cell(context, column) for column in pending)
                return

            async def run_group(columns: list[Column]) -> None:
                # The first cell writes the document to the provider's
                # prompt cache; the rest then read it at the cached price
                # instead of each writing its own copy.
                await run_cell(context, columns[0])
                await _run_tasks(run_cell(context, column) for column in columns[1:])

            await _run_tasks(run_group(group) for group in cache_groups(pending))

    try:
        _write_manifest(manifest_path, manifest)
        await _run_tasks(run_document(document) for document in documents)
    finally:
        writers.close()

    columns = [
        ColumnOutput(
            column=column,
            path=writers.paths[column.id],
            counts=dict(writers.counts[column.id]),
        )
        for column in runnable
    ]
    _write_manifest(
        manifest_path,
        {
            **manifest,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "columns": [
                {
                    "id": output.column.id,
                    "name": output.column.name,
                    "file": output.path.name,
                    "output_type": output.column.output_type,
                    "extract_is_list": output.column.extract_is_list,
                    "counts": output.counts,
                }
                for output in columns
            ],
            "skipped_columns": [
                {"id": column.id, "name": column.name, "reason": reason.value}
                for column, reason in skipped
            ],
        },
    )
    return RunResult(
        fieldset=fieldset,
        output_dir=output_path,
        manifest_path=manifest_path,
        document_count=len(documents),
        columns=columns,
        skipped_columns=skipped,
    )
