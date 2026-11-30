"""``tabula-razer`` command line.

Examples::

    # every document of a corpus, against a live OpenContracts server
    export OC_API_TOKEN=...            # JWT or API key
    tabula-razer run --api-url https://contracts.example.com \\
        --fieldset 12 --corpus 4 --output-dir out/

    # the documents of an existing server extract (fieldset comes with it)
    tabula-razer run --api-url ... --extract 31 --output-dir out/

    # offline, from a JSON bundle, with no LLM calls (plumbing smoke test)
    tabula-razer run --bundle bundle.json --fieldset fs-1 --corpus c-1 \\
        --output-dir out/ --model test

    # an OpenContracts corpus export as it is, fieldsets from a JSON file
    tabula-razer run --oc-export corpus.zip --fieldsets fieldsets.json \\
        --fieldset fs-1 --corpus 7 --output-dir out/

    # every extract of a bundle (a benchmark), then score the run
    tabula-razer run --bundle bundle.json --all-extracts --output-dir out/
    tabula-razer eval --gold gold.json --run-dir out/

    # a public benchmark file into a bundle plus gold
    tabula-razer convert --format legalbench-rag --input data/ \\
        --sample 50 --bundle-out bundle.json --gold-out gold.json

``run`` prints the JSONL paths (one per extracted column) on stdout;
progress and the summary go to stderr. ``eval`` prints its report on stdout.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from oc_extract import __version__
from oc_extract.constants import (
    AUTH_SCHEMES,
    DEFAULT_AUTH_SCHEME,
    DEFAULT_CONCURRENCY,
    DEFAULT_EXTRACT_MODEL,
    DEFAULT_HIERARCHY_LABELS,
    DEFAULT_SIMILARITY_TOP_K,
    DEFAULT_EVIDENCE_RETRIES,
    EXTRACT_AGENT_REQUEST_LIMIT,
    EXTRACT_FULL_TEXT_CHAR_LIMIT,
    PROTOCOL_LEGACY,
    PROTOCOL_MULTI_HOP,
    REASONING_EFFORTS,
    TOOL_NAME,
)
from oc_extract.engine import EngineConfig
from oc_extract.evals.adapters import (
    AdapterError,
    convert_docmath,
    convert_legalbench_rag,
    write_conversion,
)
from oc_extract.evals.gold import GoldFile
from oc_extract.evals.scoring import Prices, format_report, load_records, score_run
from oc_extract.models import ExtractionRecord
from oc_extract.output_types import describe_output_type
from oc_extract.runner import ConfigurationError, RunResult, plan_columns, run_extraction
from oc_extract.sources import (
    BundleSource,
    DocumentSelection,
    DocumentSource,
    OpenContractsExportSource,
    OpenContractsGraphQLSource,
    SourceError,
)
from oc_extract.writer import slugify

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_FAILED_CELLS = 3

ENV_API_URL = "OC_API_URL"
ENV_API_TOKEN = "OC_API_TOKEN"
ENV_AUTH_SCHEME = "OC_AUTH_SCHEME"
ENV_MODEL = "OC_EXTRACT_MODEL"


def _add_source_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("source (one of)")
    group.add_argument(
        "--api-url",
        default=os.environ.get(ENV_API_URL),
        help=f"OpenContracts base URL or GraphQL endpoint [${ENV_API_URL}]",
    )
    group.add_argument("--bundle", type=Path, help="Offline JSON bundle instead")
    group.add_argument(
        "--oc-export",
        type=Path,
        help="OpenContracts corpus export (ZIP, directory or data.json), read "
        "natively; needs --fieldsets",
    )
    group.add_argument(
        "--fieldsets",
        type=Path,
        help="JSON fieldsets for --oc-export (exports carry no extraction columns)",
    )
    auth = parser.add_argument_group("authentication")
    auth.add_argument(
        "--token",
        default=os.environ.get(ENV_API_TOKEN),
        help=f"API credential; prefer ${ENV_API_TOKEN} over the flag",
    )
    auth.add_argument(
        "--auth-scheme",
        choices=AUTH_SCHEMES,
        default=os.environ.get(ENV_AUTH_SCHEME, DEFAULT_AUTH_SCHEME),
        help="Bearer (JWT) or KEY (API key) [%(default)s]",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description="Run an OpenContracts fieldset against an OpenContracts-"
        "compatible API and write one JSONL file per field.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("-v", "--verbose", action="count", default=0)
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="Extract a fieldset to JSONL files")
    _add_source_arguments(run)
    target = run.add_argument_group("what to extract")
    target.add_argument("--fieldset", help="Fieldset id (optional with --extract)")
    target.add_argument("--corpus", help="Corpus id: all its documents")
    target.add_argument(
        "--document",
        action="append",
        default=[],
        help="Document id (repeatable); combine with --corpus to scope annotations",
    )
    target.add_argument("--extract", help="Existing extract id: its documents")
    target.add_argument(
        "--all-extracts",
        action="store_true",
        help="Every extract of a --bundle, each into its own directory under "
        "--output-dir (how a benchmark bundle is run)",
    )
    run.add_argument("--output-dir", type=Path, required=True)
    model = run.add_argument_group("model")
    model.add_argument(
        "--model",
        default=os.environ.get(ENV_MODEL, DEFAULT_EXTRACT_MODEL),
        help="pydantic-ai model spec, or 'test' for no LLM calls [%(default)s]",
    )
    model.add_argument("--temperature", type=float)
    model.add_argument("--max-tokens", type=int)
    model.add_argument("--request-limit", type=int, default=EXTRACT_AGENT_REQUEST_LIMIT)
    model.add_argument("--similarity-top-k", type=int, default=DEFAULT_SIMILARITY_TOP_K)
    model.add_argument(
        "--full-text-char-limit",
        type=int,
        default=EXTRACT_FULL_TEXT_CHAR_LIMIT,
        help="Inject the whole text into prompts at or below this size",
    )
    model.add_argument(
        "--reasoning-effort",
        choices=REASONING_EFFORTS,
        help="Reasoning/thinking effort to ask of the model [the model's default]",
    )
    protocol = run.add_argument_group("extraction protocol")
    protocol.add_argument(
        "--legacy-protocol",
        action="store_true",
        help="Use the 0.1.0b2 protocol: no definition or cross-reference "
        "resolution, no evidence or reasoning, the original tools and prompts",
    )
    protocol.add_argument(
        "--require-evidence",
        action="store_true",
        help="Fail a cell whose answer has no evidence that can be verified "
        "in the document",
    )
    protocol.add_argument(
        "--evidence-retries",
        type=int,
        default=DEFAULT_EVIDENCE_RETRIES,
        help="Times the model is asked to fix evidence that cannot be verified "
        "[%(default)s]",
    )
    protocol.add_argument(
        "--no-prompt-cache",
        action="store_true",
        help="Do not mark the document as a prompt-cache breakpoint",
    )
    run.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    run.add_argument("--no-semantic-search", action="store_true")
    run.add_argument("--no-grounding", action="store_true")
    run.add_argument(
        "--hierarchy-label",
        action="append",
        default=[],
        metavar="LABEL",
        help="Relationship label to read as parent -> child edges where "
        f"annotations have no parent_id (repeatable; {DEFAULT_HIERARCHY_LABELS[0]} "
        "always applies)",
    )
    run.add_argument(
        "--no-layout",
        action="store_true",
        help="Ignore PDF token layers (PAWLS): place annotations by text search "
        "and ground values without bounding boxes",
    )
    run.add_argument(
        "--include-llm-log",
        action="store_true",
        help="Store each cell's full LLM message history in its record",
    )
    run.add_argument(
        "--resume",
        action="store_true",
        help="Keep settled results in --output-dir and run only the rest",
    )
    run.add_argument(
        "--strict",
        action="store_true",
        help=f"Exit {EXIT_FAILED_CELLS} if any cell failed",
    )

    describe = commands.add_parser("fieldset", help="Show a fieldset's columns")
    _add_source_arguments(describe)
    describe.add_argument("--fieldset", required=True)

    evaluate = commands.add_parser(
        "eval", help="Score a run's JSONL records against a gold file"
    )
    evaluate.add_argument("--gold", type=Path, required=True, help="Gold file (JSON)")
    evaluate.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Output directory of a run; searched recursively for JSONL files",
    )
    evaluate.add_argument(
        "--evidence-source",
        choices=("auto", "evidence", "grounding", "union"),
        default="auto",
        help="Which record field counts as predicted evidence: verified "
        "'evidence' spans, 'grounding' spans, both, or evidence where a record "
        "has any and grounding otherwise [%(default)s]",
    )
    evaluate.add_argument("--report", type=Path, help="Also write the report as JSON")
    prices = evaluate.add_argument_group(
        "cost estimate (dollars per million tokens; needs input and output)"
    )
    prices.add_argument("--input-price", type=float)
    prices.add_argument("--output-price", type=float)
    prices.add_argument("--cache-read-price", type=float)
    prices.add_argument("--cache-write-price", type=float)

    convert = commands.add_parser(
        "convert", help="Convert a benchmark file on disk into a bundle plus gold"
    )
    convert.add_argument(
        "--format",
        choices=("legalbench-rag", "docmath"),
        required=True,
        help="legalbench-rag: a data directory with benchmarks/ and corpus/; "
        "docmath: a DocMath-Eval JSON or JSONL file",
    )
    convert.add_argument("--input", type=Path, required=True)
    convert.add_argument("--bundle-out", type=Path, required=True)
    convert.add_argument("--gold-out", type=Path, required=True)
    convert.add_argument(
        "--benchmark", default="cuad", help="LegalBench-RAG benchmark name [%(default)s]"
    )
    convert.add_argument("--sample", type=int, help="Number of questions to draw")
    convert.add_argument("--seed", type=int, default=0, help="Sampling seed [%(default)s]")
    convert.add_argument(
        "--max-document-chars",
        type=int,
        help="LegalBench-RAG: leave out questions on longer documents",
    )
    return parser


def _source(args: argparse.Namespace) -> DocumentSource:
    if sum(bool(s) for s in (args.api_url, args.bundle, args.oc_export)) != 1:
        raise ConfigurationError(
            "Pass exactly one of --api-url, --bundle or --oc-export."
        )
    if bool(args.oc_export) != bool(args.fieldsets):
        raise ConfigurationError("--oc-export and --fieldsets go together.")
    if args.oc_export:
        return OpenContractsExportSource.from_paths(args.oc_export, args.fieldsets)
    if args.bundle:
        return BundleSource.from_path(args.bundle)
    return OpenContractsGraphQLSource(
        args.api_url,
        token=args.token,
        auth_scheme=args.auth_scheme,
        semantic_search=not getattr(args, "no_semantic_search", False),
    )


def _progress(record: ExtractionRecord) -> None:
    detail = f" ({record.failure_mode})" if record.failure_mode else ""
    title = record.document_title or record.document_id
    print(
        f"{record.status.value:<9} {record.column_name} <- {title}{detail}",
        file=sys.stderr,
    )


def _extract_directories(extract_ids: Sequence[str]) -> dict[str, str]:
    """A distinct directory name per extract id, in the order given.

    Ids that differ only in case or punctuation slug to the same name; the
    later one gets a numeric suffix rather than the earlier one's directory.
    """
    names: dict[str, str] = {}
    taken: set[str] = set()
    for extract_id in dict.fromkeys(extract_ids):
        base = slugify(extract_id) or "extract"
        candidate, suffix = base, 2
        while candidate in taken:
            candidate, suffix = f"{base}-{suffix}", suffix + 1
        taken.add(candidate)
        names[extract_id] = candidate
    return names


def _report_run(result: RunResult) -> None:
    for column, reason in result.skipped_columns:
        print(f"skipped   {column.name} ({reason.value})", file=sys.stderr)
    print(
        f"{result.fieldset.name}: {result.document_count} document(s), "
        f"{len(result.files)} column file(s), {result.failed_count} failed cell(s); "
        f"manifest at {result.manifest_path}",
        file=sys.stderr,
    )
    for path in result.files:
        print(path)


async def _run(args: argparse.Namespace) -> int:
    if args.all_extracts and (args.extract or args.corpus or args.document or args.fieldset):
        raise ConfigurationError(
            "--all-extracts cannot be combined with --extract, --fieldset, "
            "--corpus or --document."
        )
    if args.extract and (args.corpus or args.document):
        raise ConfigurationError(
            "--extract cannot be combined with --corpus/--document."
        )
    selection: DocumentSelection | None = None
    if not args.extract and not args.all_extracts:
        if not (args.corpus or args.document):
            raise ConfigurationError("Pass --corpus, --document or --extract.")
        if not args.fieldset:
            raise ConfigurationError("--fieldset is required without --extract.")
        selection = DocumentSelection(
            corpus_id=args.corpus, document_ids=tuple(args.document)
        )
    config = EngineConfig(
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        request_limit=args.request_limit,
        similarity_top_k=args.similarity_top_k,
        full_text_char_limit=args.full_text_char_limit,
        semantic_search=not args.no_semantic_search,
        ground_results=not args.no_grounding,
        include_llm_log=args.include_llm_log,
        layout=not args.no_layout,
        hierarchy_labels=tuple(
            dict.fromkeys([*DEFAULT_HIERARCHY_LABELS, *args.hierarchy_label])
        ),
        protocol=PROTOCOL_LEGACY if args.legacy_protocol else PROTOCOL_MULTI_HOP,
        require_evidence=args.require_evidence,
        evidence_retries=args.evidence_retries,
        reasoning_effort=args.reasoning_effort,
        prompt_cache=not args.no_prompt_cache,
    )
    if args.all_extracts:
        failed = 0
        async with _source(args) as source:
            extract_ids = await source.list_extract_ids()
            if not extract_ids:
                raise ConfigurationError(
                    "--all-extracts needs a source that lists its extracts "
                    "(a --bundle with an 'extracts' section)."
                )
            for extract_id, directory in _extract_directories(extract_ids).items():
                result = await run_extraction(
                    source,
                    output_dir=args.output_dir / directory,
                    extract_id=extract_id,
                    config=config,
                    concurrency=args.concurrency,
                    resume=args.resume,
                    on_record=_progress,
                )
                _report_run(result)
                failed += result.failed_count
        return EXIT_FAILED_CELLS if args.strict and failed else EXIT_OK
    async with _source(args) as source:
        result = await run_extraction(
            source,
            output_dir=args.output_dir,
            fieldset_id=args.fieldset,
            selection=selection,
            extract_id=args.extract,
            config=config,
            concurrency=args.concurrency,
            resume=args.resume,
            on_record=_progress,
        )
    _report_run(result)
    if args.strict and result.failed_count:
        return EXIT_FAILED_CELLS
    return EXIT_OK


async def _describe(args: argparse.Namespace) -> int:
    async with _source(args) as source:
        fieldset = await source.get_fieldset(args.fieldset)
    runnable, skipped = plan_columns(fieldset)
    reasons = {column.id: reason.value for column, reason in skipped}
    print(f"{fieldset.name} ({fieldset.id})")
    for column in fieldset.columns:
        kind = describe_output_type(column)
        state = f"skip: {reasons[column.id]}" if column.id in reasons else "extract"
        print(f"  - {column.name} [{kind}] ({state})")
    print(f"{len(runnable)} extractable column(s)")
    return EXIT_OK


async def _eval(args: argparse.Namespace) -> int:
    given = [args.input_price, args.output_price]
    if any(price is not None for price in given) and None in given:
        raise ConfigurationError("--input-price and --output-price go together.")
    prices = (
        Prices(
            input=args.input_price,
            output=args.output_price,
            cache_read=args.cache_read_price,
            cache_write=args.cache_write_price,
        )
        if args.input_price is not None
        else None
    )
    gold = GoldFile.from_path(args.gold)
    report = score_run(
        gold,
        load_records(args.run_dir),
        evidence_source=args.evidence_source,
        prices=prices,
    )
    print(format_report(report))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report.to_json(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return EXIT_OK


async def _convert(args: argparse.Namespace) -> int:
    try:
        if args.format == "legalbench-rag":
            bundle, gold = convert_legalbench_rag(
                args.input,
                benchmark=args.benchmark,
                sample=args.sample,
                seed=args.seed,
                max_document_chars=args.max_document_chars,
            )
        else:
            bundle, gold = convert_docmath(args.input, sample=args.sample, seed=args.seed)
    except AdapterError as exc:
        raise ConfigurationError(str(exc)) from exc
    write_conversion(bundle, gold, args.bundle_out, args.gold_out)
    print(
        f"{gold['name']}: {len(gold['items'])} question(s) over "
        f"{len(bundle['documents'])} document(s)",
        file=sys.stderr,
    )
    print(args.bundle_out)
    print(args.gold_out)
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    # Titles and column names can hold characters a Windows console code page
    # cannot encode; escape them rather than crash mid-run.
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="backslashreplace")
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=(logging.WARNING, logging.INFO, logging.DEBUG)[min(args.verbose, 2)],
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    handler = {"run": _run, "fieldset": _describe, "eval": _eval, "convert": _convert}[
        args.command
    ]
    try:
        return asyncio.run(handler(args))
    except (ConfigurationError, SourceError, ValueError) as exc:
        print(f"{TOOL_NAME}: error: {exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
