"""Run every extract of a benchmark bundle against a live model, with a spend cap.

Each extract of the bundle (one document and its questions) is written to
its own directory under ``--output-dir``, which ``tabula-razer eval
--run-dir`` then scores as a whole. The run stops once the estimated spend
reaches ``--max-cost``; finished cells stay on disk and a rerun resumes
them.

The provider key must already be in the environment; this script does not
read ``.env``. For example::

    ANTHROPIC_API_KEY="$(sed -n 's/^ANTHROPIC_API_KEY=//p' .env)" \\
        python benchmarks/run_live.py --bundle benchmarks/multihop/bundle.json \\
        --output-dir benchmarks/runs/multihop-after --max-cost 3

Only arguments of ``run_extraction`` and ``EngineConfig`` are used, so the
same script drives any version of the package. ``--compat-profile`` builds
the Anthropic model with a profile that neither forces a tool choice nor
sends sampling settings; releases up to 0.1.0b2 need it to reach the
Claude 5 models at all.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from oc_extract import BundleSource, EngineConfig, run_extraction
from oc_extract.models import ExtractionRecord

REPO = Path(__file__).resolve().parent.parent
#: Dollars per million tokens (Claude Sonnet 5.5 list prices).
DEFAULT_PRICES = {"input": 2.0, "output": 10.0, "cache_read": 0.10, "cache_write": 2.50}


class BudgetExceeded(RuntimeError):
    pass


def record_cost(usage: dict[str, Any], prices: dict[str, float]) -> float:
    cache_read = int(usage.get("cache_read_tokens") or 0)
    cache_write = int(usage.get("cache_write_tokens") or 0)
    plain = max(int(usage.get("input_tokens") or 0) - cache_read - cache_write, 0)
    return (
        plain * prices["input"]
        + cache_read * prices["cache_read"]
        + cache_write * prices["cache_write"]
        + int(usage.get("output_tokens") or 0) * prices["output"]
    ) / 1_000_000


def spent_so_far(output_dir: Path, prices: dict[str, float]) -> float:
    """Cost of every record line under ``output_dir``, retried cells included."""
    total = 0.0
    for path in output_dir.rglob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                total += record_cost(json.loads(line).get("usage") or {}, prices)
            except ValueError:
                continue
    return total


def compat_model(spec: str) -> Any:
    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.profiles.anthropic import anthropic_model_profile

    name = spec.split(":", 1)[1] if spec.startswith("anthropic:") else spec
    base = anthropic_model_profile(name)
    if isinstance(base, dict):
        forced = (
            "supports_forced_tool_choice"
            if "supports_forced_tool_choice" in base
            else "anthropic_supports_forced_tool_choice"
        )
        profile = {**base, forced: False, "anthropic_disallows_sampling_settings": True}
    else:
        profile = dataclasses.replace(
            base,
            anthropic_supports_forced_tool_choice=False,
            anthropic_disallows_sampling_settings=True,
        )
    return AnthropicModel(name, profile=profile)


def git_state() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=REPO, capture_output=True, text=True, check=False
        ).stdout.strip()

    return {
        "commit": git("rev-parse", "HEAD"),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "modified_package_files": [
            line for line in git("status", "--porcelain", "--", "src").splitlines() if line
        ],
    }


def parse_overrides(pairs: list[str]) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for pair in pairs:
        key, _, raw = pair.partition("=")
        try:
            overrides[key] = json.loads(raw)
        except ValueError:
            overrides[key] = raw
    return overrides


async def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="anthropic:claude-sonnet-5-5")
    parser.add_argument("--compat-profile", action="store_true")
    parser.add_argument("--max-cost", type=float, required=True, help="Dollars")
    parser.add_argument("--concurrency", type=int, default=4, help="Cells per extract")
    parser.add_argument("--parallel-extracts", type=int, default=4)
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="EngineConfig field override (value parsed as JSON when possible)",
    )
    for name, default in DEFAULT_PRICES.items():
        parser.add_argument(f"--{name.replace('_', '-')}-price", type=float, default=default)
    args = parser.parse_args(argv)

    prices = {name: getattr(args, f"{name}_price") for name in DEFAULT_PRICES}
    bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
    extract_ids = [extract["id"] for extract in bundle.get("extracts", [])]
    overrides = parse_overrides(args.set)
    model: Any = compat_model(args.model) if args.compat_profile else args.model
    config = EngineConfig(model=model, **overrides)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    started = datetime.now(timezone.utc)
    spent = spent_so_far(args.output_dir, prices)
    stopped = False
    counts: dict[str, int] = {}

    def on_record(record: ExtractionRecord) -> None:
        nonlocal spent
        spent += record_cost(record.usage.model_dump(), prices)
        counts[record.status.value] = counts.get(record.status.value, 0) + 1
        detail = f" ({record.failure_mode})" if record.failure_mode else ""
        print(
            f"${spent:6.2f} {record.status.value:<9} {record.column_name[:50]}{detail}",
            file=sys.stderr,
            flush=True,
        )
        if spent >= args.max_cost:
            raise BudgetExceeded(f"estimated spend ${spent:.2f} reached the cap")

    semaphore = asyncio.Semaphore(args.parallel_extracts)

    async def run_one(extract_id: str) -> None:
        nonlocal stopped
        async with semaphore:
            if stopped:
                return
            target = args.output_dir / extract_id
            try:
                await run_extraction(
                    BundleSource.from_path(args.bundle),
                    extract_id=extract_id,
                    output_dir=target,
                    config=config,
                    concurrency=args.concurrency,
                    resume=(target / "manifest.json").exists(),
                    on_record=on_record,
                )
            except BudgetExceeded as exc:
                stopped = True
                print(f"Stopping: {exc}", file=sys.stderr)

    await asyncio.gather(*(run_one(extract_id) for extract_id in extract_ids))

    meta = {
        "bundle": str(args.bundle),
        "model": args.model,
        "compat_profile": args.compat_profile,
        "engine_config_overrides": overrides,
        "concurrency": args.concurrency,
        "extracts": len(extract_ids),
        "records_this_invocation": counts,
        "estimated_cost_total": round(spent, 4),
        "prices_per_million_tokens": prices,
        "stopped_at_cost_cap": stopped,
        "started_at": started.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "git": git_state(),
    }
    (args.output_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    return 2 if stopped else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
