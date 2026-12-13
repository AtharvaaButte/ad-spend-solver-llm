"""CLI entry point for generating and validating campaign allocation CSVs.

Runs the full pipeline:
``data_loader.load_all_case_evidence`` -> ``metrics_engine`` ->
``media_inspector`` -> ``agent.CampaignPlannerAgent`` -> ``output_validator``.

Supports ``--sample`` mode (37 sample cases) and default full mode (500 scored
cases writing ``output.csv`` at the repository root), with incremental JSONL
checkpointing/resume and strict contract validation.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

_CODE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _CODE_DIR.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from agent import AgentPlanResult, CampaignPlannerAgent, UsageTracker
from data_loader import load_all_case_evidence, resolve_dataset_dir
from media_inspector import MediaInspector
from output_validator import EXPECTED_CSV_HEADER, validate_output_csv_file, validate_output_row


def _assert_safe_output_path(out_path: Path, dataset_dir: Path) -> None:
    resolved_out = out_path.resolve()
    resolved_ds = dataset_dir.resolve()
    try:
        resolved_out.relative_to(resolved_ds)
    except ValueError:
        return
    raise ValueError(f"Refusing to write output inside dataset/: {resolved_out}")


def _write_csv_atomic(out_path: Path, rows: list[dict[str, str]]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=EXPECTED_CSV_HEADER,
            lineterminator="\n",
            extrasaction="raise",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    os.replace(tmp_path, out_path)


def _write_traces_and_usage(
    plans: list[AgentPlanResult],
    tracker: UsageTracker,
    traces_path: Path,
    usage_path: Path,
) -> None:
    traces_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_tr = traces_path.with_suffix(".jsonl.tmp")
    with tmp_tr.open("w", encoding="utf-8", newline="\n") as handle:
        for plan in plans:
            obj = {
                "case_id": plan.case_id,
                "mode": plan.trace.mode,
                "prompt_version": plan.trace.prompt_version,
                "providers_attempted": list(plan.trace.providers_attempted),
                "verification_repairs": list(plan.trace.verification_repairs),
                "warnings": list(plan.trace.warnings),
                "steps": [asdict(s) for s in plan.trace.steps],
            }
            handle.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(tmp_tr, traces_path)

    usage_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_us = usage_path.with_suffix(".json.tmp")
    calls_out = [asdict(c) for c in tracker.calls]
    summary_by_provider: dict[str, dict[str, int]] = {}
    for c in tracker.calls:
        bucket = summary_by_provider.setdefault(
            f"{c.provider}:{c.model}",
            {"calls": 0, "ok_calls": 0, "cached_calls": 0, "input_tokens": 0, "output_tokens": 0},
        )
        bucket["calls"] += 1
        if c.status == "ok":
            bucket["ok_calls"] += 1
        if c.cached:
            bucket["cached_calls"] += 1
        bucket["input_tokens"] += c.input_tokens
        bucket["output_tokens"] += c.output_tokens

    with tmp_us.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(
            json.dumps(
                {
                    "case_count": len(plans),
                    "total_call_records": len(calls_out),
                    "summary_by_provider_model": summary_by_provider,
                    "calls": calls_out,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n"
        )
    os.replace(tmp_us, usage_path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run HackerRank Orchestrate campaign planner.")
    parser.add_argument("--sample", action="store_true", help="Run on dataset/sample_marketing_requests.csv (37 cases).")
    parser.add_argument("--output", type=str, default=None, help="Output CSV path.")
    parser.add_argument("--dataset-dir", type=str, default=None, help="Optional dataset directory override.")
    parser.add_argument("--offline", action="store_true", help="Force offline deterministic fallback mode.")
    parser.add_argument("--provider", type=str, default=None, help="Preferred LLM provider (auto, gemini, groq, openrouter, ...).")
    parser.add_argument("--model", type=str, default=None, help="Optional model override for preferred provider.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint JSONL path.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore prior checkpoint entries and run fresh.")
    parser.add_argument("--delay-sec", type=float, default=None, help="Optional delay in seconds between live LLM cases.")
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of cases to process.")
    parser.add_argument("--traces-out", type=str, default=None, help="Optional JSONL path for agent traces.")
    parser.add_argument("--usage-out", type=str, default=None, help="Optional JSON path for token usage records.")
    parser.add_argument("--validate-only", type=str, default=None, help="Validate an existing CSV file without running the agent.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    dataset_dir = resolve_dataset_dir(args.dataset_dir)
    evidences = load_all_case_evidence(sample=args.sample, dataset_dir=dataset_dir)
    if args.limit is not None:
        evidences = evidences[: args.limit]

    if args.validate_only:
        val_res = validate_output_csv_file(args.validate_only, evidences)
        print(
            f"Validation of {val_res.csv_path}: passed={val_res.passed}, "
            f"rows={val_res.row_count}, file_errors={len(val_res.file_errors)}, "
            f"failed_rows={len(val_res.failed_rows)}"
        )
        for err in val_res.file_errors:
            print(f"  FILE ERROR: {err}")
        for rr in val_res.failed_rows[:10]:
            print(f"  ROW ERROR {rr.case_id}: {rr.errors}")
        return 0 if val_res.passed else 1

    if args.output:
        out_path = Path(args.output).resolve()
    elif args.sample:
        out_path = (_REPO_ROOT / "sample_run_output.csv").resolve()
    else:
        out_path = (_REPO_ROOT / "output.csv").resolve()

    _assert_safe_output_path(out_path, dataset_dir)

    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint).resolve()
    else:
        ckpt_name = "sample_checkpoints.jsonl" if args.sample else "full_checkpoints.jsonl"
        checkpoint_path = (_CODE_DIR / ".cache" / ckpt_name).resolve()

    traces_path = (
        Path(args.traces_out).resolve()
        if args.traces_out
        else (
            (_CODE_DIR / ".cache" / "sample_traces.jsonl").resolve()
            if args.sample
            else (_CODE_DIR / "traces" / "scored_traces.jsonl").resolve()
        )
    )
    usage_path = (
        Path(args.usage_out).resolve()
        if args.usage_out
        else (
            (_CODE_DIR / ".cache" / "sample_usage.json").resolve()
            if args.sample
            else (_CODE_DIR / "traces" / "scored_usage.json").resolve()
        )
    )

    offline_mode = True if args.offline else None
    tracker = UsageTracker()
    inspector = MediaInspector(offline_mode=offline_mode, provider=args.provider)
    agent = CampaignPlannerAgent(
        media_inspector=inspector,
        usage_tracker=tracker,
        provider=args.provider,
        model=args.model,
        offline_mode=offline_mode,
        delay_sec=args.delay_sec,
    )

    ev_by_id = {e.request.case_id: e for e in evidences}
    resumed_count = 0
    fresh_count = 0

    def _on_case(plan: AgentPlanResult, resumed: bool) -> None:
        nonlocal resumed_count, fresh_count
        if resumed:
            resumed_count += 1
        else:
            fresh_count += 1
        row_val = validate_output_row(plan.to_csv_row(), ev_by_id[plan.case_id])
        if not row_val.passed:
            print(f"WARNING [{plan.case_id}] validation errors: {row_val.errors}", file=sys.stderr)

    plans = agent.run_batch(
        evidences,
        checkpoint_path=checkpoint_path,
        resume=not args.no_resume,
        on_case_complete=_on_case,
    )

    rows = [p.to_csv_row() for p in plans]
    _write_csv_atomic(out_path, rows)
    _write_traces_and_usage(plans, tracker, traces_path, usage_path)

    file_val = validate_output_csv_file(out_path, evidences)
    print(
        f"Wrote {len(rows)} rows to {out_path} "
        f"(fresh={fresh_count}, resumed={resumed_count}, passed={file_val.passed}, "
        f"file_errors={len(file_val.file_errors)}, failed_rows={len(file_val.failed_rows)})."
    )
    if not file_val.passed:
        for err in file_val.file_errors:
            print(f"  FILE ERROR: {err}", file=sys.stderr)
        for rr in file_val.failed_rows[:10]:
            print(f"  ROW ERROR {rr.case_id}: {rr.errors}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
