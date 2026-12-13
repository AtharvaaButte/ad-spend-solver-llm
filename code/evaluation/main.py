"""End-to-end evaluator and token/cost usage report generator.

Evaluates agent outputs and traces across three pillars:
1. Evidence: cutoff (``as_of``) compliance, valid ``source_id`` citations, scope/brief retrieval.
2. Reasoning: metric math, guardrail/pending handling, creative citations, A/B test & cost/timing checks.
3. Decision: objective alignment, eligibility, caps/capacities, secondary limits, and budget reconciliation.

Writes ``code/evaluation/evaluation.md`` (one verdict per case) and
``code/evaluation/usage_report.md`` (per-model and total token/cost report).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

_EVAL_DIR = Path(__file__).resolve().parent
_CODE_DIR = _EVAL_DIR.parent
_REPO_ROOT = _CODE_DIR.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from agent import _compute_indivisible_projection, valid_source_ids
from data_loader import CaseEvidence, load_all_case_evidence, resolve_dataset_dir
from metrics_engine import CaseMetricsSummary, evaluate_case_metrics
from output_validator import FileValidationResult, validate_output_csv_file, validate_output_row

VerdictStatus = Literal["PASS", "WARN", "FAIL"]

# Estimated USD pricing per 1M tokens (input, output) for cost reporting.
# Update here if model pricing changes; cached calls cost $0.00.
ESTIMATED_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini:gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini:gemini-3-flash-preview": (0.30, 2.50),
    "gemini:gemini-2.5-flash": (0.15, 0.60),
    "groq:openai/gpt-oss-120b": (0.15, 0.75),
    "groq:openai/gpt-oss-20b": (0.075, 0.30),
    "groq:qwen/qwen3.8-27b": (0.20, 0.60),
    "openrouter:google/gemini-4-neon": (0.15, 0.60),
    "openai:gpt-4o-mini": (0.15, 0.60),
    "anthropic:claude-3-5-sonnet-latest": (3.00, 15.00),
}

_TEST_PRICE_RE = re.compile(
    r"(?:\$\d+(?:\.\d+)?\s*(?:of\s+media\s+)?(?:per|for\s+each)\s+arm|\$25-per-arm|test\s+(?:cost|fee|budget)\s+of\s+\$\d+)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CaseEvalVerdict:
    case_id: str
    verdict: VerdictStatus
    evidence_ok: bool
    reasoning_ok: bool
    decision_ok: bool
    mode: str
    steps_summary: str
    reason: str
    warnings: tuple[str, ...]


def _check_metrics_accuracy(
    dm_list: list[dict[str, Any]],
    ev: CaseEvidence,
    summary: CaseMetricsSummary,
) -> list[str]:
    errors: list[str] = []
    cand_map = {(c.scope_id, c.ad_id): c for c in summary.candidates}
    for idx, dm in enumerate(dm_list):
        ad_id = dm.get("ad_variant_id")
        scope_id = dm.get("scope", {}).get("scope_id") if isinstance(dm.get("scope"), dict) else None
        if not isinstance(ad_id, str) or not isinstance(scope_id, str):
            continue
        cand = cand_map.get((scope_id, ad_id))
        if cand is None:
            errors.append(f"decision_metrics[{idx}] references unknown ({scope_id}, {ad_id}).")
            continue

        p = dm.get("primary", {})
        s = dm.get("secondary", {})
        if p.get("status") == "projected":
            proj = _compute_indivisible_projection(cand, ev)
            if proj is None or abs(float(p.get("value", 0)) - float(proj["projected_net_value_usd"])) > 0.05:
                errors.append(f"decision_metrics[{idx}] projected value mismatch for ({scope_id}, {ad_id}).")
        else:
            if p.get("status") != cand.primary.status:
                errors.append(
                    f"decision_metrics[{idx}] primary status {p.get('status')!r} != {cand.primary.status!r}."
                )
            elif cand.primary.value is not None and p.get("value") is not None:
                if abs(float(p["value"]) - float(cand.primary.value)) > 0.02:
                    errors.append(
                        f"decision_metrics[{idx}] primary value {p['value']} != {cand.primary.value}."
                    )

        if s.get("status") != cand.secondary.status:
            errors.append(
                f"decision_metrics[{idx}] secondary status {s.get('status')!r} != {cand.secondary.status!r}."
            )
        elif cand.secondary.value is not None and s.get("value") is not None:
            if abs(float(s["value"]) - float(cand.secondary.value)) > 0.02:
                errors.append(
                    f"decision_metrics[{idx}] secondary value {s['value']} != {cand.secondary.value}."
                )
        if s.get("meets_limit") != cand.secondary.meets_limit:
            errors.append(
                f"decision_metrics[{idx}] meets_limit {s.get('meets_limit')!r} != {cand.secondary.meets_limit!r}."
            )
    return errors


def evaluate_case_record(
    row: dict[str, str],
    ev: CaseEvidence,
    trace_obj: dict[str, Any] | None,
) -> CaseEvalVerdict:
    """Evaluate one generated CSV row and its trace across Evidence, Reasoning, Decision."""
    summary = evaluate_case_metrics(ev)
    row_val = validate_output_row(row, ev, summary)

    evidence_errors: list[str] = []
    reasoning_errors: list[str] = []
    decision_errors: list[str] = []
    soft_warnings: list[str] = list(row_val.warnings)

    for err in row_val.errors:
        if "evidence_refs_json" in err or "source_id" in err:
            evidence_errors.append(err)
        elif "allocations_json" in err or "Scope " in err or "Budget reconciliation" in err or "unallocated_budget_usd" in err:
            decision_errors.append(err)
        else:
            reasoning_errors.append(err)

    # Parse JSON columns safely
    try:
        allocs = json.loads(row.get("allocations_json", "[]"))
        dm_list = json.loads(row.get("decision_metrics_json", "[]"))
        crecs = json.loads(row.get("creative_recommendations_json", "[]"))
        comps = json.loads(row.get("comparisons_json", "[]"))
        refs = json.loads(row.get("evidence_refs_json", "[]"))
        unalloc = float(row.get("unallocated_budget_usd", "0"))
    except (json.JSONDecodeError, ValueError) as exc:
        return CaseEvalVerdict(
            case_id=ev.request.case_id,
            verdict="FAIL",
            evidence_ok=False,
            reasoning_ok=False,
            decision_ok=False,
            mode=trace_obj.get("mode", "unknown") if trace_obj else "no_trace",
            steps_summary="none",
            reason=f"Malformed CSV row values: {exc}",
            warnings=tuple(soft_warnings),
        )

    # 1. Evidence checks: cutoff compliance & required IDs
    allowed_ids = valid_source_ids(ev)
    if not refs:
        evidence_errors.append("Missing evidence_refs_json entries.")
    for ref in refs:
        if isinstance(ref, dict) and ref.get("source_id") not in allowed_ids:
            evidence_errors.append(f"Invalid/post-cutoff source_id={ref.get('source_id')!r}.")

    # Check that eligible scope deliveries are represented in decision_metrics_json
    dm_pairs = {
        (d.get("scope", {}).get("scope_id"), d.get("ad_variant_id"))
        for d in dm_list
        if isinstance(d, dict) and isinstance(d.get("scope"), dict)
    }
    eligible_scope_ids = {s.scope_id for s in ev.eligible_scopes}
    expected_pairs = {(c.scope_id, c.ad_id) for c in summary.candidates if c.scope_id in eligible_scope_ids}
    if not expected_pairs:
        expected_pairs = {(c.scope_id, c.ad_id) for c in summary.candidates}
    missing_dm = sorted(expected_pairs - dm_pairs)
    if missing_dm:
        evidence_errors.append(f"decision_metrics_json missing candidate(s): {missing_dm[:3]}.")

    # 2. Reasoning checks: metric math, AB test coverage, test cost/budget check
    reasoning_errors.extend(_check_metrics_accuracy(dm_list, ev, summary))

    analyzed_ids = {c.get("comparison_id") for c in comps if isinstance(c, dict) and c.get("status") == "analyzed"}
    for test in ev.ab_tests:
        if test.comparison_id not in analyzed_ids:
            reasoning_errors.append(f"Completed A/B test {test.comparison_id} not analyzed in comparisons_json.")

    if _TEST_PRICE_RE.search(ev.request.question):
        proposed_tests = [c for c in comps if isinstance(c, dict) and c.get("status") == "proposed"]
        if not proposed_tests:
            soft_warnings.append("Request specifies test pricing, but no proposed test object was emitted.")
        else:
            for pt in proposed_tests:
                if "estimated_cost_usd" not in pt or "fits_budget" not in pt:
                    soft_warnings.append("Proposed test omitted estimated_cost_usd or fits_budget despite priced prompt.")
                elif "available_for_test_usd" in pt and abs(float(pt["available_for_test_usd"]) - unalloc) > 0.05:
                    reasoning_errors.append(
                        f"Proposed test available_for_test_usd ({pt['available_for_test_usd']}) != unallocated_budget_usd ({unalloc})."
                    )

    if any(d.video_segments for d in ev.deliveries) and not crecs:
        soft_warnings.append("Case includes video_segment_metrics, but creative_recommendations_json is empty.")

    # 3. Decision checks: deployability & remaining_capacity
    eligible_map = {(c.scope_id, c.ad_id): c for c in summary.eligible_candidates}
    for a in allocs:
        if not isinstance(a, dict) or not isinstance(a.get("scope"), dict):
            continue
        sid = a["scope"].get("scope_id")
        aid = a.get("ad_variant_id")
        cand = eligible_map.get((sid, aid))
        if cand and cand.cap_analysis.remaining_capacity is not None and cand.cap_analysis.remaining_capacity <= 0:
            decision_errors.append(f"Funded ({sid}, {aid}) with remaining_capacity <= 0.")

    if trace_obj:
        mode = str(trace_obj.get("mode", "unknown"))
        steps = trace_obj.get("steps", [])
        steps_summary = ", ".join(f"{s.get('step')}:{s.get('status')}" for s in steps if isinstance(s, dict))
        if mode == "deterministic_fallback":
            soft_warnings.append("Executed in deterministic_fallback mode without live LLM synthesis.")
        for w in trace_obj.get("warnings", []):
            soft_warnings.append(str(w))
    else:
        mode = "no_trace"
        steps_summary = "no_trace"

    ev_ok = len(evidence_errors) == 0
    rs_ok = len(reasoning_errors) == 0
    dc_ok = len(decision_errors) == 0

    if not (ev_ok and rs_ok and dc_ok):
        verdict: VerdictStatus = "FAIL"
        all_errs = evidence_errors + reasoning_errors + decision_errors
        reason = "; ".join(all_errs[:3])
    elif soft_warnings:
        verdict = "WARN"
        reason = "; ".join(dict.fromkeys(soft_warnings))[:240]
    else:
        verdict = "PASS"
        reason = "All evidence cutoff, metric/comparison reasoning, and eligibility/cap/budget checks passed."

    return CaseEvalVerdict(
        case_id=ev.request.case_id,
        verdict=verdict,
        evidence_ok=ev_ok,
        reasoning_ok=rs_ok,
        decision_ok=dc_ok,
        mode=mode,
        steps_summary=steps_summary,
        reason=reason,
        warnings=tuple(dict.fromkeys(soft_warnings)),
    )


def write_evaluation_markdown(
    eval_path: Path,
    file_val: FileValidationResult,
    verdicts: list[CaseEvalVerdict],
    *,
    is_sample: bool,
) -> None:
    """Write evaluation/evaluation.md with aggregate stats and one verdict per case_id."""
    pass_cnt = sum(1 for v in verdicts if v.verdict == "PASS")
    warn_cnt = sum(1 for v in verdicts if v.verdict == "WARN")
    fail_cnt = sum(1 for v in verdicts if v.verdict == "FAIL")
    ev_cnt = sum(1 for v in verdicts if v.evidence_ok)
    rs_cnt = sum(1 for v in verdicts if v.reasoning_ok)
    dc_cnt = sum(1 for v in verdicts if v.decision_ok)
    total = len(verdicts)

    lines: list[str] = [
        "# Campaign Planner Evaluation Report",
        "",
        f"- **Dataset Scope:** {'Sample (37 requests)' if is_sample else 'Scored Full Run (500 requests)'}",
        f"- **Evaluated CSV:** `{file_val.csv_path}`",
        f"- **Output Contract Check:** `passed={file_val.passed}` (rows={file_val.row_count}, file_errors={len(file_val.file_errors)})",
        f"- **Verdicts:** **PASS: {pass_cnt}** | **WARN: {warn_cnt}** | **FAIL: {fail_cnt}** (Total: {total})",
        "",
        "## Pillar Pass Rates",
        "",
        "| Pillar | Passed | Total |",
        "| --- | ---: | ---: |",
        f"| Evidence (`as_of` cutoff, valid `source_id`, scope/report coverage) | {ev_cnt} | {total} |",
        f"| Reasoning (metric math, pending/limit status, A/B & creative checks) | {rs_cnt} | {total} |",
        f"| Decision (eligibility, active caps, secondary limit, budget reconciliation) | {dc_cnt} | {total} |",
        "",
    ]

    if file_val.file_errors:
        lines.append("## File-Level Errors")
        lines.append("")
        for err in file_val.file_errors:
            lines.append(f"- {err}")
        lines.append("")

    lines.extend(
        [
            "## Per-Case Verdicts",
            "",
            "| `case_id` | Verdict | Evidence | Reasoning | Decision | Mode | Relevant Steps & Reason |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )

    for v in verdicts:
        ev_str = "PASS" if v.evidence_ok else "FAIL"
        rs_str = "PASS" if v.reasoning_ok else "FAIL"
        dc_str = "PASS" if v.decision_ok else "FAIL"
        safe_reason = v.reason.replace("|", "/").replace("\n", " ")
        safe_steps = v.steps_summary.replace("|", "/")
        lines.append(
            f"| `{v.case_id}` | **{v.verdict}** | {ev_str} | {rs_str} | {dc_str} | `{v.mode}` | {safe_reason} (steps: {safe_steps}) |"
        )

    eval_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = eval_path.with_suffix(".md.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")
    os.replace(tmp_path, eval_path)


def write_usage_report_markdown(
    usage_out_path: Path,
    usage_json_path: Path,
    num_cases: int,
    *,
    is_sample: bool,
) -> None:
    """Write evaluation/usage_report.md with per-model and total token & cost metrics."""
    if usage_json_path.is_file():
        usage_data = json.loads(usage_json_path.read_text(encoding="utf-8"))
        calls = usage_data.get("calls", [])
    else:
        calls = []

    by_model: dict[str, dict[str, Any]] = {}
    for c in calls:
        provider = str(c.get("provider", "unknown"))
        model = str(c.get("model", "unknown"))
        key = f"{provider}:{model}"
        bucket = by_model.setdefault(
            key,
            {
                "provider": provider,
                "model": model,
                "calls": 0,
                "ok_calls": 0,
                "cached_calls": 0,
                "failed_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
            },
        )
        bucket["calls"] += 1
        if c.get("cached"):
            bucket["cached_calls"] += 1
        if c.get("status", "ok") == "ok":
            bucket["ok_calls"] += 1
        else:
            bucket["failed_calls"] += 1
        bucket["input_tokens"] += int(c.get("input_tokens", 0))
        bucket["output_tokens"] += int(c.get("output_tokens", 0))

    total_calls = sum(b["calls"] for b in by_model.values())
    total_ok = sum(b["ok_calls"] for b in by_model.values())
    total_cached = sum(b["cached_calls"] for b in by_model.values())
    total_failed = sum(b["failed_calls"] for b in by_model.values())
    total_in = sum(b["input_tokens"] for b in by_model.values())
    total_out = sum(b["output_tokens"] for b in by_model.values())
    total_tokens = total_in + total_out

    total_cost = 0.0
    for key, b in by_model.items():
        if b["provider"] == "cache":
            cost = 0.0
        else:
            in_rate, out_rate = ESTIMATED_PRICING_PER_1M.get(key, (0.15, 0.60))
            cost = (b["input_tokens"] / 1_000_000.0) * in_rate + (b["output_tokens"] / 1_000_000.0) * out_rate
        b["est_cost_usd"] = cost
        total_cost += cost

    avg_tokens_per_req = (total_tokens / num_cases) if num_cases > 0 else 0.0
    avg_cost_per_req = (total_cost / num_cases) if num_cases > 0 else 0.0

    lines: list[str] = [
        "# Token Usage and Cost Report",
        "",
        f"- **Run Scope:** {'Sample Verification (37 requests)' if is_sample else 'Scored Full Run (500 requests)'}",
        f"- **Requests Evaluated:** {num_cases}",
        f"- **Usage Source:** `{usage_json_path}`",
        "",
        "## Overall Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Total Model Call Records (incl. retries & cache hits) | {total_calls} |",
        f"| Successful Calls (`status=ok`) | {total_ok} |",
        f"| Cached Media Hits | {total_cached} |",
        f"| Retried / Failed Attempts | {total_failed} |",
        f"| Total Input Tokens | {total_in:,} |",
        f"| Total Output Tokens | {total_out:,} |",
        f"| Total Tokens | {total_tokens:,} |",
        f"| Average Tokens per Request | {avg_tokens_per_req:,.2f} |",
        f"| Estimated Total Cost (USD) | ${total_cost:.6f} |",
        f"| Estimated Cost per Request (USD) | ${avg_cost_per_req:.6f} |",
        "",
        "## Per-Provider & Model Breakdown",
        "",
        "| Provider | Model | Calls | OK | Cached | Failed/Retried | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    if not by_model:
        lines.append("| none | deterministic_offline | 0 | 0 | 0 | 0 | 0 | 0 | 0 | $0.000000 |")
    else:
        for key in sorted(by_model.keys()):
            b = by_model[key]
            tot = b["input_tokens"] + b["output_tokens"]
            lines.append(
                f"| `{b['provider']}` | `{b['model']}` | {b['calls']} | {b['ok_calls']} | "
                f"{b['cached_calls']} | {b['failed_calls']} | {b['input_tokens']:,} | "
                f"{b['output_tokens']:,} | {tot:,} | ${b['est_cost_usd']:.6f} |"
            )

    lines.extend(
        [
            "",
            "## Pricing Assumptions",
            "",
            "- Estimated USD costs are computed from `ESTIMATED_PRICING_PER_1M` in `code/evaluation/main.py` (cache hits billed at `$0.00`).",
            "- No API keys, credentials, or sensitive configuration values are logged or included in this report.",
        ]
    )

    usage_out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = usage_out_path.with_suffix(".md.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")
    os.replace(tmp_path, usage_out_path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate agent outputs and generate evaluation reports.")
    parser.add_argument("--sample", action="store_true", help="Evaluate sample_marketing_requests.csv (37 cases).")
    parser.add_argument("--csv", type=str, default=None, help="Generated CSV file to evaluate.")
    parser.add_argument("--traces", type=str, default=None, help="Agent traces JSONL path.")
    parser.add_argument("--usage", type=str, default=None, help="Token usage JSON path.")
    parser.add_argument("--dataset-dir", type=str, default=None, help="Optional dataset directory override.")
    parser.add_argument("--eval-out", type=str, default=None, help="Output markdown path for evaluation.md.")
    parser.add_argument("--usage-out", type=str, default=None, help="Output markdown path for usage_report.md.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    dataset_dir = resolve_dataset_dir(args.dataset_dir)
    evidences = load_all_case_evidence(sample=args.sample, dataset_dir=dataset_dir)

    csv_path = (
        Path(args.csv).resolve()
        if args.csv
        else (
            (_CODE_DIR / ".cache" / "sample_run_output.csv").resolve()
            if args.sample
            else (_REPO_ROOT / "output.csv").resolve()
        )
    )
    traces_path = (
        Path(args.traces).resolve()
        if args.traces
        else (
            (_CODE_DIR / ".cache" / "sample_traces.jsonl").resolve()
            if args.sample
            else (_CODE_DIR / "traces" / "scored_traces.jsonl").resolve()
        )
    )
    usage_json_path = (
        Path(args.usage).resolve()
        if args.usage
        else (
            (_CODE_DIR / ".cache" / "sample_usage.json").resolve()
            if args.sample
            else (_CODE_DIR / "traces" / "scored_usage.json").resolve()
        )
    )
    eval_out = Path(args.eval_out).resolve() if args.eval_out else (_EVAL_DIR / "evaluation.md").resolve()
    usage_out = Path(args.usage_out).resolve() if args.usage_out else (_EVAL_DIR / "usage_report.md").resolve()

    file_val = validate_output_csv_file(csv_path, evidences)

    rows_by_case: dict[str, dict[str, str]] = {}
    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            for r in csv.DictReader(handle):
                rows_by_case[(r.get("case_id") or "").strip()] = r

    traces_by_case: dict[str, dict[str, Any]] = {}
    if traces_path.is_file():
        for raw_ln in traces_path.read_text(encoding="utf-8").splitlines():
            if not raw_ln.strip():
                continue
            try:
                t_obj = json.loads(raw_ln)
                traces_by_case[str(t_obj.get("case_id", ""))] = t_obj
            except json.JSONDecodeError:
                continue

    verdicts: list[CaseEvalVerdict] = []
    for ev in evidences:
        cid = ev.request.case_id
        row = rows_by_case.get(cid)
        if row is None:
            verdicts.append(
                CaseEvalVerdict(
                    case_id=cid,
                    verdict="FAIL",
                    evidence_ok=False,
                    reasoning_ok=False,
                    decision_ok=False,
                    mode="missing",
                    steps_summary="missing",
                    reason=f"Missing row for {cid} in {csv_path}.",
                    warnings=(),
                )
            )
            continue
        verdicts.append(evaluate_case_record(row, ev, traces_by_case.get(cid)))

    write_evaluation_markdown(eval_out, file_val, verdicts, is_sample=args.sample)
    write_usage_report_markdown(usage_out, usage_json_path, len(evidences), is_sample=args.sample)

    pass_cnt = sum(1 for v in verdicts if v.verdict == "PASS")
    warn_cnt = sum(1 for v in verdicts if v.verdict == "WARN")
    fail_cnt = sum(1 for v in verdicts if v.verdict == "FAIL")
    print(
        f"Evaluation complete ({len(verdicts)} cases): PASS={pass_cnt}, WARN={warn_cnt}, FAIL={fail_cnt}. "
        f"Wrote {eval_out} and {usage_out}."
    )
    return 0 if (file_val.passed and fail_cnt == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
