"""Campaign planner agent combining deterministic guardrails with LLM reasoning.

Consumes ``CaseEvidence`` (from ``data_loader.py``), ``CaseMetricsSummary``
(from ``metrics_engine.py``), and selective ``MediaInspectionResult`` summaries
(from ``media_inspector.py``). Delegates all metric math, cutoff filtering,
eligibility checks, spend caps, and budget reconciliation deterministically,
while using an LLM (when configured via environment variables) for nuanced
question interpretation, creative recommendations, A/B synthesis, and rationale.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv

from data_loader import CaseEvidence
from llm_client import (
    ProviderConfig,
    call_anthropic_messages,
    call_gemini_generate_content,
    call_openai_compatible_chat,
    invoke_json_with_fallback,
    resolve_provider_chain,
)
from media_inspector import (
    MediaInspectionResult,
    MediaInspector,
    MediaNeedAssessment,
    MediaUsageRecord,
)
from metrics_engine import (
    CandidateEvaluation,
    CaseMetricsSummary,
    evaluate_case_metrics,
)

load_dotenv()

AGENT_PROMPT_VERSION = "agent_v1.0"
AGENT_REPAIR_PROMPT_VERSION = "repair_v1.0"

AGENT_SYSTEM_PROMPT = """You are a senior performance marketing strategist writing structured budget-review plans.
Follow these strict rules:
1. NEVER invent numbers, IDs, dates, or creative details. Use ONLY the provided deterministic metrics, limits, A/B tests, video segments, media inspection outputs, and request/brief text.
2. NEVER fund an ineligible scope, a peer ad (ad_source='peer'), a candidate whose secondary limit failed (meets_limit=false), or a candidate whose primary/secondary metric is pending or unavailable at as_of.
3. Respect every scope max_spend_usd, active ad_limits.max_spend_usd, remaining_capacity, and total budget_usd. Exclude scheduled future ad_limits (effective_on > as_of) from today's spend.
4. For completed A/B tests (status='analyzed'), use exact keys:
   {"status":"analyzed","comparison_id":"ab-test_XX","arms":["arm_01","arm_02"],"varied":["..."],"held_fixed":["..."],"finding":"..."}.
   Never credit a single element if multiple elements changed (confounded test).
5. For proposed tests (status='proposed'), use exact keys:
   {"status":"proposed","comparison_id":null,"arms":["...","..."],"varied":["..."],"held_fixed":["..."],"decision_rule":"..."}.
   Note arms, varied, and held_fixed MUST ALL be arrays of strings (not dicts or bare strings). When test prices or a test deadline are given, include estimated_cost_usd, available_for_test_usd, fits_budget (and fits_deadline if a date/window is specified).
6. For creative_recommendations_json, cite exact ad_variant_id (or null for a brand-new idea), element, reference (timestamp, copy line, or image detail), proposed_change, reason, and source_id.
7. For evidence_refs_json, cite ONLY real source_ids present in the evidence bundle with concise details.
8. Return strictly valid JSON with keys:
   - allocations: list of {"ad_variant_id": str, "scope": {"scope_id": str}, "allocation_usd": number}
   - creative_recommendations: list of objects
   - comparisons: list of objects
   - evidence_refs: list of {"source_id": str, "detail": str}
   - rationale: concise 2-4 sentence plain-text explanation addressing every specific question asked by the client.
"""


@dataclass(frozen=True)
class ModelCallRecord:
    case_id: str
    stage: str
    provider: str
    model: str
    prompt_version: str
    input_tokens: int
    output_tokens: int
    cached: bool
    latency_ms: int
    status: str = "ok"
    attempt: int = 1
    error_summary: str | None = None


@dataclass
class UsageTracker:
    """Aggregates LLM and multimodal token usage across a run."""

    calls: list[ModelCallRecord] = field(default_factory=list)

    def add_media_records(self, case_id: str, records: list[MediaUsageRecord]) -> None:
        for r in records:
            self.calls.append(
                ModelCallRecord(
                    case_id=case_id,
                    stage="media_inspection",
                    provider=r.provider,
                    model=r.model,
                    prompt_version=r.prompt_version,
                    input_tokens=r.input_tokens,
                    output_tokens=r.output_tokens,
                    cached=r.cached,
                    latency_ms=r.latency_ms,
                    status=r.status,
                    attempt=r.attempt,
                    error_summary=r.error_summary,
                )
            )


@dataclass(frozen=True)
class TraceStep:
    step: str
    status: str
    detail: str


@dataclass(frozen=True)
class AgentTrace:
    case_id: str
    mode: str
    prompt_version: str
    steps: tuple[TraceStep, ...]
    verification_repairs: tuple[str, ...]
    warnings: tuple[str, ...]
    providers_attempted: tuple[str, ...] = ()


@dataclass(frozen=True)
class AgentPlanResult:
    case_id: str
    allocations: list[dict[str, Any]]
    unallocated_budget_usd: float | int
    decision_metrics: list[dict[str, Any]]
    creative_recommendations: list[dict[str, Any]]
    comparisons: list[dict[str, Any]]
    evidence_refs: list[dict[str, Any]]
    rationale: str
    trace: AgentTrace

    def to_csv_row(self) -> dict[str, str]:
        """Serialize into the exact 8-column output.csv contract (compact single-line JSON)."""
        unalloc: str
        if isinstance(self.unallocated_budget_usd, int) or abs(
            self.unallocated_budget_usd - round(self.unallocated_budget_usd)
        ) < 1e-9:
            unalloc = str(int(round(self.unallocated_budget_usd)))
        else:
            unalloc = f"{round(float(self.unallocated_budget_usd), 2):.2f}".rstrip("0").rstrip(".")
        return {
            "case_id": self.case_id,
            "allocations_json": json.dumps(self.allocations, ensure_ascii=False, separators=(",", ":")),
            "unallocated_budget_usd": unalloc,
            "decision_metrics_json": json.dumps(self.decision_metrics, ensure_ascii=False, separators=(",", ":")),
            "creative_recommendations_json": json.dumps(
                self.creative_recommendations, ensure_ascii=False, separators=(",", ":")
            ),
            "comparisons_json": json.dumps(self.comparisons, ensure_ascii=False, separators=(",", ":")),
            "evidence_refs_json": json.dumps(self.evidence_refs, ensure_ascii=False, separators=(",", ":")),
            "rationale": " ".join(self.rationale.split()),
        }

    def to_checkpoint_dict(self, usage_records: list[ModelCallRecord] | None = None) -> dict[str, Any]:
        """Serialize full result, trace, and per-case usage records for incremental resume."""
        return {
            "case_id": self.case_id,
            "allocations": self.allocations,
            "unallocated_budget_usd": self.unallocated_budget_usd,
            "decision_metrics": self.decision_metrics,
            "creative_recommendations": self.creative_recommendations,
            "comparisons": self.comparisons,
            "evidence_refs": self.evidence_refs,
            "rationale": self.rationale,
            "trace": {
                "case_id": self.trace.case_id,
                "mode": self.trace.mode,
                "prompt_version": self.trace.prompt_version,
                "steps": [asdict(s) for s in self.trace.steps],
                "verification_repairs": list(self.trace.verification_repairs),
                "warnings": list(self.trace.warnings),
                "providers_attempted": list(self.trace.providers_attempted),
            },
            "usage_records": [asdict(u) for u in (usage_records or [])],
        }

    @classmethod
    def from_checkpoint_dict(cls, data: dict[str, Any]) -> tuple[AgentPlanResult, list[ModelCallRecord]]:
        tr = data["trace"]
        trace = AgentTrace(
            case_id=tr["case_id"],
            mode=tr["mode"],
            prompt_version=tr["prompt_version"],
            steps=tuple(TraceStep(**s) for s in tr.get("steps", [])),
            verification_repairs=tuple(tr.get("verification_repairs", ())),
            warnings=tuple(tr.get("warnings", ())),
            providers_attempted=tuple(tr.get("providers_attempted", ())),
        )
        plan = cls(
            case_id=data["case_id"],
            allocations=list(data["allocations"]),
            unallocated_budget_usd=data["unallocated_budget_usd"],
            decision_metrics=list(data["decision_metrics"]),
            creative_recommendations=list(data["creative_recommendations"]),
            comparisons=list(data["comparisons"]),
            evidence_refs=list(data["evidence_refs"]),
            rationale=data["rationale"],
            trace=trace,
        )
        usage = [ModelCallRecord(**u) for u in data.get("usage_records", [])]
        return plan, usage


def _default_checkpoint_path() -> Path:
    env_path = os.environ.get("ORCHESTRATE_CHECKPOINT_PATH")
    if env_path:
        return Path(env_path).resolve()
    return (Path(__file__).resolve().parent / ".cache" / "case_checkpoints.jsonl").resolve()


class CaseCheckpointStore:
    """Append-only JSONL checkpoint store for incremental per-case resume."""

    def __init__(self, checkpoint_path: str | Path | None = None) -> None:
        self.checkpoint_path = Path(checkpoint_path).resolve() if checkpoint_path else _default_checkpoint_path()

    def load_completed(self) -> tuple[dict[str, AgentPlanResult], dict[str, list[ModelCallRecord]], list[str]]:
        """Load completed cases, skipping any corrupted/partial trailing lines."""
        plans: dict[str, AgentPlanResult] = {}
        usage_by_case: dict[str, list[ModelCallRecord]] = {}
        corrupted_lines: list[str] = []
        if not self.checkpoint_path.is_file():
            return plans, usage_by_case, corrupted_lines

        with self.checkpoint_path.open("r", encoding="utf-8") as handle:
            for line_num, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    plan, usage = AgentPlanResult.from_checkpoint_dict(obj)
                    plans[plan.case_id] = plan
                    usage_by_case[plan.case_id] = usage
                except (json.JSONDecodeError, KeyError, TypeError) as exc:
                    corrupted_lines.append(f"line {line_num}: {type(exc).__name__}")
        return plans, usage_by_case, corrupted_lines

    def reset(self) -> None:
        """Clear existing checkpoint file before a fresh --no-resume run."""
        if self.checkpoint_path.is_file():
            self.checkpoint_path.unlink()

    def append_case(self, plan: AgentPlanResult, usage_records: list[ModelCallRecord] | None = None) -> None:
        """Persist one finished case immediately with flush + fsync."""
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        record = json.dumps(plan.to_checkpoint_dict(usage_records), ensure_ascii=False, separators=(",", ":"))
        with self.checkpoint_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(record + "\n")
            handle.flush()
            os.fsync(handle.fileno())


def _clean_number(val: float | int) -> float | int:
    if isinstance(val, int):
        return val
    if abs(val - round(val)) < 1e-9:
        return int(round(val))
    return round(float(val), 2)


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _compute_indivisible_projection(
    cand: CandidateEvaluation,
    ev: CaseEvidence,
) -> dict[str, Any] | None:
    """Compute reservation-price outcome & net_value projection for indivisible blocks."""
    if not cand.cap_analysis.is_indivisible_block:
        return None
    price = cand.cap_analysis.ad_max_spend_usd
    if price is None or price <= 0 or price > ev.request.budget_usd:
        return None
    if (
        cand.primary.status != "confirmed"
        or cand.primary.qualifying_outcomes is None
        or cand.primary.spend_usd <= 0
        or cand.primary.unit_value_usd is None
    ):
        return None

    rate_per_dollar = cand.primary.qualifying_outcomes / cand.primary.spend_usd
    projected_outcomes = math.floor(price * rate_per_dollar)
    net_unit = cand.primary.unit_value_usd - (cand.primary.incentive_cost_usd or 0.0)
    projected_net_value = round(projected_outcomes * net_unit - price, 2)
    return {
        "ad_variant_id": cand.ad_id,
        "scope_id": cand.scope_id,
        "reservation_price_usd": _clean_number(price),
        "projected_outcomes": projected_outcomes,
        "net_unit_value_usd": round(net_unit, 2),
        "projected_net_value_usd": projected_net_value,
        "positive_net_value": projected_net_value > 0,
    }


def build_deterministic_decision_metrics(
    ev: CaseEvidence,
    summary: CaseMetricsSummary,
) -> list[dict[str, Any]]:
    """Convert CaseMetricsSummary into schema-compliant decision_metrics_json objects."""
    items: list[dict[str, Any]] = []
    # Include all deliveries on eligible scopes (and any ineligible-scope deliveries only when relevant).
    eligible_scope_ids = {s.scope_id for s in ev.eligible_scopes}
    target_candidates = [c for c in summary.candidates if c.scope_id in eligible_scope_ids]
    if not target_candidates:
        target_candidates = list(summary.candidates)

    for c in target_candidates:
        primary_obj: dict[str, Any] = {
            "name": c.primary.name,
            "value": c.primary.value,
            "unit": c.primary.unit,
            "status": c.primary.status,
        }
        proj = _compute_indivisible_projection(c, ev)
        if proj is not None and ev.request.objective == "net_value" and ev.request.incentive_cost_usd is not None:
            primary_obj = {
                "name": "net_value",
                "value": proj["projected_net_value_usd"],
                "unit": "USD",
                "status": "projected",
            }

        entry: dict[str, Any] = {
            "ad_variant_id": c.ad_id,
            "scope": {"scope_id": c.scope_id},
            "spend_usd": _clean_number(c.total_spend_usd),
            "qualifying_outcomes": c.primary.qualifying_outcomes,
            "primary": primary_obj,
            "secondary": {
                "name": c.secondary.name,
                "value": c.secondary.value,
                "unit": c.secondary.unit,
                "status": c.secondary.status,
                "operator": c.secondary.operator,
                "limit": _clean_number(c.secondary.limit),
                "meets_limit": c.secondary.meets_limit,
            },
        }
        items.append(entry)
    return items


def solve_deterministic_allocations(
    ev: CaseEvidence,
    summary: CaseMetricsSummary,
) -> list[dict[str, Any]]:
    """Deterministically allocate budget across eligible compliant candidates."""
    budget = ev.request.budget_usd
    if budget <= 0 or not summary.eligible_candidates:
        return []

    q_lower = ev.request.question.lower()
    if "already assigned" in q_lower and budget <= 0:
        return []

    # Handle indivisible full-block alternatives (e.g., case_59, case_145, case_245).
    indivisible_cands = [c for c in summary.eligible_candidates if c.cap_analysis.is_indivisible_block]
    if indivisible_cands and (
        "at most one" in q_lower
        or "full-budget alternative" in q_lower
        or "indivisible" in " ".join(
            (c.cap_analysis.active_limit_reason or "").lower() for c in indivisible_cands
        )
    ):
        scored_blocks: list[tuple[float, CandidateEvaluation, float]] = []
        for c in indivisible_cands:
            price = c.cap_analysis.ad_max_spend_usd
            if price is None or price <= 0 or price > budget:
                continue
            s_cap = c.cap_analysis.scope_max_spend_usd
            if s_cap is not None and price > s_cap:
                continue
            proj = _compute_indivisible_projection(c, ev)
            if proj is not None:
                if proj["positive_net_value"]:
                    scored_blocks.append((float(proj["projected_net_value_usd"]), c, price))
            elif c.efficiency_score is not None:
                scored_blocks.append((float(c.efficiency_score), c, price))
        if not scored_blocks:
            return []
        scored_blocks.sort(key=lambda item: (-item[0], item[1].scope_id, item[1].ad_id))
        _, best_cand, best_price = scored_blocks[0]
        return [
            {
                "ad_variant_id": best_cand.ad_id,
                "scope": {"scope_id": best_cand.scope_id},
                "allocation_usd": _clean_number(best_price),
            }
        ]

    remaining_budget = budget
    remaining_scope: dict[str, float | None] = {
        s.scope_id: s.max_spend_usd for s in ev.eligible_scopes
    }
    allocations: list[dict[str, Any]] = []

    for cand in summary.eligible_candidates:
        if remaining_budget <= 1e-9:
            break
        s_cap = remaining_scope.get(cand.scope_id)
        if s_cap is not None and s_cap <= 1e-9:
            continue
        ad_cap = cand.cap_analysis.ad_max_spend_usd
        limits = [remaining_budget]
        if s_cap is not None:
            limits.append(s_cap)
        if ad_cap is not None:
            limits.append(ad_cap)
        amount = round(min(limits), 2)
        if amount <= 0:
            continue
        allocations.append(
            {
                "ad_variant_id": cand.ad_id,
                "scope": {"scope_id": cand.scope_id},
                "allocation_usd": _clean_number(amount),
            }
        )
        remaining_budget = round(remaining_budget - amount, 2)
        if s_cap is not None:
            remaining_scope[cand.scope_id] = round(s_cap - amount, 2)

    return allocations


def valid_source_ids(ev: CaseEvidence) -> set[str]:
    """Return every genuine record ID visible at as_of in CaseEvidence."""
    ids: set[str] = {ev.request.case_id, ev.request.campaign_id}
    if ev.brief is not None:
        ids.add(ev.brief.filename)
    for s in ev.scopes:
        ids.add(s.scope_id)
    for a in ev.ads_by_id.values():
        ids.add(a.ad_id)
    for l in ev.all_visible_ad_limits:
        ids.add(l.limit_id)
    for d in ev.deliveries:
        ids.add(d.delivery_id)
        for o in d.all_visible_outcomes:
            ids.add(o.report_id)
        for sec in d.all_visible_secondary:
            ids.add(sec.report_id)
        for seg in d.video_segments:
            ids.add(seg.segment_report_id)
    for t in ev.ab_tests:
        ids.add(t.comparison_id)
        for arm in t.arms:
            ids.add(arm.arm_id)
    for pa in ev.peer_evidence.ads:
        ids.add(pa.ad_id)
    for ps in ev.peer_evidence.scopes:
        ids.add(ps.scope_id)
    for pd in ev.peer_evidence.deliveries:
        ids.add(pd.delivery_id)
        for o in pd.all_visible_outcomes:
            ids.add(o.report_id)
        for sec in pd.all_visible_secondary:
            ids.add(sec.report_id)
    return ids


def verify_and_repair_allocations(
    ev: CaseEvidence,
    summary: CaseMetricsSummary,
    proposed_allocations: Any,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Enforce hard eligibility, cap, and budget constraints on LLM allocations."""
    repairs: list[str] = []
    if not isinstance(proposed_allocations, list):
        repairs.append("LLM allocations was not a list; replaced with deterministic solver.")
        return solve_deterministic_allocations(ev, summary), repairs

    eligible_map = {(c.scope_id, c.ad_id): c for c in summary.eligible_candidates}
    scope_cap_remaining: dict[str, float | None] = {
        s.scope_id: s.max_spend_usd for s in ev.eligible_scopes
    }
    total_allocated = 0.0
    cleaned: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()

    for entry in proposed_allocations:
        if not isinstance(entry, dict):
            repairs.append("Dropped non-dict allocation entry.")
            continue
        ad_id = entry.get("ad_variant_id")
        scope_obj = entry.get("scope")
        scope_id = scope_obj.get("scope_id") if isinstance(scope_obj, dict) else None
        amt_raw = entry.get("allocation_usd")
        if not isinstance(ad_id, str) or not isinstance(scope_id, str):
            repairs.append("Dropped allocation with missing ad_variant_id or scope_id.")
            continue
        try:
            amt = round(float(amt_raw), 2)
        except (TypeError, ValueError):
            repairs.append(f"Dropped allocation ({scope_id}, {ad_id}) with non-numeric amount.")
            continue
        if amt <= 0:
            continue
        if (scope_id, ad_id) in seen_pairs:
            repairs.append(f"Dropped duplicate allocation ({scope_id}, {ad_id}).")
            continue

        cand = eligible_map.get((scope_id, ad_id))
        if cand is None:
            repairs.append(
                f"Rejected invalid/ineligible/unconfirmed allocation ({scope_id}, {ad_id}); "
                "recomputing via deterministic solver."
            )
            return solve_deterministic_allocations(ev, summary), repairs

        ad_cap = cand.cap_analysis.ad_max_spend_usd
        if ad_cap is not None and amt > ad_cap + 1e-6:
            repairs.append(f"Clamped ({scope_id}, {ad_id}) from {amt} to active ad limit {ad_cap}.")
            amt = round(ad_cap, 2)

        s_rem = scope_cap_remaining.get(scope_id)
        if s_rem is not None and amt > s_rem + 1e-6:
            repairs.append(f"Clamped ({scope_id}, {ad_id}) from {amt} to remaining scope cap {s_rem}.")
            amt = round(s_rem, 2)

        if total_allocated + amt > ev.request.budget_usd + 1e-6:
            rem_bud = round(ev.request.budget_usd - total_allocated, 2)
            repairs.append(f"Clamped ({scope_id}, {ad_id}) to remaining budget {rem_bud}.")
            amt = rem_bud

        if amt <= 0:
            continue
        seen_pairs.add((scope_id, ad_id))
        total_allocated = round(total_allocated + amt, 2)
        if s_rem is not None:
            scope_cap_remaining[scope_id] = round(s_rem - amt, 2)
        cleaned.append(
            {
                "ad_variant_id": ad_id,
                "scope": {"scope_id": scope_id},
                "allocation_usd": _clean_number(amt),
            }
        )

    return cleaned, repairs


def _compact_dict(obj: Any) -> Any:
    """Recursively drop None values and empty dicts/lists to keep LLM payloads tight."""
    if isinstance(obj, dict):
        return {
            k: v
            for k, v in ((k, _compact_dict(val)) for k, val in obj.items())
            if v is not None and v != [] and v != {}
        }
    if isinstance(obj, list):
        return [_compact_dict(x) for x in obj]
    return obj


def _format_ab_tests_context(ev: CaseEvidence, summary: CaseMetricsSummary) -> list[dict[str, Any]]:
    cand_by_del = {
        d_id: c
        for c in summary.candidates
        for d_id in c.delivery_ids
    }
    out: list[dict[str, Any]] = []
    for test in ev.ab_tests:
        arms_info = []
        for arm in test.arms:
            arm_cands = [cand_by_del[d_id] for d_id in arm.delivery_ids if d_id in cand_by_del]
            arms_info.append(
                {
                    "arm_id": arm.arm_id,
                    "delivery_ids": list(arm.delivery_ids),
                    "assignment_method": arm.assignment_method,
                    "changed_element": arm.changed_element,
                    "held_fixed": arm.held_fixed,
                    "ad_ids": sorted({c.ad_id for c in arm_cands}),
                    "metrics_summary": [
                        {
                            "ad_id": c.ad_id,
                            "scope_id": c.scope_id,
                            "spend_usd": c.total_spend_usd,
                            "qualifying_outcomes": c.primary.qualifying_outcomes,
                            "primary_value": c.primary.value,
                            "primary_status": c.primary.status,
                            "secondary_value": c.secondary.value,
                            "secondary_status": c.secondary.status,
                            "meets_limit": c.secondary.meets_limit,
                        }
                        for c in arm_cands
                    ],
                }
            )
        out.append({"comparison_id": test.comparison_id, "reported_on": test.reported_on, "arms": arms_info})
    return out


def _format_peer_context(ev: CaseEvidence) -> dict[str, Any]:
    target_regions = {s.region for s in ev.scopes if s.region}
    scope_by_id = {s.scope_id: s for s in ev.peer_evidence.scopes}
    ads_by_id = {a.ad_id: a for a in ev.peer_evidence.ads}
    deliveries_out = []
    for d in ev.peer_evidence.deliveries:
        sc = scope_by_id.get(d.scope_id)
        ad = ads_by_id.get(d.ad_id)
        region_match = bool(sc and sc.region in target_regions)
        deliveries_out.append(
            {
                "delivery_id": d.delivery_id,
                "ad_id": d.ad_id,
                "brand": ad.brand if ad else None,
                "ad_copy": ad.ad_copy if ad else None,
                "cta": ad.cta if ad else None,
                "scope_id": d.scope_id,
                "region": sc.region if sc else None,
                "matches_client_region": region_match,
                "audience": sc.audience if sc else None,
                "spend_usd": d.spend_usd,
                "outcomes": [
                    {
                        "report_id": r.report_id,
                        "event": r.event,
                        "stage": r.stage,
                        "count": r.count,
                        "status": r.availability_status,
                        "measurement_definition": r.measurement_definition,
                    }
                    for r in d.all_visible_outcomes
                ],
                "secondary": [
                    {
                        "report_id": r.report_id,
                        "metric": r.metric,
                        "numerator": r.numerator,
                        "denominator": r.denominator,
                        "window_days": r.window_days,
                        "status": r.availability_status,
                    }
                    for r in d.all_visible_secondary
                ],
            }
        )
    return {
        "peer_ads": [
            {"ad_id": a.ad_id, "brand": a.brand, "ad_copy": a.ad_copy, "cta": a.cta}
            for a in ev.peer_evidence.ads
        ],
        "peer_deliveries": deliveries_out,
    }


def _build_deterministic_fallback_plan(
    ev: CaseEvidence,
    summary: CaseMetricsSummary,
    media_results: dict[str, MediaInspectionResult],
    allocations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Produce a schema-valid, evidence-grounded plan when no LLM API key is active."""
    evidence_refs: list[dict[str, Any]] = [
        {
            "source_id": ev.request.case_id,
            "detail": (
                f"Budget ${ _clean_number(ev.request.budget_usd) }, objective {ev.request.objective}, "
                f"guardrail {ev.request.secondary_metric} {ev.request.secondary_operator} "
                f"{_clean_number(ev.request.secondary_limit_pct)}% as of {ev.request.as_of}."
            ),
        }
    ]
    seen_ids = {ev.request.case_id}

    for c in summary.candidates:
        for rid in c.primary.report_ids:
            if rid not in seen_ids:
                seen_ids.add(rid)
                evidence_refs.append(
                    {
                        "source_id": rid,
                        "detail": f"{c.ad_id} in {c.scope_id}: {c.primary.qualifying_outcomes} outcomes (${c.total_spend_usd} spend).",
                    }
                )
        for rid in c.secondary.report_ids:
            if rid not in seen_ids:
                seen_ids.add(rid)
                val_str = f"{c.secondary.value}%" if c.secondary.value is not None else c.secondary.status
                evidence_refs.append(
                    {
                        "source_id": rid,
                        "detail": f"{c.ad_id} in {c.scope_id}: {c.secondary.name}={val_str}.",
                    }
                )
        if c.cap_analysis.active_limit_id and c.cap_analysis.active_limit_id not in seen_ids:
            seen_ids.add(c.cap_analysis.active_limit_id)
            evidence_refs.append(
                {
                    "source_id": c.cap_analysis.active_limit_id,
                    "detail": c.cap_analysis.active_limit_reason or "Active ad spend limit.",
                }
            )

    comparisons: list[dict[str, Any]] = []
    for test in ev.ab_tests:
        if test.comparison_id not in seen_ids:
            seen_ids.add(test.comparison_id)
            evidence_refs.append({"source_id": test.comparison_id, "detail": "Completed A/B test at cutoff."})
        comparisons.append(
            {
                "status": "analyzed",
                "comparison_id": test.comparison_id,
                "arms": [a.arm_id for a in test.arms],
                "varied": [test.arms[0].changed_element] if test.arms else [],
                "held_fixed": [test.arms[0].held_fixed] if test.arms else [],
                "finding": "Evaluated using confirmed arm delivery metrics visible by cutoff.",
            }
        )

    creative_recs: list[dict[str, Any]] = []
    for d in ev.deliveries:
        if d.video_segments:
            best_seg = max(d.video_segments, key=lambda s: (s.cta_clicks or 0, -s.segment_start_ms))
            if best_seg.segment_report_id not in seen_ids:
                seen_ids.add(best_seg.segment_report_id)
                evidence_refs.append(
                    {
                        "source_id": best_seg.segment_report_id,
                        "detail": f"Peak segment CTA clicks={best_seg.cta_clicks} at {best_seg.segment_start_ms}-{best_seg.segment_end_ms}ms.",
                    }
                )

    if allocations:
        funded_desc = ", ".join(
            f"{a['ad_variant_id']} in {a['scope']['scope_id']} (${a['allocation_usd']})" for a in allocations
        )
        rationale = (
            f"Funded {funded_desc} using confirmed {ev.request.objective} performance within "
            f"{ev.request.secondary_metric} {ev.request.secondary_operator} "
            f"{_clean_number(ev.request.secondary_limit_pct)}% and active caps as of {ev.request.as_of}."
        )
    else:
        rationale = (
            f"Left ${ _clean_number(ev.request.budget_usd) } unallocated because no eligible campaign ad "
            f"had confirmed guardrail-compliant results at {ev.request.as_of}."
        )

    return {
        "allocations": allocations,
        "creative_recommendations": creative_recs,
        "comparisons": comparisons,
        "evidence_refs": evidence_refs,
        "rationale": rationale,
    }


def _coerce_str_list(val: Any) -> list[str]:
    if isinstance(val, str):
        return [val.strip()] if val.strip() else []
    if isinstance(val, list):
        out: list[str] = []
        for item in val:
            if isinstance(item, str):
                if item.strip():
                    out.append(item.strip())
            elif isinstance(item, dict):
                label = item.get("arm_id") or item.get("name") or item.get("ad_variant_id") or item.get("label")
                if label is not None:
                    out.append(str(label))
                else:
                    out.append(json.dumps(item, ensure_ascii=False))
            elif item is not None:
                out.append(str(item))
        return out
    return []


def _build_analyzed_ab_entry(
    test: Any,
    summary: CaseMetricsSummary | None,
) -> dict[str, Any]:
    cand_by_del = (
        {d_id: c for c in summary.candidates for d_id in c.delivery_ids}
        if summary is not None
        else {}
    )
    arm_findings: list[str] = []
    for arm in test.arms:
        cands = []
        seen_c: set[tuple[str, str]] = set()
        for d_id in arm.delivery_ids:
            c = cand_by_del.get(d_id)
            if c is not None and (c.scope_id, c.ad_id) not in seen_c:
                seen_c.add((c.scope_id, c.ad_id))
                cands.append(c)
        if not cands:
            arm_findings.append(f"{arm.arm_id} (deliveries={','.join(arm.delivery_ids)}): no settled metrics at cutoff.")
            continue
        for c in cands:
            p_desc = (
                f"{c.primary.name}={c.primary.value} {c.primary.unit}"
                if c.primary.status == "confirmed"
                else f"{c.primary.name}={c.primary.status}"
            )
            s_desc = (
                f"{c.secondary.value}% ({'passes' if c.secondary.meets_limit else 'fails'} {c.secondary.operator}{c.secondary.limit}%)"
                if c.secondary.status == "confirmed"
                else f"{c.secondary.name}={c.secondary.status}"
            )
            arm_findings.append(
                f"{arm.arm_id} ({c.ad_id}, deliveries={','.join(c.delivery_ids)}, spend=${c.total_spend_usd}, "
                f"outcomes={c.primary.qualifying_outcomes}): {p_desc}; {s_desc}."
            )
    return {
        "status": "analyzed",
        "comparison_id": test.comparison_id,
        "arms": [a.arm_id for a in test.arms],
        "varied": [test.arms[0].changed_element] if test.arms else [],
        "held_fixed": [test.arms[0].held_fixed] if test.arms else [],
        "finding": " ".join(arm_findings) if arm_findings else "Evaluated using arm delivery metrics visible by cutoff.",
    }


def _normalize_comparisons(
    raw_comparisons: Any,
    ev: CaseEvidence,
    repairs: list[str],
    *,
    summary: CaseMetricsSummary | None = None,
    unallocated_budget_usd: float | int | None = None,
) -> list[dict[str, Any]]:
    """Deterministically normalize LLM comparison objects to output_json.md schema."""
    if not isinstance(raw_comparisons, list):
        repairs.append("Reset non-list comparisons to [].")
        raw_comparisons = []
    valid_comp_ids = {t.comparison_id for t in ev.ab_tests}
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_comparisons):
        if not isinstance(item, dict):
            repairs.append(f"Dropped non-dict comparisons[{idx}].")
            continue
        obj = dict(item)
        st = obj.get("status")
        if st not in ("analyzed", "proposed"):
            st = "analyzed" if obj.get("comparison_id") in valid_comp_ids else "proposed"
            obj["status"] = st
            repairs.append(f"Inferred comparisons[{idx}].status={st!r}.")

        for lf in ("arms", "varied", "held_fixed"):
            orig = obj.get(lf)
            coerced = _coerce_str_list(orig)
            if coerced != orig:
                obj[lf] = coerced
                repairs.append(f"Normalized comparisons[{idx}].{lf} to list[str].")

        if st == "analyzed":
            if obj.get("comparison_id") not in valid_comp_ids:
                if valid_comp_ids:
                    obj["comparison_id"] = sorted(valid_comp_ids)[0]
                    repairs.append(f"Mapped comparisons[{idx}].comparison_id to {obj['comparison_id']!r}.")
                else:
                    repairs.append(
                        f"Dropped fabricated analyzed comparison {obj.get('comparison_id')!r} (no ab_tests in CaseEvidence)."
                    )
                    continue
            if not isinstance(obj.get("finding"), str) or not obj["finding"].strip():
                alt = obj.pop("metrics_summary", None) or obj.pop("summary", None) or obj.pop("result", None)
                if isinstance(alt, str) and alt.strip():
                    obj["finding"] = alt.strip()
                else:
                    obj["finding"] = "Evaluated using confirmed arm delivery metrics visible by cutoff."
                repairs.append(f"Mapped/populated comparisons[{idx}].finding.")
            obj.pop("metrics_summary", None)
            obj.pop("summary", None)
        else:
            obj["comparison_id"] = None
            if not isinstance(obj.get("decision_rule"), str) or not obj["decision_rule"].strip():
                alt = obj.pop("rule", None) or obj.pop("switch_rule", None)
                obj["decision_rule"] = (
                    alt.strip()
                    if isinstance(alt, str) and alt.strip()
                    else "Switch if the treatment improves the primary metric and satisfies the secondary guardrail after settlement."
                )
                repairs.append(f"Populated comparisons[{idx}].decision_rule.")
            if unallocated_budget_usd is not None and "estimated_cost_usd" in obj:
                try:
                    est_cost = float(obj["estimated_cost_usd"])
                    avail = _clean_number(unallocated_budget_usd)
                    fits = float(avail) + 1e-6 >= est_cost
                    if obj.get("available_for_test_usd") != avail:
                        repairs.append(
                            f"Reconciled comparisons[{idx}].available_for_test_usd to {avail}."
                        )
                    obj["available_for_test_usd"] = avail
                    obj["fits_budget"] = fits
                except (TypeError, ValueError):
                    pass
        normalized.append(obj)

    analyzed_ids = {c.get("comparison_id") for c in normalized if c.get("status") == "analyzed"}
    for test in ev.ab_tests:
        if test.comparison_id not in analyzed_ids:
            normalized.insert(0, _build_analyzed_ab_entry(test, summary))
            repairs.append(f"Backfilled missing analyzed comparison {test.comparison_id!r}.")
    return normalized


def _normalize_creative_recs(
    raw_recs: Any,
    ev: CaseEvidence,
    repairs: list[str],
) -> list[dict[str, Any]]:
    if not isinstance(raw_recs, list):
        repairs.append("Reset non-list creative_recommendations to [].")
        return []
    allowed_ids = valid_source_ids(ev)
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_recs):
        if not isinstance(item, dict):
            continue
        obj = dict(item)
        if not isinstance(obj.get("element"), str) or not obj["element"].strip():
            continue
        if not isinstance(obj.get("proposed_change"), str) or not obj["proposed_change"].strip():
            continue
        src = obj.get("source_id")
        if src is not None and src not in allowed_ids:
            obj.pop("source_id", None)
            repairs.append(f"Removed unrecognized creative_recommendations[{idx}].source_id={src!r}.")
        out.append(obj)
    return out


class CampaignPlannerAgent:
    """Orchestrates evidence context, media inspection, LLM synthesis, and verification."""

    def __init__(
        self,
        *,
        media_inspector: MediaInspector | None = None,
        usage_tracker: UsageTracker | None = None,
        provider: str | None = None,
        model: str | None = None,
        offline_mode: bool | None = None,
        timeout_sec: float | None = None,
        max_retries: int | None = None,
        delay_sec: float | None = None,
    ) -> None:
        self.offline_mode = (
            os.environ.get("ORCHESTRATE_OFFLINE_MODE", "").strip() == "1"
            if offline_mode is None
            else offline_mode
        )
        self.provider_pref = (provider or os.environ.get("ORCHESTRATE_LLM_PROVIDER", "auto")).lower()
        self.model_override = model or os.environ.get("ORCHESTRATE_LLM_MODEL")
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        if delay_sec is not None:
            self.delay_sec = max(0.0, float(delay_sec))
        else:
            raw_delay = os.environ.get("ORCHESTRATE_RATE_LIMIT_DELAY_SEC", "0.0").strip()
            try:
                self.delay_sec = max(0.0, float(raw_delay)) if raw_delay else 0.0
            except ValueError:
                self.delay_sec = 0.0
        self.media_inspector = media_inspector or MediaInspector(
            offline_mode=self.offline_mode,
            provider=provider,
            timeout_sec=timeout_sec,
            max_retries=max_retries,
        )
        self.usage_tracker = usage_tracker or UsageTracker()

    def _resolve_provider_chain(self) -> list[ProviderConfig]:
        return resolve_provider_chain(
            purpose="text",
            preferred_provider=self.provider_pref,
            model_override=self.model_override,
            offline_mode=self.offline_mode,
        )

    def _call_provider_json(
        self,
        cfg: ProviderConfig,
        user_payload: dict[str, Any],
        timeout_sec: float,
    ) -> tuple[dict[str, Any], int, int]:
        prompt_text = json.dumps(user_payload, ensure_ascii=False, separators=(",", ":"))
        if cfg.provider == "gemini":
            return call_gemini_generate_content(
                cfg, AGENT_SYSTEM_PROMPT, [{"text": prompt_text}], timeout_sec
            )
        if cfg.provider in ("groq", "openrouter", "openai"):
            return call_openai_compatible_chat(
                cfg, AGENT_SYSTEM_PROMPT, prompt_text, timeout_sec, json_mode=True
            )
        if cfg.provider == "anthropic":
            return call_anthropic_messages(cfg, AGENT_SYSTEM_PROMPT, prompt_text, timeout_sec)
        raise ValueError(f"Unsupported provider: {cfg.provider!r}")

    def _build_llm_payload(
        self,
        ev: CaseEvidence,
        summary: CaseMetricsSummary,
        need: MediaNeedAssessment,
        media_results: dict[str, MediaInspectionResult],
        det_allocations: list[dict[str, Any]],
    ) -> dict[str, Any]:
        projections = [
            p
            for p in (_compute_indivisible_projection(c, ev) for c in summary.candidates)
            if p is not None
        ]
        delivered_ad_ids = {d.ad_id for d in ev.deliveries}
        brief_compact = (
            "\n".join(ln.strip() for ln in ev.brief.content.splitlines() if ln.strip())
            if ev.brief
            else None
        )
        req_dict = {
            "case_id": ev.request.case_id,
            "campaign_id": ev.request.campaign_id,
            "question": ev.request.question,
            "as_of": ev.request.as_of,
            "decision_deadline": ev.request.decision_deadline,
            "budget_usd": ev.request.budget_usd,
            "objective": ev.request.objective,
            "success_event": ev.request.success_event,
            "outcome_value_usd": ev.request.outcome_value_usd,
            "incentive_cost_usd": ev.request.incentive_cost_usd,
            "secondary_metric": ev.request.secondary_metric,
            "secondary_operator": ev.request.secondary_operator,
            "secondary_limit_pct": ev.request.secondary_limit_pct,
        }
        candidates_compact: list[dict[str, Any]] = []
        for c in summary.candidates:
            cand_obj: dict[str, Any] = {
                "scope_id": c.scope_id,
                "ad_id": c.ad_id,
                "region": c.region,
                "deliveries": list(c.delivery_ids),
                "spend": c.total_spend_usd,
                "outcomes": c.primary.qualifying_outcomes,
                "p_val": c.primary.value,
                "p_status": c.primary.status,
                "p_settles": c.primary.settles_on,
                "p_by_dl": c.primary.settles_by_deadline,
                "s_val": c.secondary.value,
                "s_num": c.secondary.numerator,
                "s_den": c.secondary.denominator,
                "s_status": c.secondary.status,
                "s_settles": c.secondary.settles_on,
                "s_by_dl": c.secondary.settles_by_deadline,
                "meets": c.secondary.meets_limit,
                "reports": list(c.primary.report_ids) + list(c.secondary.report_ids),
                "ad_cap": c.cap_analysis.ad_max_spend_usd,
                "rem_cap": c.cap_analysis.remaining_capacity,
                "limit_id": c.cap_analysis.active_limit_id,
                "limit_reason": c.cap_analysis.active_limit_reason,
                "future_limits": list(c.cap_analysis.future_limit_ids),
                "status": c.decision_status,
            }
            if c.decision_status != "eligible":
                cand_obj["why"] = "; ".join(c.decision_reasons)
            candidates_compact.append(cand_obj)

        media_compact: dict[str, Any] | None = None
        if need.should_inspect and media_results:
            media_compact = {}
            for k, v in media_results.items():
                d = v.to_prompt_dict()
                d.pop("segment_metrics_summary", None)
                d.pop("media_relative_paths", None)
                media_compact[k] = d

        payload: dict[str, Any] = {
            "prompt_version": AGENT_PROMPT_VERSION,
            "request": req_dict,
            "brief": brief_compact,
            "scopes": [
                {
                    "scope_id": s.scope_id,
                    "region": s.region,
                    "audience": s.audience,
                    "platform": s.platform,
                    "channel": s.channel,
                    "language": s.language,
                    "eligible": s.eligible,
                    "max_spend_usd": s.max_spend_usd,
                }
                for s in ev.scopes
            ],
            "candidates": candidates_compact,
            "recommended_allocations": det_allocations,
            "max_deployable_budget_usd": summary.max_deployable_budget_usd,
            "min_unallocated_budget_usd": summary.min_unallocated_budget_usd,
            "indivisible_projections": projections,
            "ab_tests": _format_ab_tests_context(ev, summary),
            "video_segments": {
                d.delivery_id: [
                    {
                        "id": seg.segment_report_id,
                        "ms": [seg.segment_start_ms, seg.segment_end_ms],
                        "playbacks": [seg.playbacks_at_start, seg.playbacks_at_end],
                        "cta_clicks": seg.cta_clicks,
                    }
                    for seg in d.video_segments
                ]
                for d in ev.deliveries
                if d.video_segments
            },
            "ads": [
                {
                    "ad_id": a.ad_id,
                    "ad_source": a.ad_source,
                    "brand": a.brand,
                    "ad_copy": a.ad_copy,
                    "cta": a.cta,
                }
                for a in ev.ads_by_id.values()
                if a.ad_id in delivered_ad_ids or need.should_inspect
            ],
            "media_inspections": media_compact,
            "peer_benchmarks": (
                _format_peer_context(ev)
                if (ev.peer_evidence.ads and (need.include_peer_ads or "peer" in ev.request.question.lower()))
                else None
            ),
        }
        return _compact_dict(payload)

    def plan_case(self, ev: CaseEvidence) -> AgentPlanResult:
        """Generate a verified campaign plan and execution trace for one CaseEvidence."""
        steps: list[TraceStep] = [
            TraceStep(
                step="data_retrieval",
                status="ok",
                detail=(
                    f"Loaded {len(ev.scopes)} scopes, {len(ev.deliveries)} deliveries, "
                    f"{len(ev.ab_tests)} ab_tests; excluded_future={ev.excluded_future_counts}."
                ),
            )
        ]

        summary = evaluate_case_metrics(ev)
        steps.append(
            TraceStep(
                step="metrics_evaluation",
                status="ok",
                detail=(
                    f"Evaluated {len(summary.candidates)} candidates: "
                    f"eligible={len(summary.eligible_candidates)}, "
                    f"pending={len(summary.pending_candidates)}, "
                    f"rejected={len(summary.rejected_candidates)}."
                ),
            )
        )

        prev_media_count = len(self.media_inspector.usage_records)
        need, media_results = self.media_inspector.inspect_case_media(ev)
        new_media_records = self.media_inspector.usage_records[prev_media_count:]
        self.usage_tracker.add_media_records(ev.request.case_id, new_media_records)
        steps.append(
            TraceStep(
                step="media_inspection",
                status="ok" if need.should_inspect else "skipped",
                detail=(
                    f"Inspected {len(media_results)} ad(s): {sorted(media_results.keys())}."
                    if need.should_inspect
                    else "Media inspection not triggered for this request."
                ),
            )
        )

        det_allocations = solve_deterministic_allocations(ev, summary)
        decision_metrics = build_deterministic_decision_metrics(ev, summary)
        warnings: list[str] = []
        repairs: list[str] = []

        provider_chain = self._resolve_provider_chain()
        raw_plan: dict[str, Any] | None = None
        mode = "deterministic_fallback"
        providers_attempted: list[str] = []

        if provider_chain:
            payload = self._build_llm_payload(ev, summary, need, media_results, det_allocations)
            fb_result = invoke_json_with_fallback(
                provider_chain,
                lambda cfg, t_sec: self._call_provider_json(cfg, payload, t_sec),
                timeout_sec=self.timeout_sec,
                max_retries=self.max_retries,
            )
            for att in fb_result.attempts:
                label = f"{att.provider}:{att.model}#a{att.attempt}({att.status})"
                providers_attempted.append(label)
                self.usage_tracker.calls.append(
                    ModelCallRecord(
                        case_id=ev.request.case_id,
                        stage="campaign_planning",
                        provider=att.provider,
                        model=att.model,
                        prompt_version=AGENT_PROMPT_VERSION,
                        input_tokens=att.input_tokens,
                        output_tokens=att.output_tokens,
                        cached=False,
                        latency_ms=att.latency_ms,
                        status=att.status,
                        attempt=att.attempt,
                        error_summary=att.error_summary,
                    )
                )

            if fb_result.parsed_json is not None and fb_result.provider is not None:
                raw_plan = fb_result.parsed_json
                mode = f"llm:{fb_result.provider}:{fb_result.model}"
                steps.append(
                    TraceStep(
                        step="llm_planning",
                        status="ok",
                        detail=(
                            f"Provider={fb_result.provider}, model={fb_result.model}, "
                            f"in={fb_result.input_tokens}, out={fb_result.output_tokens}, "
                            f"attempts={len(fb_result.attempts)}."
                        ),
                    )
                )
            else:
                err_notes = [a.error_summary for a in fb_result.attempts if a.error_summary]
                warnings.append(
                    f"All configured LLM providers failed ({'; '.join(err_notes[-3:])}); "
                    "fell back to deterministic plan."
                )
                steps.append(
                    TraceStep(
                        step="llm_planning",
                        status="fallback",
                        detail=f"All {len(fb_result.attempts)} provider attempt(s) failed; using deterministic fallback.",
                    )
                )
        else:
            steps.append(
                TraceStep(
                    step="llm_planning",
                    status="skipped",
                    detail="No LLM API key configured or offline mode enabled; using deterministic fallback.",
                )
            )

        if raw_plan is None:
            raw_plan = _build_deterministic_fallback_plan(ev, summary, media_results, det_allocations)

        verified_allocations, alloc_repairs = verify_and_repair_allocations(
            ev, summary, raw_plan.get("allocations", det_allocations)
        )
        repairs.extend(alloc_repairs)

        allocated_sum = round(sum(float(a["allocation_usd"]) for a in verified_allocations), 2)
        det_sum = round(sum(float(a["allocation_usd"]) for a in det_allocations), 2)
        q_lower = ev.request.question.lower()
        hold_requested = any(kw in q_lower for kw in ("hold the rollout", "hold rollout", "hold spend", "already assigned"))
        if det_sum > 0 and allocated_sum + 1e-4 < det_sum and not hold_requested:
            repairs.append(
                f"LLM under-allocated deployable budget (${allocated_sum} < deterministic ${det_sum}); "
                "restored deterministic allocations."
            )
            verified_allocations = det_allocations
            allocated_sum = det_sum

        unallocated = _clean_number(round(ev.request.budget_usd - allocated_sum, 2))

        # Validate evidence_refs_json source_ids against genuine records in CaseEvidence.
        allowed_ids = valid_source_ids(ev)
        raw_refs = raw_plan.get("evidence_refs", [])
        verified_refs: list[dict[str, Any]] = []
        if isinstance(raw_refs, list):
            for ref in raw_refs:
                if not isinstance(ref, dict):
                    continue
                sid = ref.get("source_id")
                detail = ref.get("detail")
                if isinstance(sid, str) and sid in allowed_ids and isinstance(detail, str):
                    verified_refs.append({"source_id": sid, "detail": detail})
                elif isinstance(sid, str):
                    repairs.append(f"Removed unrecognized evidence source_id={sid!r}.")
        if not verified_refs:
            fallback = _build_deterministic_fallback_plan(ev, summary, media_results, verified_allocations)
            verified_refs = fallback["evidence_refs"]
            repairs.append("Populated evidence_refs from deterministic citations.")

        creative_recs = _normalize_creative_recs(raw_plan.get("creative_recommendations", []), ev, repairs)
        comparisons = _normalize_comparisons(
            raw_plan.get("comparisons", []),
            ev,
            repairs,
            summary=summary,
            unallocated_budget_usd=unallocated,
        )

        rationale = raw_plan.get("rationale")
        if not isinstance(rationale, str) or not rationale.strip():
            rationale = _build_deterministic_fallback_plan(ev, summary, media_results, verified_allocations)["rationale"]
            repairs.append("Populated empty rationale from deterministic fallback.")

        steps.append(
            TraceStep(
                step="deterministic_verification",
                status="repaired" if repairs else "ok",
                detail=f"Verified allocations sum=${allocated_sum}, unallocated=${unallocated}, repairs={len(repairs)}.",
            )
        )

        trace = AgentTrace(
            case_id=ev.request.case_id,
            mode=mode,
            prompt_version=AGENT_PROMPT_VERSION,
            steps=tuple(steps),
            verification_repairs=tuple(repairs),
            warnings=tuple(warnings),
            providers_attempted=tuple(providers_attempted),
        )

        return AgentPlanResult(
            case_id=ev.request.case_id,
            allocations=verified_allocations,
            unallocated_budget_usd=unallocated,
            decision_metrics=decision_metrics,
            creative_recommendations=creative_recs,
            comparisons=comparisons,
            evidence_refs=verified_refs,
            rationale=rationale,
            trace=trace,
        )

    def run_batch(
        self,
        evidences: list[CaseEvidence],
        *,
        checkpoint_path: str | Path | None = None,
        resume: bool = True,
        max_cases: int | None = None,
        on_case_complete: Callable[[AgentPlanResult, bool], None] | None = None,
    ) -> list[AgentPlanResult]:
        """Run a batch of cases with incremental per-case checkpointing and resume."""
        store = CaseCheckpointStore(checkpoint_path)
        completed_plans: dict[str, AgentPlanResult] = {}
        if resume:
            completed_plans, completed_usage, _ = store.load_completed()
            for ev in evidences:
                if ev.request.case_id in completed_usage:
                    self.usage_tracker.calls.extend(completed_usage[ev.request.case_id])
        else:
            store.reset()

        results: list[AgentPlanResult] = []
        processed = 0
        for ev in evidences:
            if max_cases is not None and processed >= max_cases:
                break
            cid = ev.request.case_id
            if cid in completed_plans:
                plan = completed_plans[cid]
                results.append(plan)
                processed += 1
                if on_case_complete is not None:
                    on_case_complete(plan, True)
                continue

            prev_calls_idx = len(self.usage_tracker.calls)
            plan = self.plan_case(ev)
            new_calls = self.usage_tracker.calls[prev_calls_idx:]
            store.append_case(plan, new_calls)
            completed_plans[cid] = plan
            results.append(plan)
            processed += 1
            if on_case_complete is not None:
                on_case_complete(plan, False)
            if self.delay_sec > 0 and not self.offline_mode and plan.trace.providers_attempted:
                time.sleep(self.delay_sec)

        return results
