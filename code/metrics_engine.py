"""Deterministic metrics, guardrail, eligibility, and constraint engine.

Consumes a cutoff-safe ``CaseEvidence`` bundle produced by ``data_loader.py``
and computes traceable primary metrics, secondary guardrail checks, spend/capacity
constraints, and clear eligibility classifications without guessing missing values.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

from data_loader import (
    AdLimitRecord,
    AdRecord,
    CaseEvidence,
    DeliveryBundle,
    MarketingRequest,
    OutcomeReportRecord,
    ScopeRecord,
    SecondaryReportRecord,
)

MetricStatus = Literal["confirmed", "pending", "unavailable", "projected"]
DecisionStatus = Literal["eligible", "rejected", "pending"]

_LIMIT_CONTRIB_RE = re.compile(
    r"contribution\s+is\s+\$(\d+(?:\.\d+)?)\s+per\s+qualifying",
    re.IGNORECASE,
)
_QUESTION_AD_VALUE_PATTERNS = (
    re.compile(r"\$(\d+(?:\.\d+)?)\s+(?:per\s+qualifying\s+\w+\s+)?for\s+(ad_\d+)", re.IGNORECASE),
    re.compile(r"(ad_\d+)\s+(?:has|at|with)\s+\$(\d+(?:\.\d+)?)", re.IGNORECASE),
)


@dataclass(frozen=True)
class PrimaryMetricResult:
    name: str
    value: float | int | None
    unit: Literal["USD", "count"]
    status: MetricStatus
    spend_usd: float
    qualifying_outcomes: int | None
    unit_value_usd: float | None = None
    incentive_cost_usd: float | None = None
    net_unit_value_usd: float | None = None
    value_source_note: str | None = None
    settles_on: str | None = None
    settles_by_deadline: bool | None = None
    report_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class SecondaryMetricResult:
    name: str
    value: float | None
    unit: Literal["percent"]
    status: Literal["confirmed", "pending", "unavailable"]
    operator: str
    limit: float
    meets_limit: bool | None
    numerator: int | None
    denominator: int | None
    window_days: int | None
    settles_on: str | None = None
    settles_by_deadline: bool | None = None
    report_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class SpendCapAnalysis:
    scope_eligible: bool
    ad_source: str | None
    scope_max_spend_usd: float | None
    ad_max_spend_usd: float | None
    effective_max_spend_usd: float | None
    remaining_capacity: int | None
    capacity_implied_spend_usd: float | None
    active_limit_id: str | None
    active_limit_reason: str | None
    is_indivisible_block: bool
    future_limit_ids: tuple[str, ...]
    future_limits_note: str | None


@dataclass(frozen=True)
class CandidateEvaluation:
    """Deterministic evaluation of one (scope_id, ad_id) delivery group."""

    case_id: str
    scope_id: str
    ad_id: str
    region: str | None
    delivery_ids: tuple[str, ...]
    pooled_delivery_count: int
    total_spend_usd: float
    total_impressions: int
    total_clicks: int
    primary: PrimaryMetricResult
    secondary: SecondaryMetricResult
    cap_analysis: SpendCapAnalysis
    decision_status: DecisionStatus
    decision_reasons: tuple[str, ...]
    efficiency_score: float | None
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class CaseMetricsSummary:
    """Complete deterministic metrics and constraint view for one CaseEvidence."""

    case_id: str
    budget_usd: float
    objective: str
    candidates: tuple[CandidateEvaluation, ...]
    eligible_candidates: tuple[CandidateEvaluation, ...]
    rejected_candidates: tuple[CandidateEvaluation, ...]
    pending_candidates: tuple[CandidateEvaluation, ...]
    total_eligible_scope_cap_usd: float | None
    max_deployable_budget_usd: float
    min_unallocated_budget_usd: float
    notes: tuple[str, ...]


def extract_unit_value_terms(
    ev: CaseEvidence,
    scope_id: str,
    ad_id: str,
) -> tuple[float | None, float | None, str | None]:
    """Resolve gross per-outcome value and incentive cost without guessing.

    Checks in priority order:
    1. Request CSV ``outcome_value_usd``.
    2. Active ``ad_limits.reason`` signed finance contribution for ``(scope_id, ad_id)``.
    3. Explicit per-ad dollar terms stated in ``request.question`` (e.g., ``$22 for ad_09``).
    """
    req = ev.request
    incentive = req.incentive_cost_usd
    if req.outcome_value_usd is not None:
        return req.outcome_value_usd, incentive, f"{req.case_id}:outcome_value_usd"

    active_limit = ev.get_active_ad_limit(scope_id, ad_id)
    if active_limit is not None:
        m = _LIMIT_CONTRIB_RE.search(active_limit.reason)
        if m:
            return float(m.group(1)), incentive, active_limit.limit_id

    for pattern in _QUESTION_AD_VALUE_PATTERNS:
        for match in pattern.finditer(req.question):
            g1, g2 = match.group(1), match.group(2)
            if g2 == ad_id:
                return float(g1), incentive, f"{req.case_id}:question"
            if g1 == ad_id:
                return float(g2), incentive, f"{req.case_id}:question"

    return None, incentive, None


def _compare_secondary(value: float, operator: str, limit: float) -> bool:
    if operator == "<=":
        return value <= limit
    if operator == ">=":
        return value >= limit
    if operator == "<":
        return value < limit
    if operator == ">":
        return value > limit
    raise ValueError(f"Unsupported secondary_operator: {operator!r}")


def pool_deliveries_primary(
    deliveries: tuple[DeliveryBundle, ...],
    request: MarketingRequest,
    unit_value_usd: float | None,
    incentive_cost_usd: float | None,
    value_source_note: str | None,
) -> PrimaryMetricResult:
    """Compute primary metric across one or more deliveries for (scope_id, ad_id)."""
    total_spend = round(sum(d.spend_usd for d in deliveries), 2)
    records: list[OutcomeReportRecord | None] = [
        d.outcomes_by_event.get(request.success_event) for d in deliveries
    ]
    present_records = [r for r in records if r is not None]
    report_ids = tuple(r.report_id for r in present_records)

    if any(r is None for r in records):
        return PrimaryMetricResult(
            name=request.objective,
            value=None,
            unit="count" if request.objective == "max_confirmed_outcomes" else "USD",
            status="unavailable",
            spend_usd=total_spend,
            qualifying_outcomes=None,
            unit_value_usd=unit_value_usd,
            incentive_cost_usd=incentive_cost_usd,
            value_source_note=value_source_note,
            report_ids=report_ids,
        )

    assert len(present_records) == len(deliveries)
    pending_recs = [r for r in present_records if r.availability_status == "pending"]
    if pending_recs:
        settle_dates = [r.settles_on for r in pending_recs if r.settles_on]
        latest_settle = max(settle_dates) if settle_dates else None
        settles_by_dl = (
            all(r.settles_by_deadline is True for r in pending_recs)
            if any(r.settles_by_deadline is not None for r in pending_recs)
            else None
        )
        return PrimaryMetricResult(
            name=request.objective,
            value=None,
            unit="count" if request.objective == "max_confirmed_outcomes" else "USD",
            status="pending",
            spend_usd=total_spend,
            qualifying_outcomes=None,
            unit_value_usd=unit_value_usd,
            incentive_cost_usd=incentive_cost_usd,
            value_source_note=value_source_note,
            settles_on=latest_settle,
            settles_by_deadline=settles_by_dl,
            report_ids=report_ids,
        )

    if any(r.availability_status != "confirmed" or r.count is None for r in present_records):
        return PrimaryMetricResult(
            name=request.objective,
            value=None,
            unit="count" if request.objective == "max_confirmed_outcomes" else "USD",
            status="unavailable",
            spend_usd=total_spend,
            qualifying_outcomes=None,
            unit_value_usd=unit_value_usd,
            incentive_cost_usd=incentive_cost_usd,
            value_source_note=value_source_note,
            report_ids=report_ids,
        )

    total_outcomes = sum(int(r.count) for r in present_records if r.count is not None)

    if request.objective == "max_confirmed_outcomes":
        return PrimaryMetricResult(
            name="max_confirmed_outcomes",
            value=total_outcomes,
            unit="count",
            status="confirmed",
            spend_usd=total_spend,
            qualifying_outcomes=total_outcomes,
            report_ids=report_ids,
        )

    if request.objective == "cost_per_outcome":
        if total_outcomes <= 0:
            return PrimaryMetricResult(
                name="cost_per_outcome",
                value=None,
                unit="USD",
                status="unavailable",
                spend_usd=total_spend,
                qualifying_outcomes=total_outcomes,
                report_ids=report_ids,
            )
        return PrimaryMetricResult(
            name="cost_per_outcome",
            value=round(total_spend / total_outcomes, 2),
            unit="USD",
            status="confirmed",
            spend_usd=total_spend,
            qualifying_outcomes=total_outcomes,
            report_ids=report_ids,
        )

    if request.objective == "net_value":
        if unit_value_usd is None:
            return PrimaryMetricResult(
                name="net_value",
                value=None,
                unit="USD",
                status="unavailable",
                spend_usd=total_spend,
                qualifying_outcomes=total_outcomes,
                unit_value_usd=None,
                incentive_cost_usd=incentive_cost_usd,
                value_source_note=value_source_note,
                report_ids=report_ids,
            )
        net_unit = unit_value_usd - (incentive_cost_usd or 0.0)
        net_val = round(total_outcomes * net_unit - total_spend, 2)
        return PrimaryMetricResult(
            name="net_value",
            value=net_val,
            unit="USD",
            status="confirmed",
            spend_usd=total_spend,
            qualifying_outcomes=total_outcomes,
            unit_value_usd=unit_value_usd,
            incentive_cost_usd=incentive_cost_usd,
            net_unit_value_usd=round(net_unit, 4),
            value_source_note=value_source_note,
            report_ids=report_ids,
        )

    raise ValueError(f"Unsupported objective: {request.objective!r}")


def pool_deliveries_secondary(
    deliveries: tuple[DeliveryBundle, ...],
    request: MarketingRequest,
) -> SecondaryMetricResult:
    """Compute secondary guardrail metric across one or more deliveries."""
    records: list[SecondaryReportRecord | None] = [
        d.secondary_by_metric.get(request.secondary_metric) for d in deliveries
    ]
    present_records = [r for r in records if r is not None]
    report_ids = tuple(r.report_id for r in present_records)
    window_days = present_records[0].window_days if present_records else None

    if any(r is None for r in records):
        return SecondaryMetricResult(
            name=request.secondary_metric,
            value=None,
            unit="percent",
            status="unavailable",
            operator=request.secondary_operator,
            limit=request.secondary_limit_pct,
            meets_limit=None,
            numerator=None,
            denominator=None,
            window_days=window_days,
            report_ids=report_ids,
        )

    assert len(present_records) == len(deliveries)
    pending_recs = [r for r in present_records if r.availability_status == "pending"]
    if pending_recs:
        settle_dates = [r.settles_on for r in pending_recs if r.settles_on]
        latest_settle = max(settle_dates) if settle_dates else None
        settles_by_dl = (
            all(r.settles_by_deadline is True for r in pending_recs)
            if any(r.settles_by_deadline is not None for r in pending_recs)
            else None
        )
        den_sum = (
            sum(int(r.denominator) for r in present_records if r.denominator is not None)
            if all(r.denominator is not None for r in present_records)
            else None
        )
        return SecondaryMetricResult(
            name=request.secondary_metric,
            value=None,
            unit="percent",
            status="pending",
            operator=request.secondary_operator,
            limit=request.secondary_limit_pct,
            meets_limit=None,
            numerator=None,
            denominator=den_sum,
            window_days=window_days,
            settles_on=latest_settle,
            settles_by_deadline=settles_by_dl,
            report_ids=report_ids,
        )

    if any(
        r.availability_status != "confirmed" or r.numerator is None or r.denominator is None
        for r in present_records
    ):
        return SecondaryMetricResult(
            name=request.secondary_metric,
            value=None,
            unit="percent",
            status="unavailable",
            operator=request.secondary_operator,
            limit=request.secondary_limit_pct,
            meets_limit=None,
            numerator=None,
            denominator=None,
            window_days=window_days,
            report_ids=report_ids,
        )

    total_num = sum(int(r.numerator) for r in present_records if r.numerator is not None)
    total_den = sum(int(r.denominator) for r in present_records if r.denominator is not None)
    if total_den <= 0:
        return SecondaryMetricResult(
            name=request.secondary_metric,
            value=None,
            unit="percent",
            status="unavailable",
            operator=request.secondary_operator,
            limit=request.secondary_limit_pct,
            meets_limit=None,
            numerator=total_num,
            denominator=total_den,
            window_days=window_days,
            report_ids=report_ids,
        )

    pct = round(100.0 * total_num / total_den, 2)
    meets = _compare_secondary(pct, request.secondary_operator, request.secondary_limit_pct)
    return SecondaryMetricResult(
        name=request.secondary_metric,
        value=pct,
        unit="percent",
        status="confirmed",
        operator=request.secondary_operator,
        limit=request.secondary_limit_pct,
        meets_limit=meets,
        numerator=total_num,
        denominator=total_den,
        window_days=window_days,
        report_ids=report_ids,
    )


def evaluate_spend_caps(
    ev: CaseEvidence,
    scope: ScopeRecord | None,
    ad: AdRecord | None,
    scope_id: str,
    ad_id: str,
    primary: PrimaryMetricResult,
) -> SpendCapAnalysis:
    """Combine scope eligibility, scope cap, active ad limit, and future limits."""
    scope_eligible = bool(scope is not None and scope.eligible is True)
    ad_source = ad.ad_source if ad is not None else None
    scope_cap = scope.max_spend_usd if scope is not None else None
    active_lim: AdLimitRecord | None = ev.get_active_ad_limit(scope_id, ad_id)
    future_lims: tuple[AdLimitRecord, ...] = ev.get_future_ad_limits(scope_id, ad_id)

    ad_cap = active_lim.max_spend_usd if active_lim is not None else None
    rem_cap = active_lim.remaining_capacity if active_lim is not None else None

    cap_implied_spend: float | None = None
    if (
        rem_cap is not None
        and primary.status == "confirmed"
        and primary.spend_usd > 0
        and primary.qualifying_outcomes is not None
        and primary.qualifying_outcomes > 0
    ):
        observed_cpo = primary.spend_usd / primary.qualifying_outcomes
        cap_implied_spend = round(rem_cap * observed_cpo, 2)

    if not scope_eligible or ad_source != "campaign":
        effective_cap: float | None = 0.0
    else:
        caps = [ev.request.budget_usd]
        if scope_cap is not None:
            caps.append(scope_cap)
        if ad_cap is not None:
            caps.append(ad_cap)
        effective_cap = round(min(caps), 2)

    reason_text = (active_lim.reason if active_lim is not None else "").lower()
    is_indivisible = any(
        kw in reason_text
        for kw in ("indivisible", "no partial placement", "full $", "full-budget")
    )

    future_ids = tuple(l.limit_id for l in future_lims)
    future_note: str | None = None
    if future_lims:
        latest_future = future_lims[-1]
        future_note = (
            f"{latest_future.limit_id} (effective_on={latest_future.effective_on}, "
            f"max_spend_usd={latest_future.max_spend_usd}) is after as_of={ev.request.as_of}."
        )

    return SpendCapAnalysis(
        scope_eligible=scope_eligible,
        ad_source=ad_source,
        scope_max_spend_usd=scope_cap,
        ad_max_spend_usd=ad_cap,
        effective_max_spend_usd=effective_cap,
        remaining_capacity=rem_cap,
        capacity_implied_spend_usd=cap_implied_spend,
        active_limit_id=active_lim.limit_id if active_lim is not None else None,
        active_limit_reason=active_lim.reason if active_lim is not None else None,
        is_indivisible_block=is_indivisible,
        future_limit_ids=future_ids,
        future_limits_note=future_note,
    )


def _compute_efficiency_score(
    objective: str,
    primary: PrimaryMetricResult,
) -> float | None:
    """Higher score means better candidate priority under the request objective."""
    if primary.status != "confirmed" or primary.value is None:
        return None
    if objective == "cost_per_outcome":
        return -float(primary.value)
    if objective == "max_confirmed_outcomes":
        return float(primary.value)
    if objective == "net_value":
        if primary.spend_usd <= 0:
            return float(primary.value)
        return float(primary.value) / primary.spend_usd
    return None


def _classify_candidate(
    ev: CaseEvidence,
    scope_id: str,
    ad_id: str,
    primary: PrimaryMetricResult,
    secondary: SecondaryMetricResult,
    caps: SpendCapAnalysis,
) -> tuple[DecisionStatus, tuple[str, ...]]:
    """Determine whether a candidate is eligible, rejected, or pending with reasons."""
    reasons: list[str] = []

    if not caps.scope_eligible:
        reasons.append(f"Scope {scope_id} is not eligible (eligible=0 or peer scope).")
    if caps.ad_source != "campaign":
        reasons.append(f"Ad {ad_id} has ad_source={caps.ad_source!r}, not fundable 'campaign'.")
    if caps.scope_max_spend_usd is not None and caps.scope_max_spend_usd <= 0:
        reasons.append(f"Scope {scope_id} has max_spend_usd={caps.scope_max_spend_usd}.")
    if caps.ad_max_spend_usd is not None and caps.ad_max_spend_usd <= 0:
        reasons.append(
            f"Active limit {caps.active_limit_id} sets max_spend_usd={caps.ad_max_spend_usd}."
        )
    if caps.remaining_capacity is not None and caps.remaining_capacity <= 0:
        reasons.append(
            f"Active limit {caps.active_limit_id} has remaining_capacity={caps.remaining_capacity}."
        )
    if ev.request.budget_usd <= 0:
        reasons.append(f"Request budget_usd={ev.request.budget_usd} leaves $0 for rollout.")

    if secondary.status == "confirmed" and secondary.meets_limit is False:
        reasons.append(
            f"Fails guardrail {secondary.name}: {secondary.value}% does not satisfy "
            f"{secondary.operator} {secondary.limit}%."
        )
    if primary.status == "confirmed" and primary.qualifying_outcomes == 0 and ev.request.objective == "cost_per_outcome":
        reasons.append("Zero confirmed qualifying outcomes; cost_per_outcome is undefined.")

    if reasons:
        return "rejected", tuple(reasons)

    pending_reasons: list[str] = []
    if primary.status == "pending":
        dl_note = (
            "settles by decision_deadline"
            if primary.settles_by_deadline is True
            else "settles after decision_deadline"
            if primary.settles_by_deadline is False
            else "settlement timing unknown"
        )
        pending_reasons.append(
            f"Primary event {ev.request.success_event} is pending at as_of={ev.request.as_of} "
            f"(settles_on={primary.settles_on}, {dl_note})."
        )
    elif primary.status == "unavailable":
        pending_reasons.append(
            f"Primary metric {primary.name} is unavailable at as_of={ev.request.as_of}."
        )

    if secondary.status == "pending":
        dl_note = (
            "settles by decision_deadline"
            if secondary.settles_by_deadline is True
            else "settles after decision_deadline"
            if secondary.settles_by_deadline is False
            else "settlement timing unknown"
        )
        pending_reasons.append(
            f"Secondary guardrail {secondary.name} is pending at as_of={ev.request.as_of} "
            f"(settles_on={secondary.settles_on}, {dl_note})."
        )
    elif secondary.status == "unavailable":
        pending_reasons.append(
            f"Secondary guardrail {secondary.name} is unavailable at as_of={ev.request.as_of}."
        )

    if pending_reasons:
        return "pending", tuple(pending_reasons)

    ok_reasons = [
        f"Scope {scope_id} and campaign ad {ad_id} are eligible with effective cap ${caps.effective_max_spend_usd:.2f}.",
        f"Confirmed primary {primary.name}={primary.value} {primary.unit}.",
        f"Confirmed secondary {secondary.name}={secondary.value}% satisfies {secondary.operator} {secondary.limit}%.",
    ]
    if caps.future_limits_note:
        ok_reasons.append(caps.future_limits_note)
    return "eligible", tuple(ok_reasons)


def compute_max_deployable_budget(
    ev: CaseEvidence,
    eligible_candidates: tuple[CandidateEvaluation, ...],
) -> float:
    """Compute the maximum USD deployable across eligible candidates under scope/ad/request caps."""
    remaining_budget = ev.request.budget_usd
    if remaining_budget <= 0 or not eligible_candidates:
        return 0.0

    remaining_scope_cap: dict[str, float | None] = {
        s.scope_id: s.max_spend_usd for s in ev.eligible_scopes
    }
    deployed = 0.0

    for cand in eligible_candidates:
        if remaining_budget <= 0:
            break
        s_cap = remaining_scope_cap.get(cand.scope_id)
        if s_cap is not None and s_cap <= 0:
            continue
        ad_cap = cand.cap_analysis.ad_max_spend_usd
        limits = [remaining_budget]
        if s_cap is not None:
            limits.append(s_cap)
        if ad_cap is not None:
            limits.append(ad_cap)
        alloc = round(min(limits), 2)
        if alloc <= 0:
            continue
        deployed = round(deployed + alloc, 2)
        remaining_budget = round(remaining_budget - alloc, 2)
        if s_cap is not None:
            remaining_scope_cap[cand.scope_id] = round(s_cap - alloc, 2)

    return deployed


def evaluate_case_metrics(ev: CaseEvidence) -> CaseMetricsSummary:
    """Evaluate all (scope_id, ad_id) delivery groups in a CaseEvidence bundle."""
    req = ev.request
    candidates: list[CandidateEvaluation] = []

    for (scope_id, ad_id), deliveries in sorted(ev.deliveries_by_scope_ad.items()):
        scope = ev.get_scope(scope_id)
        ad = ev.ads_by_id.get(ad_id)
        unit_val, inc_cost, val_note = extract_unit_value_terms(ev, scope_id, ad_id)

        primary = pool_deliveries_primary(deliveries, req, unit_val, inc_cost, val_note)
        secondary = pool_deliveries_secondary(deliveries, req)
        caps = evaluate_spend_caps(ev, scope, ad, scope_id, ad_id, primary)
        status, reasons = _classify_candidate(ev, scope_id, ad_id, primary, secondary, caps)
        eff_score = _compute_efficiency_score(req.objective, primary) if status == "eligible" else None

        ev_ids: list[str] = [scope_id, ad_id]
        ev_ids.extend(d.delivery_id for d in deliveries)
        ev_ids.extend(primary.report_ids)
        ev_ids.extend(secondary.report_ids)
        if caps.active_limit_id:
            ev_ids.append(caps.active_limit_id)

        candidates.append(
            CandidateEvaluation(
                case_id=req.case_id,
                scope_id=scope_id,
                ad_id=ad_id,
                region=scope.region if scope is not None else None,
                delivery_ids=tuple(d.delivery_id for d in deliveries),
                pooled_delivery_count=len(deliveries),
                total_spend_usd=round(sum(d.spend_usd for d in deliveries), 2),
                total_impressions=sum(d.impressions for d in deliveries),
                total_clicks=sum(d.clicks for d in deliveries),
                primary=primary,
                secondary=secondary,
                cap_analysis=caps,
                decision_status=status,
                decision_reasons=reasons,
                efficiency_score=eff_score,
                evidence_ids=tuple(dict.fromkeys(ev_ids)),
            )
        )

    eligible = tuple(
        sorted(
            (c for c in candidates if c.decision_status == "eligible"),
            key=lambda c: (
                -(c.efficiency_score if c.efficiency_score is not None else float("-inf")),
                c.scope_id,
                c.ad_id,
            ),
        )
    )
    rejected = tuple(c for c in candidates if c.decision_status == "rejected")
    pending = tuple(c for c in candidates if c.decision_status == "pending")

    if any(s.max_spend_usd is None for s in ev.eligible_scopes):
        total_scope_cap: float | None = None
    else:
        total_scope_cap = round(sum(s.max_spend_usd or 0.0 for s in ev.eligible_scopes), 2)

    max_deployable = compute_max_deployable_budget(ev, eligible)
    min_unallocated = round(max(0.0, req.budget_usd - max_deployable), 2)

    notes: list[str] = []
    if not eligible and req.budget_usd > 0:
        notes.append("No confirmed eligible compliant candidates at as_of; full budget should remain unallocated.")
    if any(c.pooled_delivery_count > 1 for c in candidates):
        notes.append("One or more (scope_id, ad_id) pairs pooled multiple deliveries.")
    if any(c.cap_analysis.future_limit_ids for c in candidates):
        notes.append("Scheduled future ad_limits (effective_on > as_of) excluded from active caps.")
    if any(c.cap_analysis.is_indivisible_block for c in candidates):
        notes.append("Indivisible / full-block reservation terms present in active ad_limits.")

    return CaseMetricsSummary(
        case_id=req.case_id,
        budget_usd=req.budget_usd,
        objective=req.objective,
        candidates=tuple(candidates),
        eligible_candidates=eligible,
        rejected_candidates=rejected,
        pending_candidates=pending,
        total_eligible_scope_cap_usd=total_scope_cap,
        max_deployable_budget_usd=max_deployable,
        min_unallocated_budget_usd=min_unallocated,
        notes=tuple(notes),
    )
