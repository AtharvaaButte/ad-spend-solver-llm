"""Strict output.csv contract, cutoff provenance, and guardrail validator.

Used both at generation time in ``code/main.py`` and during evaluation in
``code/evaluation/main.py`` so validation logic lives in one shared place.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent import valid_source_ids
from data_loader import CaseEvidence
from metrics_engine import CaseMetricsSummary, evaluate_case_metrics

EXPECTED_CSV_HEADER: list[str] = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

JSON_COLUMNS: tuple[str, ...] = (
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
)

VALID_METRIC_STATUSES: frozenset[str] = frozenset(
    {"confirmed", "pending", "unavailable", "partial_window", "projected"}
)


@dataclass(frozen=True)
class RowValidationResult:
    case_id: str
    passed: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class FileValidationResult:
    csv_path: str
    passed: bool
    row_count: int
    file_errors: tuple[str, ...]
    row_results: tuple[RowValidationResult, ...]

    @property
    def failed_rows(self) -> tuple[RowValidationResult, ...]:
        return tuple(r for r in self.row_results if not r.passed)


def _parse_json_array_cell(raw: str, col_name: str, errors: list[str]) -> list[dict[str, Any]]:
    if "\n" in raw or "\r" in raw:
        errors.append(f"{col_name}: contains newline characters (must be compact single-line JSON).")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        errors.append(f"{col_name}: invalid JSON ({exc}).")
        return []
    if not isinstance(parsed, list):
        errors.append(f"{col_name}: top-level JSON must be an array, got {type(parsed).__name__}.")
        return []
    for idx, item in enumerate(parsed):
        if not isinstance(item, dict):
            errors.append(f"{col_name}[{idx}]: array element must be an object, got {type(item).__name__}.")
    return [x for x in parsed if isinstance(x, dict)]


def validate_output_row(
    row: dict[str, str],
    ev: CaseEvidence,
    summary: CaseMetricsSummary | None = None,
) -> RowValidationResult:
    """Validate one serialized CSV row against schema, constraints, and cutoff provenance."""
    if summary is None:
        summary = evaluate_case_metrics(ev)

    errors: list[str] = []
    warnings: list[str] = []
    cid = (row.get("case_id") or "").strip()
    if cid != ev.request.case_id:
        errors.append(f"case_id mismatch: got {cid!r}, expected {ev.request.case_id!r}.")

    # 1. Parse JSON columns
    allocs = _parse_json_array_cell(row.get("allocations_json", ""), "allocations_json", errors)
    dmetrics = _parse_json_array_cell(row.get("decision_metrics_json", ""), "decision_metrics_json", errors)
    crecs = _parse_json_array_cell(
        row.get("creative_recommendations_json", ""), "creative_recommendations_json", errors
    )
    comps = _parse_json_array_cell(row.get("comparisons_json", ""), "comparisons_json", errors)
    refs = _parse_json_array_cell(row.get("evidence_refs_json", ""), "evidence_refs_json", errors)

    # 2. Budget & unallocated reconciliation
    try:
        unalloc = float(row.get("unallocated_budget_usd", ""))
        if unalloc < -1e-6:
            errors.append(f"unallocated_budget_usd is negative: {unalloc}.")
    except ValueError:
        errors.append(f"unallocated_budget_usd is not numeric: {row.get('unallocated_budget_usd')!r}.")
        unalloc = 0.0

    # 3. Allocations eligibility, caps, and budget sum
    eligible_map = {(c.scope_id, c.ad_id): c for c in summary.eligible_candidates}
    scope_totals: dict[str, float] = {}
    seen_pairs: set[tuple[str, str]] = set()
    alloc_sum = 0.0

    for idx, a in enumerate(allocs):
        ad_id = a.get("ad_variant_id")
        scope_obj = a.get("scope")
        scope_id = scope_obj.get("scope_id") if isinstance(scope_obj, dict) else None
        amt_raw = a.get("allocation_usd")
        if not isinstance(ad_id, str) or not isinstance(scope_id, str):
            errors.append(f"allocations_json[{idx}]: missing ad_variant_id or scope.scope_id.")
            continue
        try:
            amt = float(amt_raw)
        except (TypeError, ValueError):
            errors.append(f"allocations_json[{idx}]: non-numeric allocation_usd={amt_raw!r}.")
            continue
        if amt <= 0:
            errors.append(f"allocations_json[{idx}]: allocation_usd must be > 0, got {amt}.")
        if (scope_id, ad_id) in seen_pairs:
            errors.append(f"allocations_json[{idx}]: duplicate placement ({scope_id}, {ad_id}).")
        seen_pairs.add((scope_id, ad_id))

        cand = eligible_map.get((scope_id, ad_id))
        if cand is None:
            errors.append(
                f"allocations_json[{idx}]: ({scope_id}, {ad_id}) is not an eligible confirmed compliant candidate."
            )
        else:
            ad_cap = cand.cap_analysis.ad_max_spend_usd
            if ad_cap is not None and amt > ad_cap + 1e-6:
                errors.append(
                    f"allocations_json[{idx}]: {amt} exceeds active ad limit {ad_cap} for ({scope_id}, {ad_id})."
                )
        scope_totals[scope_id] = round(scope_totals.get(scope_id, 0.0) + amt, 2)
        alloc_sum = round(alloc_sum + amt, 2)

    scope_map = {s.scope_id: s for s in ev.scopes}
    for sid, stot in scope_totals.items():
        sc = scope_map.get(sid)
        if sc is not None and sc.max_spend_usd is not None and stot > sc.max_spend_usd + 1e-6:
            errors.append(f"Scope {sid} total allocation {stot} exceeds scope max_spend_usd={sc.max_spend_usd}.")

    if abs((alloc_sum + unalloc) - ev.request.budget_usd) > 1e-4:
        errors.append(
            f"Budget reconciliation failed: alloc_sum({alloc_sum}) + unallocated({unalloc}) != budget({ev.request.budget_usd})."
        )

    # 4. decision_metrics_json structure and pending/guardrail consistency
    if not dmetrics and summary.candidates:
        errors.append("decision_metrics_json is empty despite candidate deliveries.")
    for idx, dm in enumerate(dmetrics):
        p = dm.get("primary")
        s = dm.get("secondary")
        if not isinstance(dm.get("ad_variant_id"), str) or not isinstance(dm.get("scope"), dict):
            errors.append(f"decision_metrics_json[{idx}]: missing ad_variant_id or scope.")
        if not isinstance(p, dict) or p.get("status") not in VALID_METRIC_STATUSES:
            errors.append(f"decision_metrics_json[{idx}]: invalid primary object or status.")
        if not isinstance(s, dict) or s.get("status") not in VALID_METRIC_STATUSES:
            errors.append(f"decision_metrics_json[{idx}]: invalid secondary object or status.")
        elif s.get("status") != "confirmed" and (s.get("value") is not None or s.get("meets_limit") is not None):
            errors.append(
                f"decision_metrics_json[{idx}]: non-confirmed secondary metric must have null value and meets_limit."
            )

    # 5. creative_recommendations_json checks
    allowed_ids = valid_source_ids(ev)
    all_ad_ids = set(ev.ads_by_id.keys()) | {a.ad_id for a in ev.peer_evidence.ads}
    for idx, cr in enumerate(crecs):
        if not isinstance(cr.get("element"), str) or not cr["element"].strip():
            errors.append(f"creative_recommendations_json[{idx}]: missing element.")
        if not isinstance(cr.get("proposed_change"), str) or not cr["proposed_change"].strip():
            errors.append(f"creative_recommendations_json[{idx}]: missing proposed_change.")
        ad_var = cr.get("ad_variant_id")
        if ad_var is not None and ad_var not in all_ad_ids:
            warnings.append(f"creative_recommendations_json[{idx}]: ad_variant_id={ad_var!r} not in case ads.")
        src = cr.get("source_id")
        if src is not None and src not in allowed_ids:
            errors.append(f"creative_recommendations_json[{idx}]: unrecognized source_id={src!r}.")

    # 6. comparisons_json checks
    valid_comp_ids = {t.comparison_id for t in ev.ab_tests}
    for idx, cmp_obj in enumerate(comps):
        st = cmp_obj.get("status")
        if st not in ("analyzed", "proposed"):
            errors.append(f"comparisons_json[{idx}]: status must be 'analyzed' or 'proposed', got {st!r}.")
        for list_field in ("arms", "varied", "held_fixed"):
            val = cmp_obj.get(list_field)
            if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                errors.append(f"comparisons_json[{idx}]: {list_field} must be a list of strings.")
        if st == "analyzed":
            cid_ref = cmp_obj.get("comparison_id")
            if cid_ref not in valid_comp_ids:
                errors.append(f"comparisons_json[{idx}]: analyzed comparison_id={cid_ref!r} not in case ab_tests.")
            if not isinstance(cmp_obj.get("finding"), str) or not cmp_obj["finding"].strip():
                errors.append(f"comparisons_json[{idx}]: analyzed comparison missing finding.")
        elif st == "proposed":
            if cmp_obj.get("comparison_id") is not None:
                errors.append(f"comparisons_json[{idx}]: proposed comparison must have comparison_id=null.")
            if not isinstance(cmp_obj.get("decision_rule"), str) or not cmp_obj["decision_rule"].strip():
                errors.append(f"comparisons_json[{idx}]: proposed comparison missing decision_rule.")

    # 7. evidence_refs_json checks
    if not refs:
        errors.append("evidence_refs_json must not be empty.")
    for idx, ref in enumerate(refs):
        sid = ref.get("source_id")
        detail = ref.get("detail")
        if not isinstance(sid, str) or sid not in allowed_ids:
            errors.append(f"evidence_refs_json[{idx}]: invalid or post-cutoff source_id={sid!r}.")
        if not isinstance(detail, str) or not detail.strip():
            errors.append(f"evidence_refs_json[{idx}]: missing detail.")

    # 8. rationale check
    rationale = row.get("rationale", "")
    if not isinstance(rationale, str) or not rationale.strip():
        errors.append("rationale must be a non-empty string.")

    return RowValidationResult(
        case_id=ev.request.case_id,
        passed=len(errors) == 0,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def validate_output_csv_file(
    csv_path: str | Path,
    evidences: list[CaseEvidence],
) -> FileValidationResult:
    """Validate an entire output CSV file on disk against UTF-8, LF, header, coverage, and row rules."""
    path = Path(csv_path).resolve()
    file_errors: list[str] = []
    if not path.is_file():
        return FileValidationResult(
            csv_path=str(path),
            passed=False,
            row_count=0,
            file_errors=(f"Output CSV file does not exist: {path}",),
            row_results=(),
        )

    raw_bytes = path.read_bytes()
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        file_errors.append("File contains UTF-8 BOM (must be UTF-8 without BOM).")
    if b"\r\n" in raw_bytes:
        file_errors.append("File contains CRLF line endings (must use LF only).")

    ev_by_case = {e.request.case_id: e for e in evidences}
    seen_case_ids: set[str] = set()
    row_results: list[RowValidationResult] = []

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != EXPECTED_CSV_HEADER:
            file_errors.append(f"Header mismatch: got {reader.fieldnames}, expected {EXPECTED_CSV_HEADER}.")
        rows = list(reader)

    for row in rows:
        cid = (row.get("case_id") or "").strip()
        if cid in seen_case_ids:
            file_errors.append(f"Duplicate case_id in CSV: {cid!r}.")
        seen_case_ids.add(cid)
        ev = ev_by_case.get(cid)
        if ev is None:
            file_errors.append(f"Unexpected case_id not in input requests: {cid!r}.")
            continue
        row_results.append(validate_output_row(row, ev))

    missing_ids = sorted(set(ev_by_case.keys()) - seen_case_ids)
    if missing_ids:
        file_errors.append(f"Missing {len(missing_ids)} case_id(s), e.g. {missing_ids[:5]}.")
    if len(rows) != len(evidences):
        file_errors.append(f"Row count mismatch: got {len(rows)}, expected {len(evidences)}.")

    passed = (len(file_errors) == 0) and all(r.passed for r in row_results)
    return FileValidationResult(
        csv_path=str(path),
        passed=passed,
        row_count=len(rows),
        file_errors=tuple(file_errors),
        row_results=tuple(row_results),
    )
