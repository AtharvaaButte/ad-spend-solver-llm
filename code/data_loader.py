"""Read-only dataset loader and cutoff-safe evidence builder.

Loads marketing requests, campaign briefs, and all eight SQLite databases under
``dataset/`` using read-only SQLite URI connections, then builds a traceable
``CaseEvidence`` bundle per request that strictly enforces ``as_of`` cutoffs.
"""

from __future__ import annotations

import csv
import os
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence

AvailabilityStatus = Literal["confirmed", "pending", "unavailable"]
LimitTimingStatus = Literal["active", "future_effective"]
AdSource = Literal["campaign", "peer"]

SQLITE_FILES: dict[str, str] = {
    "ab_tests": "ab_tests.sqlite",
    "ad_limits": "ad_limits.sqlite",
    "ads": "ads.sqlite",
    "case_scopes": "case_scopes.sqlite",
    "delivery_report": "delivery_report.sqlite",
    "outcome_reports": "outcome_reports.sqlite",
    "secondary_reports": "secondary_reports.sqlite",
    "video_segment_metrics": "video_segment_metrics.sqlite",
}

_CAMPAIGN_ID_RE = re.compile(r"Campaign ID\*\*?\s*`([^`]+)`")


def resolve_dataset_dir(dataset_dir: str | Path | None = None) -> Path:
    """Resolve the dataset directory from explicit arg, env var, or repo root."""
    if dataset_dir is not None:
        return Path(dataset_dir).resolve()
    env_dir = os.environ.get("ORCHESTRATE_DATASET_DIR")
    if env_dir:
        return Path(env_dir).resolve()
    return (Path(__file__).resolve().parent.parent / "dataset").resolve()


def _open_readonly_sqlite(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite database strictly in read-only URI mode."""
    if not db_path.is_file():
        raise FileNotFoundError(f"SQLite database not found: {db_path}")
    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _parse_optional_float(value: str | float | int | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = value.strip()
    return float(text) if text else None


def _parse_optional_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    text = str(value).strip()
    return int(text) if text else None


def _is_on_or_before(date_str: str | None, cutoff: str) -> bool:
    """Return True only when a non-empty ISO-8601 date is <= cutoff."""
    if not date_str:
        return False
    return date_str <= cutoff


def _split_media_paths(raw_media_path: str | None, dataset_dir: Path) -> tuple[tuple[Path, ...], tuple[str, ...], tuple[str, ...]]:
    """Split single or newline-delimited carousel media paths and check existence."""
    if not raw_media_path or not raw_media_path.strip():
        return (), (), ()
    rel_paths = tuple(line.strip() for line in raw_media_path.splitlines() if line.strip())
    resolved: list[Path] = []
    missing: list[str] = []
    for rel in rel_paths:
        candidate = (dataset_dir / rel).resolve()
        if candidate.is_file():
            resolved.append(candidate)
        else:
            missing.append(rel)
    return tuple(resolved), rel_paths, tuple(missing)


@dataclass(frozen=True)
class MarketingRequest:
    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: float | None
    incentive_cost_usd: float | None
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float
    source_table: str
    record_id: str


@dataclass(frozen=True)
class CampaignBrief:
    campaign_id: str
    title: str
    filename: str
    content: str
    source_table: str = "campaign_briefs"
    record_id: str = ""


@dataclass(frozen=True)
class ScopeRecord:
    scope_id: str
    case_id: str | None
    country: str
    region: str | None
    audience: str
    platform: str
    channel: str
    device: str | None
    os: str | None
    language: str | None
    age_band: str | None
    eligible: bool | None
    max_spend_usd: float | None
    is_peer: bool
    source_table: str = "case_scopes"
    record_id: str = ""


@dataclass(frozen=True)
class AdRecord:
    ad_id: str
    campaign_id: str
    ad_copy: str | None
    cta: str | None
    media_path: str
    media_paths: tuple[Path, ...]
    media_relative_paths: tuple[str, ...]
    missing_media_paths: tuple[str, ...]
    ad_source: AdSource
    brand: str
    source_table: str = "ads"
    record_id: str = ""


@dataclass(frozen=True)
class AdLimitRecord:
    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: float | None
    remaining_capacity: int | None
    effective_on: str
    reported_on: str
    reason: str
    timing_status: LimitTimingStatus
    source_table: str = "ad_limits"
    record_id: str = ""


@dataclass(frozen=True)
class OutcomeReportRecord:
    report_id: str
    delivery_id: str
    event: str
    stage: Literal["funnel", "outcome"]
    count: int | None
    reported_on: str
    settles_on: str | None
    measurement_definition: str | None
    availability_status: AvailabilityStatus
    settles_by_deadline: bool | None
    source_table: str = "outcome_reports"
    record_id: str = ""


@dataclass(frozen=True)
class SecondaryReportRecord:
    report_id: str
    delivery_id: str
    metric: str
    numerator: int | None
    denominator: int | None
    window_days: int
    reported_on: str
    settles_on: str | None
    availability_status: AvailabilityStatus
    settles_by_deadline: bool | None
    source_table: str = "secondary_reports"
    record_id: str = ""


@dataclass(frozen=True)
class VideoSegmentRecord:
    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: int | None
    reported_on: str
    source_table: str = "video_segment_metrics"
    record_id: str = ""


@dataclass(frozen=True)
class DeliveryBundle:
    delivery_id: str
    scope_id: str
    ad_id: str
    delivery_date: str
    impressions: int
    clicks: int
    interactions: int | None
    video_starts: int | None
    spend_usd: float
    outcomes_by_event: dict[str, OutcomeReportRecord]
    all_visible_outcomes: tuple[OutcomeReportRecord, ...]
    secondary_by_metric: dict[str, SecondaryReportRecord]
    all_visible_secondary: tuple[SecondaryReportRecord, ...]
    video_segments: tuple[VideoSegmentRecord, ...]
    excluded_future_report_ids: tuple[str, ...]
    source_table: str = "delivery_report"
    record_id: str = ""


@dataclass(frozen=True)
class ABTestArm:
    comparison_id: str
    arm_id: str
    delivery_ids: tuple[str, ...]
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: str
    source_table: str = "ab_tests"
    record_id: str = ""


@dataclass(frozen=True)
class ABTestRecord:
    comparison_id: str
    reported_on: str
    arms: tuple[ABTestArm, ...]
    source_table: str = "ab_tests"
    record_id: str = ""


@dataclass(frozen=True)
class PeerEvidenceBundle:
    ads: tuple[AdRecord, ...]
    scopes: tuple[ScopeRecord, ...]
    deliveries: tuple[DeliveryBundle, ...]


@dataclass(frozen=True)
class CaseEvidence:
    """Cutoff-safe, fully traceable evidence bundle for one marketing request."""

    request: MarketingRequest
    brief: CampaignBrief | None
    scopes: tuple[ScopeRecord, ...]
    eligible_scopes: tuple[ScopeRecord, ...]
    ineligible_scopes: tuple[ScopeRecord, ...]
    deliveries: tuple[DeliveryBundle, ...]
    deliveries_by_scope_ad: dict[tuple[str, str], tuple[DeliveryBundle, ...]]
    campaign_ads: tuple[AdRecord, ...]
    ads_by_id: dict[str, AdRecord]
    active_ad_limits: dict[tuple[str, str], AdLimitRecord]
    future_ad_limits: dict[tuple[str, str], tuple[AdLimitRecord, ...]]
    all_visible_ad_limits: tuple[AdLimitRecord, ...]
    ab_tests: tuple[ABTestRecord, ...]
    peer_evidence: PeerEvidenceBundle
    excluded_future_counts: dict[str, int] = field(default_factory=dict)

    def get_scope(self, scope_id: str) -> ScopeRecord | None:
        for scope in self.scopes:
            if scope.scope_id == scope_id:
                return scope
        return None

    def get_deliveries(self, scope_id: str, ad_id: str) -> tuple[DeliveryBundle, ...]:
        return self.deliveries_by_scope_ad.get((scope_id, ad_id), ())

    def get_active_ad_limit(self, scope_id: str, ad_id: str) -> AdLimitRecord | None:
        return self.active_ad_limits.get((scope_id, ad_id))

    def get_future_ad_limits(self, scope_id: str, ad_id: str) -> tuple[AdLimitRecord, ...]:
        return self.future_ad_limits.get((scope_id, ad_id), ())


def _classify_outcome_report(
    row: sqlite3.Row,
    as_of: str,
    decision_deadline: str,
) -> OutcomeReportRecord:
    """Classify a pre-cutoff outcome_reports row as confirmed, pending, or unavailable."""
    count = _parse_optional_int(row["count"])
    settles_on: str | None = row["settles_on"]
    settles_by_deadline: bool | None = None
    if settles_on:
        settles_by_deadline = settles_on <= decision_deadline

    if settles_on and settles_on > as_of:
        status: AvailabilityStatus = "pending"
    elif count is None:
        status = "pending" if settles_on else "unavailable"
    else:
        status = "confirmed"

    return OutcomeReportRecord(
        report_id=row["report_id"],
        delivery_id=row["delivery_id"],
        event=row["event"],
        stage=row["stage"],
        count=count,
        reported_on=row["reported_on"],
        settles_on=settles_on,
        measurement_definition=row["measurement_definition"],
        availability_status=status,
        settles_by_deadline=settles_by_deadline,
        record_id=row["report_id"],
    )


def _classify_secondary_report(
    row: sqlite3.Row,
    as_of: str,
    decision_deadline: str,
) -> SecondaryReportRecord:
    """Classify a pre-cutoff secondary_reports row as confirmed, pending, or unavailable."""
    numerator = _parse_optional_int(row["numerator"])
    denominator = _parse_optional_int(row["denominator"])
    settles_on: str | None = row["settles_on"]
    settles_by_deadline: bool | None = None
    if settles_on:
        settles_by_deadline = settles_on <= decision_deadline

    if settles_on and settles_on > as_of:
        status: AvailabilityStatus = "pending"
    elif numerator is None:
        status = "pending" if settles_on else "unavailable"
    elif denominator is None or denominator <= 0:
        status = "unavailable"
    else:
        status = "confirmed"

    return SecondaryReportRecord(
        report_id=row["report_id"],
        delivery_id=row["delivery_id"],
        metric=row["metric"],
        numerator=numerator,
        denominator=denominator,
        window_days=int(row["window_days"]),
        reported_on=row["reported_on"],
        settles_on=settles_on,
        availability_status=status,
        settles_by_deadline=settles_by_deadline,
        record_id=row["report_id"],
    )


class DatasetRepository:
    """In-memory, read-only index of the challenge CSVs, briefs, and SQLite tables."""

    def __init__(self, dataset_dir: str | Path | None = None) -> None:
        self.dataset_dir: Path = resolve_dataset_dir(dataset_dir)
        self.briefs_by_campaign: dict[str, CampaignBrief] = self._load_campaign_briefs()
        self.ads_by_id: dict[str, AdRecord] = {}
        self.ads_by_campaign: dict[str, list[AdRecord]] = defaultdict(list)
        self.scopes_by_id: dict[str, ScopeRecord] = {}
        self.scopes_by_case: dict[str, list[ScopeRecord]] = defaultdict(list)
        self.deliveries_by_id: dict[str, sqlite3.Row] = {}
        self.deliveries_by_scope: dict[str, list[sqlite3.Row]] = defaultdict(list)
        self.deliveries_by_ad: dict[str, list[sqlite3.Row]] = defaultdict(list)
        self.ad_limits_by_scope: dict[str, list[sqlite3.Row]] = defaultdict(list)
        self.outcomes_by_delivery: dict[str, list[sqlite3.Row]] = defaultdict(list)
        self.secondary_by_delivery: dict[str, list[sqlite3.Row]] = defaultdict(list)
        self.ab_tests_by_delivery: dict[str, list[sqlite3.Row]] = defaultdict(list)
        self.ab_tests_by_comparison: dict[str, list[sqlite3.Row]] = defaultdict(list)
        self.video_segments_by_delivery: dict[str, list[sqlite3.Row]] = defaultdict(list)
        self._load_sqlite_tables()

    def _load_campaign_briefs(self) -> dict[str, CampaignBrief]:
        briefs_dir = self.dataset_dir / "campaign_briefs"
        if not briefs_dir.is_dir():
            raise FileNotFoundError(f"Campaign briefs directory not found: {briefs_dir}")
        briefs: dict[str, CampaignBrief] = {}
        for md_path in sorted(briefs_dir.glob("*.md")):
            content = md_path.read_text(encoding="utf-8")
            match = _CAMPAIGN_ID_RE.search(content)
            if not match:
                continue
            campaign_id = match.group(1).strip()
            first_line = next((ln.lstrip("# ").strip() for ln in content.splitlines() if ln.strip()), md_path.stem)
            briefs[campaign_id] = CampaignBrief(
                campaign_id=campaign_id,
                title=first_line,
                filename=md_path.name,
                content=content,
                record_id=md_path.name,
            )
        return briefs

    def _fetch_all(self, key: str, table_name: str) -> list[sqlite3.Row]:
        db_path = self.dataset_dir / SQLITE_FILES[key]
        conn = _open_readonly_sqlite(db_path)
        try:
            return conn.execute(f'SELECT * FROM "{table_name}"').fetchall()
        finally:
            conn.close()

    def _load_sqlite_tables(self) -> None:
        for row in self._fetch_all("ads", "ads"):
            media_paths, rel_paths, missing_paths = _split_media_paths(row["media_path"], self.dataset_dir)
            ad = AdRecord(
                ad_id=row["ad_id"],
                campaign_id=row["campaign_id"],
                ad_copy=row["ad_copy"],
                cta=row["cta"],
                media_path=row["media_path"] or "",
                media_paths=media_paths,
                media_relative_paths=rel_paths,
                missing_media_paths=missing_paths,
                ad_source=row["ad_source"],
                brand=row["brand"],
                record_id=row["ad_id"],
            )
            self.ads_by_id[ad.ad_id] = ad
            self.ads_by_campaign[ad.campaign_id].append(ad)

        for row in self._fetch_all("case_scopes", "case_scopes"):
            eligible_raw = row["eligible"]
            eligible = None if eligible_raw is None else bool(eligible_raw)
            scope = ScopeRecord(
                scope_id=row["scope_id"],
                case_id=row["case_id"],
                country=row["country"],
                region=row["region"],
                audience=row["audience"],
                platform=row["platform"],
                channel=row["channel"],
                device=row["device"],
                os=row["os"],
                language=row["language"],
                age_band=row["age_band"],
                eligible=eligible,
                max_spend_usd=_parse_optional_float(row["max_spend_usd"]),
                is_peer=row["case_id"] is None,
                record_id=row["scope_id"],
            )
            self.scopes_by_id[scope.scope_id] = scope
            if scope.case_id is not None:
                self.scopes_by_case[scope.case_id].append(scope)

        for row in self._fetch_all("delivery_report", "delivery_report"):
            self.deliveries_by_id[row["delivery_id"]] = row
            self.deliveries_by_scope[row["scope_id"]].append(row)
            self.deliveries_by_ad[row["ad_id"]].append(row)

        for row in self._fetch_all("ad_limits", "ad_limits"):
            self.ad_limits_by_scope[row["scope_id"]].append(row)

        for row in self._fetch_all("outcome_reports", "outcome_reports"):
            self.outcomes_by_delivery[row["delivery_id"]].append(row)

        for row in self._fetch_all("secondary_reports", "secondary_reports"):
            self.secondary_by_delivery[row["delivery_id"]].append(row)

        for row in self._fetch_all("ab_tests", "ab_tests"):
            self.ab_tests_by_delivery[row["delivery_id"]].append(row)
            self.ab_tests_by_comparison[row["comparison_id"]].append(row)

        for row in self._fetch_all("video_segment_metrics", "video_segment_metrics"):
            self.video_segments_by_delivery[row["delivery_id"]].append(row)

    def load_requests(
        self,
        *,
        sample: bool = False,
        csv_path: str | Path | None = None,
    ) -> list[MarketingRequest]:
        """Load scored or sample marketing requests CSV into MarketingRequest objects."""
        if csv_path is not None:
            path = Path(csv_path).resolve()
        elif sample:
            env_sample = os.environ.get("ORCHESTRATE_SAMPLE_REQUESTS_FILE")
            path = Path(env_sample).resolve() if env_sample else self.dataset_dir / "sample_marketing_requests.csv"
        else:
            env_scored = os.environ.get("ORCHESTRATE_REQUESTS_FILE")
            path = Path(env_scored).resolve() if env_scored else self.dataset_dir / "marketing_requests.csv"

        if not path.is_file():
            raise FileNotFoundError(f"Requests CSV not found: {path}")

        requests: list[MarketingRequest] = []
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                requests.append(
                    MarketingRequest(
                        case_id=row["case_id"].strip(),
                        campaign_id=row["campaign_id"].strip(),
                        question=row["question"].strip(),
                        as_of=row["as_of"].strip(),
                        decision_deadline=row["decision_deadline"].strip(),
                        budget_usd=float(row["budget_usd"]),
                        objective=row["objective"].strip(),
                        success_event=row["success_event"].strip(),
                        outcome_value_usd=_parse_optional_float(row.get("outcome_value_usd")),
                        incentive_cost_usd=_parse_optional_float(row.get("incentive_cost_usd")),
                        secondary_metric=row["secondary_metric"].strip(),
                        secondary_operator=row["secondary_operator"].strip(),
                        secondary_limit_pct=float(row["secondary_limit_pct"]),
                        source_table=path.name,
                        record_id=row["case_id"].strip(),
                    )
                )
        return requests

    def _build_delivery_bundle(
        self,
        row: sqlite3.Row,
        as_of: str,
        decision_deadline: str,
        excluded_counts: dict[str, int],
    ) -> DeliveryBundle:
        delivery_id: str = row["delivery_id"]
        excluded_ids: list[str] = []

        # Filter reported_on <= as_of BEFORE selecting latest version per (delivery_id, event).
        visible_outcomes: list[OutcomeReportRecord] = []
        outcomes_by_event_candidates: dict[str, list[OutcomeReportRecord]] = defaultdict(list)
        for o_row in self.outcomes_by_delivery.get(delivery_id, ()):
            if not _is_on_or_before(o_row["reported_on"], as_of):
                excluded_counts["outcome_reports"] += 1
                excluded_ids.append(o_row["report_id"])
                continue
            rec = _classify_outcome_report(o_row, as_of, decision_deadline)
            visible_outcomes.append(rec)
            outcomes_by_event_candidates[rec.event].append(rec)

        outcomes_by_event: dict[str, OutcomeReportRecord] = {
            event: max(recs, key=lambda r: (r.reported_on, r.report_id))
            for event, recs in outcomes_by_event_candidates.items()
        }

        # Filter reported_on <= as_of BEFORE selecting latest version per (delivery_id, metric).
        visible_secondary: list[SecondaryReportRecord] = []
        secondary_candidates: dict[str, list[SecondaryReportRecord]] = defaultdict(list)
        for s_row in self.secondary_by_delivery.get(delivery_id, ()):
            if not _is_on_or_before(s_row["reported_on"], as_of):
                excluded_counts["secondary_reports"] += 1
                excluded_ids.append(s_row["report_id"])
                continue
            rec = _classify_secondary_report(s_row, as_of, decision_deadline)
            visible_secondary.append(rec)
            secondary_candidates[rec.metric].append(rec)

        secondary_by_metric: dict[str, SecondaryReportRecord] = {
            metric: max(recs, key=lambda r: (r.reported_on, r.report_id))
            for metric, recs in secondary_candidates.items()
        }

        visible_segments: list[VideoSegmentRecord] = []
        for v_row in self.video_segments_by_delivery.get(delivery_id, ()):
            if not _is_on_or_before(v_row["reported_on"], as_of):
                excluded_counts["video_segment_metrics"] += 1
                excluded_ids.append(v_row["segment_report_id"])
                continue
            visible_segments.append(
                VideoSegmentRecord(
                    segment_report_id=v_row["segment_report_id"],
                    delivery_id=delivery_id,
                    segment_start_ms=int(v_row["segment_start_ms"]),
                    segment_end_ms=int(v_row["segment_end_ms"]),
                    playbacks_at_start=int(v_row["playbacks_at_start"]),
                    playbacks_at_end=int(v_row["playbacks_at_end"]),
                    cta_clicks=_parse_optional_int(v_row["cta_clicks"]),
                    reported_on=v_row["reported_on"],
                    record_id=v_row["segment_report_id"],
                )
            )
        visible_segments.sort(key=lambda s: (s.segment_start_ms, s.segment_end_ms, s.segment_report_id))

        return DeliveryBundle(
            delivery_id=delivery_id,
            scope_id=row["scope_id"],
            ad_id=row["ad_id"],
            delivery_date=row["delivery_date"],
            impressions=int(row["impressions"]),
            clicks=int(row["clicks"]),
            interactions=_parse_optional_int(row["interactions"]),
            video_starts=_parse_optional_int(row["video_starts"]),
            spend_usd=float(row["spend_usd"]),
            outcomes_by_event=outcomes_by_event,
            all_visible_outcomes=tuple(sorted(visible_outcomes, key=lambda r: (r.reported_on, r.report_id))),
            secondary_by_metric=secondary_by_metric,
            all_visible_secondary=tuple(sorted(visible_secondary, key=lambda r: (r.reported_on, r.report_id))),
            video_segments=tuple(visible_segments),
            excluded_future_report_ids=tuple(sorted(excluded_ids)),
            record_id=delivery_id,
        )

    def _collect_ad_limits(
        self,
        scope_ids: Iterable[str],
        as_of: str,
        excluded_counts: dict[str, int],
    ) -> tuple[dict[tuple[str, str], AdLimitRecord], dict[tuple[str, str], tuple[AdLimitRecord, ...]], tuple[AdLimitRecord, ...]]:
        active_candidates: dict[tuple[str, str], list[AdLimitRecord]] = defaultdict(list)
        future_lists: dict[tuple[str, str], list[AdLimitRecord]] = defaultdict(list)
        all_visible: list[AdLimitRecord] = []

        for scope_id in scope_ids:
            for row in self.ad_limits_by_scope.get(scope_id, ()):
                if not _is_on_or_before(row["reported_on"], as_of):
                    excluded_counts["ad_limits"] += 1
                    continue
                is_active = _is_on_or_before(row["effective_on"], as_of)
                timing_status: LimitTimingStatus = "active" if is_active else "future_effective"
                rec = AdLimitRecord(
                    limit_id=row["limit_id"],
                    scope_id=row["scope_id"],
                    ad_id=row["ad_id"],
                    max_spend_usd=_parse_optional_float(row["max_spend_usd"]),
                    remaining_capacity=_parse_optional_int(row["remaining_capacity"]),
                    effective_on=row["effective_on"],
                    reported_on=row["reported_on"],
                    reason=row["reason"],
                    timing_status=timing_status,
                    record_id=row["limit_id"],
                )
                all_visible.append(rec)
                key = (rec.scope_id, rec.ad_id)
                if is_active:
                    active_candidates[key].append(rec)
                else:
                    future_lists[key].append(rec)

        active_limits = {
            key: max(recs, key=lambda r: (r.effective_on, r.reported_on, r.limit_id))
            for key, recs in active_candidates.items()
        }
        future_limits = {
            key: tuple(sorted(recs, key=lambda r: (r.effective_on, r.reported_on, r.limit_id)))
            for key, recs in future_lists.items()
        }
        all_visible.sort(key=lambda r: (r.scope_id, r.ad_id, r.effective_on, r.reported_on, r.limit_id))
        return active_limits, future_limits, tuple(all_visible)

    def _collect_ab_tests(
        self,
        delivery_ids: Iterable[str],
        as_of: str,
        excluded_counts: dict[str, int],
    ) -> tuple[ABTestRecord, ...]:
        comparison_ids: set[str] = set()
        for delivery_id in delivery_ids:
            for row in self.ab_tests_by_delivery.get(delivery_id, ()):
                comparison_ids.add(row["comparison_id"])

        tests: list[ABTestRecord] = []
        for comp_id in sorted(comparison_ids):
            comp_rows = self.ab_tests_by_comparison.get(comp_id, ())
            visible_rows = [r for r in comp_rows if _is_on_or_before(r["reported_on"], as_of)]
            excluded_counts["ab_tests"] += len(comp_rows) - len(visible_rows)
            if not visible_rows:
                continue

            by_arm: dict[str, list[sqlite3.Row]] = defaultdict(list)
            for r in visible_rows:
                by_arm[r["arm_id"]].append(r)

            arms: list[ABTestArm] = []
            for arm_id in sorted(by_arm.keys()):
                arm_rows = sorted(by_arm[arm_id], key=lambda r: r["delivery_id"])
                first = arm_rows[0]
                arms.append(
                    ABTestArm(
                        comparison_id=comp_id,
                        arm_id=arm_id,
                        delivery_ids=tuple(r["delivery_id"] for r in arm_rows),
                        assignment_method=first["assignment_method"],
                        changed_element=first["changed_element"],
                        held_fixed=first["held_fixed"],
                        reported_on=max(r["reported_on"] for r in arm_rows),
                        record_id=f"{comp_id}:{arm_id}",
                    )
                )
            tests.append(
                ABTestRecord(
                    comparison_id=comp_id,
                    reported_on=max(a.reported_on for a in arms),
                    arms=tuple(arms),
                    record_id=comp_id,
                )
            )
        return tuple(tests)

    def _collect_peer_evidence(
        self,
        campaign_id: str,
        as_of: str,
        decision_deadline: str,
        excluded_counts: dict[str, int],
    ) -> PeerEvidenceBundle:
        peer_ads = tuple(
            sorted(
                (ad for ad in self.ads_by_campaign.get(campaign_id, ()) if ad.ad_source == "peer"),
                key=lambda a: a.ad_id,
            )
        )
        peer_deliveries: list[DeliveryBundle] = []
        peer_scopes_map: dict[str, ScopeRecord] = {}
        seen_delivery_ids: set[str] = set()

        for ad in peer_ads:
            for d_row in self.deliveries_by_ad.get(ad.ad_id, ()):
                delivery_id = d_row["delivery_id"]
                if delivery_id in seen_delivery_ids:
                    continue
                seen_delivery_ids.add(delivery_id)
                if not _is_on_or_before(d_row["delivery_date"], as_of):
                    excluded_counts["peer_deliveries"] += 1
                    continue
                scope = self.scopes_by_id.get(d_row["scope_id"])
                if scope is not None:
                    peer_scopes_map[scope.scope_id] = scope
                peer_deliveries.append(self._build_delivery_bundle(d_row, as_of, decision_deadline, excluded_counts))

        peer_deliveries.sort(key=lambda d: d.delivery_id)
        peer_scopes = tuple(sorted(peer_scopes_map.values(), key=lambda s: s.scope_id))
        return PeerEvidenceBundle(ads=peer_ads, scopes=peer_scopes, deliveries=tuple(peer_deliveries))

    def build_case_evidence(self, request: MarketingRequest) -> CaseEvidence:
        """Build a cutoff-safe, traceable CaseEvidence object for one request."""
        excluded_counts: dict[str, int] = defaultdict(int)
        as_of = request.as_of
        deadline = request.decision_deadline

        scopes = tuple(sorted(self.scopes_by_case.get(request.case_id, ()), key=lambda s: s.scope_id))
        eligible_scopes = tuple(s for s in scopes if s.eligible is True)
        ineligible_scopes = tuple(s for s in scopes if s.eligible is not True)

        deliveries: list[DeliveryBundle] = []
        by_scope_ad: dict[tuple[str, str], list[DeliveryBundle]] = defaultdict(list)
        for scope in scopes:
            for d_row in self.deliveries_by_scope.get(scope.scope_id, ()):
                if not _is_on_or_before(d_row["delivery_date"], as_of):
                    excluded_counts["delivery_report"] += 1
                    continue
                bundle = self._build_delivery_bundle(d_row, as_of, deadline, excluded_counts)
                deliveries.append(bundle)
                by_scope_ad[(bundle.scope_id, bundle.ad_id)].append(bundle)

        deliveries.sort(key=lambda d: d.delivery_id)
        deliveries_by_scope_ad = {
            key: tuple(sorted(items, key=lambda d: (d.delivery_date, d.delivery_id)))
            for key, items in by_scope_ad.items()
        }

        campaign_ads = tuple(
            sorted(
                (ad for ad in self.ads_by_campaign.get(request.campaign_id, ()) if ad.ad_source == "campaign"),
                key=lambda a: a.ad_id,
            )
        )
        ads_by_id: dict[str, AdRecord] = {ad.ad_id: ad for ad in campaign_ads}
        for d in deliveries:
            if d.ad_id not in ads_by_id and d.ad_id in self.ads_by_id:
                ads_by_id[d.ad_id] = self.ads_by_id[d.ad_id]

        active_limits, future_limits, all_visible_limits = self._collect_ad_limits(
            (s.scope_id for s in scopes), as_of, excluded_counts
        )
        ab_tests = self._collect_ab_tests((d.delivery_id for d in deliveries), as_of, excluded_counts)
        peer_evidence = self._collect_peer_evidence(request.campaign_id, as_of, deadline, excluded_counts)

        return CaseEvidence(
            request=request,
            brief=self.briefs_by_campaign.get(request.campaign_id),
            scopes=scopes,
            eligible_scopes=eligible_scopes,
            ineligible_scopes=ineligible_scopes,
            deliveries=tuple(deliveries),
            deliveries_by_scope_ad=deliveries_by_scope_ad,
            campaign_ads=campaign_ads,
            ads_by_id=ads_by_id,
            active_ad_limits=active_limits,
            future_ad_limits=future_limits,
            all_visible_ad_limits=all_visible_limits,
            ab_tests=ab_tests,
            peer_evidence=peer_evidence,
            excluded_future_counts=dict(excluded_counts),
        )


def load_all_case_evidence(
    *,
    sample: bool = False,
    dataset_dir: str | Path | None = None,
    csv_path: str | Path | None = None,
) -> list[CaseEvidence]:
    """Load all requests and construct CaseEvidence bundles using one repository pass."""
    repo = DatasetRepository(dataset_dir=dataset_dir)
    requests = repo.load_requests(sample=sample, csv_path=csv_path)
    return [repo.build_case_evidence(req) for req in requests]
