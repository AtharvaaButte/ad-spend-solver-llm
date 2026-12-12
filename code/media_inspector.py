"""Selective, cached multimodal media inspector for ad creative assets.

Inspects ``dataset/media/`` assets (single ``.jpg`` images, ``\\n``-delimited
carousel image sequences, and ``.mp4`` videos) only when a case involves
creative, A/B comparison, video-segment, or peer-benchmark analysis.
Caches inspection outputs in memory and on disk keyed by file SHA-256 and
prompt version so unchanged assets are never re-analyzed unnecessarily.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from PIL import Image

from data_loader import AdRecord, CaseEvidence, VideoSegmentRecord
from llm_client import (
    ProviderConfig,
    call_gemini_generate_content,
    call_openai_compatible_chat,
    invoke_json_with_fallback,
    resolve_provider_chain,
)

MEDIA_INSPECTOR_PROMPT_VERSION = "media_v1.0"

_CREATIVE_QUESTION_RE = re.compile(
    r"\b(?:video|videos|image|images|photo|photos|still|stills|carousel|opening|opener|"
    r"timestamp|timestamps|scene|scenes|shot|shots|frame|frames|visual|visuals|"
    r"ad copy|headline|headlines|cta|caption|captions|button|borrow|parlour|cup|cups|"
    r"two-cup|single-cup|new ad|new creative|creative edit|opening edit)\b",
    re.IGNORECASE,
)
_PEER_QUESTION_RE = re.compile(
    r"\b(?:peer|competitor|borrow|meesho|dunkin|benchmark|new ad|new creative)\b",
    re.IGNORECASE,
)

_MEDIA_SYSTEM_PROMPT = (
    "You are an advertising creative analyst. Inspect ONLY what is visibly or "
    "audibly present in the provided image(s) or video alongside the ad copy and "
    "video segment metrics. Return strict JSON with keys: "
    "visual_summary (string), on_screen_text (array of strings), "
    "opening_hook (string), timeline_segments (array of objects with start_ts, "
    "end_ts, scene_description, on_screen_text), carousel_slides (array of "
    "objects with slide_index, description, on_screen_text), and "
    "creative_cues (array of strings). Never invent unverified details."
)


@dataclass(frozen=True)
class MediaUsageRecord:
    ad_id: str
    media_key: str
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


@dataclass(frozen=True)
class MediaNeedAssessment:
    should_inspect: bool
    reasons: tuple[str, ...]
    target_ad_ids: tuple[str, ...]
    include_peer_ads: bool


@dataclass(frozen=True)
class MediaInspectionResult:
    ad_id: str
    media_type: Literal["text_only", "image", "carousel", "video"]
    media_relative_paths: tuple[str, ...]
    content_hash: str
    prompt_version: str
    analysis_source: Literal["multimodal_llm", "deterministic_metadata_only", "cache"]
    dimensions: tuple[tuple[int, int], ...]
    video_duration_ms: int | None
    visual_summary: str
    on_screen_text: tuple[str, ...]
    opening_hook: str
    timeline_segments: tuple[dict[str, Any], ...]
    carousel_slides: tuple[dict[str, Any], ...]
    creative_cues: tuple[str, ...]
    segment_metrics_summary: tuple[str, ...]
    error: str | None = None

    def to_prompt_dict(self) -> dict[str, Any]:
        return {
            "ad_id": self.ad_id,
            "media_type": self.media_type,
            "media_relative_paths": list(self.media_relative_paths),
            "analysis_source": self.analysis_source,
            "video_duration_ms": self.video_duration_ms,
            "visual_summary": self.visual_summary,
            "on_screen_text": list(self.on_screen_text),
            "opening_hook": self.opening_hook,
            "timeline_segments": list(self.timeline_segments),
            "carousel_slides": list(self.carousel_slides),
            "creative_cues": list(self.creative_cues),
            "segment_metrics_summary": list(self.segment_metrics_summary),
        }


def _default_cache_path() -> Path:
    env_path = os.environ.get("ORCHESTRATE_MEDIA_CACHE_PATH")
    if env_path:
        return Path(env_path).resolve()
    return (Path(__file__).resolve().parent / ".cache" / "media_cache.json").resolve()


def _format_ms(ms: int) -> str:
    total_sec = ms / 1000.0
    mins = int(total_sec // 60)
    secs = total_sec - mins * 60
    if abs(secs - round(secs)) < 1e-6:
        return f"{mins:02d}:{int(round(secs)):02d}"
    return f"{mins:02d}:{secs:04.1f}"


def _parse_mp4_duration_ms(mp4_path: Path) -> int | None:
    """Extract duration in milliseconds from an MP4 mvhd atom without external binaries."""
    try:
        data = mp4_path.read_bytes()
    except OSError:
        return None
    idx = data.find(b"mvhd")
    if idx < 0 or idx + 24 > len(data):
        return None
    version = data[idx + 4]
    if version == 0 and idx + 24 <= len(data):
        timescale, duration = struct.unpack(">II", data[idx + 16 : idx + 24])
    elif version == 1 and idx + 36 <= len(data):
        timescale = struct.unpack(">I", data[idx + 24 : idx + 28])[0]
        duration = struct.unpack(">Q", data[idx + 28 : idx + 36])[0]
    else:
        return None
    if timescale <= 0:
        return None
    return int(round(1000.0 * duration / timescale))


def _inspect_image_dimensions(img_path: Path) -> tuple[int, int] | None:
    try:
        with Image.open(img_path) as im:
            return im.size
    except Exception:
        return None


def _hash_media_files(paths: tuple[Path, ...], ad: AdRecord) -> str:
    h = hashlib.sha256()
    h.update(ad.ad_id.encode("utf-8"))
    h.update((ad.ad_copy or "").encode("utf-8"))
    h.update((ad.cta or "").encode("utf-8"))
    for p in paths:
        h.update(p.name.encode("utf-8"))
        if p.is_file():
            stat = p.stat()
            h.update(f"{stat.st_size}:{int(stat.st_mtime_ns)}".encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()


def _summarize_video_segments(segments: tuple[VideoSegmentRecord, ...]) -> tuple[str, ...]:
    lines: list[str] = []
    for seg in segments:
        start_ts = _format_ms(seg.segment_start_ms)
        end_ts = _format_ms(seg.segment_end_ms)
        ctr_pct = (
            round(100.0 * seg.cta_clicks / seg.playbacks_at_start, 2)
            if seg.cta_clicks is not None and seg.playbacks_at_start > 0
            else None
        )
        lines.append(
            f"{seg.segment_report_id} [{start_ts}-{end_ts}]: "
            f"playbacks {seg.playbacks_at_start}->{seg.playbacks_at_end}, "
            f"cta_clicks={seg.cta_clicks}"
            + (f" ({ctr_pct}% of segment starts)" if ctr_pct is not None else "")
        )
    return tuple(lines)


def assess_media_needs(ev: CaseEvidence) -> MediaNeedAssessment:
    """Decide whether and which ad media assets require multimodal inspection."""
    q_text = ev.request.question
    reasons: list[str] = []

    has_ab = bool(ev.ab_tests)
    has_vsm = any(d.video_segments for d in ev.deliveries)
    has_creative_kw = bool(_CREATIVE_QUESTION_RE.search(q_text))
    has_creative_limit = any(
        any(w in lim.reason.lower() for w in ("caption", "motion", "video", "image", "parlour", "copy"))
        for lim in ev.all_visible_ad_limits
    )
    include_peer = bool(_PEER_QUESTION_RE.search(q_text))

    if has_ab:
        reasons.append("Case includes completed ab_tests comparisons.")
    if has_vsm:
        reasons.append("Case includes video_segment_metrics requiring timestamp/scene context.")
    if has_creative_kw:
        reasons.append("Request question references creative, visual, copy, or test elements.")
    if has_creative_limit:
        reasons.append("Active/visible ad_limits mention creative/placement constraints.")

    if not reasons:
        return MediaNeedAssessment(
            should_inspect=False,
            reasons=(),
            target_ad_ids=(),
            include_peer_ads=False,
        )

    target_ids: list[str] = []
    seen: set[str] = set()
    for d in ev.deliveries:
        if d.ad_id not in seen:
            seen.add(d.ad_id)
            target_ids.append(d.ad_id)
    if include_peer:
        for peer_ad in ev.peer_evidence.ads:
            if peer_ad.ad_id not in seen:
                seen.add(peer_ad.ad_id)
                target_ids.append(peer_ad.ad_id)

    return MediaNeedAssessment(
        should_inspect=True,
        reasons=tuple(reasons),
        target_ad_ids=tuple(target_ids),
        include_peer_ads=include_peer,
    )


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


class MediaInspector:
    """Selective, disk- and memory-cached multimodal creative inspector."""

    def __init__(
        self,
        *,
        cache_path: str | Path | None = None,
        offline_mode: bool | None = None,
        provider: str | None = None,
        gemini_model: str | None = None,
        openai_model: str | None = None,
        timeout_sec: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        self.cache_path = Path(cache_path).resolve() if cache_path else _default_cache_path()
        if offline_mode is None:
            self.offline_mode = os.environ.get("ORCHESTRATE_OFFLINE_MODE", "").strip() == "1"
        else:
            self.offline_mode = offline_mode
        self.provider_pref = provider
        self.gemini_model = gemini_model or os.environ.get("ORCHESTRATE_MEDIA_MODEL", "gemini-3.5-flash-lite")
        self.openai_model = openai_model or os.environ.get("ORCHESTRATE_OPENAI_VISION_MODEL", "gpt-4o-mini")
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self._memory_cache: dict[str, dict[str, Any]] = {}
        self.usage_records: list[MediaUsageRecord] = []
        self._load_disk_cache()

    def _load_disk_cache(self) -> None:
        if self.cache_path.is_file():
            try:
                loaded = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._memory_cache = loaded
            except (OSError, json.JSONDecodeError):
                self._memory_cache = {}

    def _save_disk_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.cache_path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(self._memory_cache, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, self.cache_path)

    def _vision_provider_chain(self, *, is_video: bool) -> list[ProviderConfig]:
        chain = resolve_provider_chain(
            purpose="media",
            preferred_provider=self.provider_pref,
            offline_mode=self.offline_mode,
        )
        resolved: list[ProviderConfig] = []
        for cfg in chain:
            if cfg.provider == "gemini":
                resolved.append(
                    ProviderConfig(
                        provider="gemini",
                        api_key=cfg.api_key,
                        model=self.gemini_model,
                        endpoint=f"https://generativelanguage.googleapis.com/v1beta/models/{self.gemini_model}:generateContent",
                    )
                )
            elif cfg.provider == "openai":
                if is_video:
                    continue
                resolved.append(
                    ProviderConfig(
                        provider="openai",
                        api_key=cfg.api_key,
                        model=self.openai_model,
                        endpoint=cfg.endpoint,
                    )
                )
            elif cfg.provider in ("openrouter", "groq"):
                # OpenAI-compatible vision endpoints handle images/carousels; skip raw .mp4 bytes.
                if is_video:
                    continue
                resolved.append(cfg)
        return resolved

    def _call_provider_media(
        self,
        cfg: ProviderConfig,
        ad: AdRecord,
        media_type: str,
        segment_lines: tuple[str, ...],
        timeout_sec: float,
    ) -> tuple[dict[str, Any], int, int]:
        if cfg.provider == "gemini":
            parts: list[dict[str, Any]] = []
            for idx, path in enumerate(ad.media_paths, start=1):
                suffix = path.suffix.lower()
                mime = "video/mp4" if suffix == ".mp4" else "image/jpeg"
                b64 = base64.b64encode(path.read_bytes()).decode("ascii")
                if media_type == "carousel":
                    parts.append({"text": f"Carousel slide {idx} ({path.name}):"})
                parts.append({"inlineData": {"mimeType": mime, "data": b64}})
            context_text = (
                f"Ad ID: {ad.ad_id}\n"
                f"Brand: {ad.brand} ({ad.ad_source})\n"
                f"Media type: {media_type}\n"
                f"Ad copy: {ad.ad_copy or ''}\n"
                f"CTA button: {ad.cta or ''}\n"
                + ("Video segment telemetry:\n" + "\n".join(segment_lines) if segment_lines else "")
            )
            parts.append({"text": context_text})
            return call_gemini_generate_content(cfg, _MEDIA_SYSTEM_PROMPT, parts, timeout_sec)

        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Ad ID: {ad.ad_id}\nBrand: {ad.brand} ({ad.ad_source})\n"
                    f"Media type: {media_type}\nAd copy: {ad.ad_copy or ''}\n"
                    f"CTA button: {ad.cta or ''}"
                ),
            }
        ]
        for path in ad.media_paths:
            if path.suffix.lower() == ".mp4":
                continue
            b64 = base64.b64encode(path.read_bytes()).decode("ascii")
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                }
            )
        return call_openai_compatible_chat(cfg, _MEDIA_SYSTEM_PROMPT, content, timeout_sec, json_mode=True)

    def inspect_ad(
        self,
        ad: AdRecord,
        *,
        video_segments: tuple[VideoSegmentRecord, ...] = (),
    ) -> MediaInspectionResult:
        """Inspect a single ad's creative asset(s) using cache + multimodal LLM when configured."""
        paths = ad.media_paths
        seg_lines = _summarize_video_segments(video_segments)

        if not paths:
            return MediaInspectionResult(
                ad_id=ad.ad_id,
                media_type="text_only",
                media_relative_paths=(),
                content_hash=hashlib.sha256((ad.ad_copy or "").encode("utf-8")).hexdigest(),
                prompt_version=MEDIA_INSPECTOR_PROMPT_VERSION,
                analysis_source="deterministic_metadata_only",
                dimensions=(),
                video_duration_ms=None,
                visual_summary=f"Text-only ad ({ad.brand}); copy: {ad.ad_copy or ''}",
                on_screen_text=(),
                opening_hook="",
                timeline_segments=(),
                carousel_slides=(),
                creative_cues=(f"CTA: {ad.cta}" if ad.cta else "No CTA button",),
                segment_metrics_summary=seg_lines,
            )

        is_video = any(p.suffix.lower() == ".mp4" for p in paths)
        media_type: Literal["image", "carousel", "video"] = (
            "video" if is_video else ("carousel" if len(paths) > 1 else "image")
        )
        dims = tuple(
            d for d in (_inspect_image_dimensions(p) for p in paths if p.suffix.lower() != ".mp4") if d is not None
        )
        dur_ms = _parse_mp4_duration_ms(paths[0]) if is_video else None
        content_hash = _hash_media_files(paths, ad)
        cache_key = f"{ad.ad_id}:{content_hash}:{MEDIA_INSPECTOR_PROMPT_VERSION}"

        cached_entry = self._memory_cache.get(cache_key)
        if cached_entry is not None:
            self.usage_records.append(
                MediaUsageRecord(
                    ad_id=ad.ad_id,
                    media_key=cache_key,
                    provider="cache",
                    model=cached_entry.get("model", "cache"),
                    prompt_version=MEDIA_INSPECTOR_PROMPT_VERSION,
                    input_tokens=0,
                    output_tokens=0,
                    cached=True,
                    latency_ms=0,
                )
            )
            return MediaInspectionResult(
                ad_id=ad.ad_id,
                media_type=media_type,
                media_relative_paths=ad.media_relative_paths,
                content_hash=content_hash,
                prompt_version=MEDIA_INSPECTOR_PROMPT_VERSION,
                analysis_source="cache",
                dimensions=dims,
                video_duration_ms=dur_ms,
                visual_summary=cached_entry.get("visual_summary", ""),
                on_screen_text=tuple(cached_entry.get("on_screen_text", ())),
                opening_hook=cached_entry.get("opening_hook", ""),
                timeline_segments=tuple(cached_entry.get("timeline_segments", ())),
                carousel_slides=tuple(cached_entry.get("carousel_slides", ())),
                creative_cues=tuple(cached_entry.get("creative_cues", ())),
                segment_metrics_summary=seg_lines,
            )

        provider_chain = self._vision_provider_chain(is_video=is_video)
        err_msg: str | None = None
        if provider_chain:
            fb_result = invoke_json_with_fallback(
                provider_chain,
                lambda cfg, t_sec: self._call_provider_media(cfg, ad, media_type, seg_lines, t_sec),
                timeout_sec=self.timeout_sec,
                max_retries=self.max_retries,
            )
            for att in fb_result.attempts:
                self.usage_records.append(
                    MediaUsageRecord(
                        ad_id=ad.ad_id,
                        media_key=cache_key,
                        provider=att.provider,
                        model=att.model,
                        prompt_version=MEDIA_INSPECTOR_PROMPT_VERSION,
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
                parsed = fb_result.parsed_json
                cache_obj = {
                    "model": fb_result.model or "",
                    "provider": fb_result.provider,
                    "visual_summary": str(parsed.get("visual_summary", "")),
                    "on_screen_text": list(parsed.get("on_screen_text", [])),
                    "opening_hook": str(parsed.get("opening_hook", "")),
                    "timeline_segments": list(parsed.get("timeline_segments", [])),
                    "carousel_slides": list(parsed.get("carousel_slides", [])),
                    "creative_cues": list(parsed.get("creative_cues", [])),
                }
                self._memory_cache[cache_key] = cache_obj
                self._save_disk_cache()
                return MediaInspectionResult(
                    ad_id=ad.ad_id,
                    media_type=media_type,
                    media_relative_paths=ad.media_relative_paths,
                    content_hash=content_hash,
                    prompt_version=MEDIA_INSPECTOR_PROMPT_VERSION,
                    analysis_source="multimodal_llm",
                    dimensions=dims,
                    video_duration_ms=dur_ms,
                    visual_summary=cache_obj["visual_summary"],
                    on_screen_text=tuple(cache_obj["on_screen_text"]),
                    opening_hook=cache_obj["opening_hook"],
                    timeline_segments=tuple(cache_obj["timeline_segments"]),
                    carousel_slides=tuple(cache_obj["carousel_slides"]),
                    creative_cues=tuple(cache_obj["creative_cues"]),
                    segment_metrics_summary=seg_lines,
                )
            failed_msgs = [a.error_summary for a in fb_result.attempts if a.error_summary]
            err_msg = "; ".join(failed_msgs[-2:]) if failed_msgs else "Multimodal inspection failed."
        elif is_video and not self.offline_mode and resolve_provider_chain(purpose="media", preferred_provider=self.provider_pref):
            err_msg = "Configured multimodal providers do not support direct .mp4 video bytes."

        # Deterministic metadata-only fallback (never fabricates visual details).
        cues = [f"CTA: {ad.cta or 'None'}", f"Assets: {len(paths)} file(s)"]
        if dur_ms is not None:
            cues.append(f"Duration: {_format_ms(dur_ms)} ({dur_ms} ms)")
        if dims:
            cues.append(f"Dimensions: {dims[0][0]}x{dims[0][1]}")
        return MediaInspectionResult(
            ad_id=ad.ad_id,
            media_type=media_type,
            media_relative_paths=ad.media_relative_paths,
            content_hash=content_hash,
            prompt_version=MEDIA_INSPECTOR_PROMPT_VERSION,
            analysis_source="deterministic_metadata_only",
            dimensions=dims,
            video_duration_ms=dur_ms,
            visual_summary=(
                f"{media_type.capitalize()} asset ({', '.join(p.name for p in paths)}); "
                f"visual frame inspection unavailable offline. Copy: {ad.ad_copy or ''}"
            ),
            on_screen_text=(),
            opening_hook="",
            timeline_segments=(),
            carousel_slides=(),
            creative_cues=tuple(cues),
            segment_metrics_summary=seg_lines,
            error=err_msg,
        )

    def inspect_case_media(self, ev: CaseEvidence) -> tuple[MediaNeedAssessment, dict[str, MediaInspectionResult]]:
        """Inspect only the media assets warranted by the request."""
        need = assess_media_needs(ev)
        if not need.should_inspect:
            return need, {}

        segments_by_ad: dict[str, tuple[VideoSegmentRecord, ...]] = {}
        for d in ev.deliveries:
            if d.video_segments and d.ad_id not in segments_by_ad:
                segments_by_ad[d.ad_id] = d.video_segments

        all_ads: dict[str, AdRecord] = dict(ev.ads_by_id)
        for peer_ad in ev.peer_evidence.ads:
            all_ads.setdefault(peer_ad.ad_id, peer_ad)

        results: dict[str, MediaInspectionResult] = {}
        for ad_id in need.target_ad_ids:
            ad = all_ads.get(ad_id)
            if ad is None:
                continue
            results[ad_id] = self.inspect_ad(ad, video_segments=segments_by_ad.get(ad_id, ()))
        return need, results
