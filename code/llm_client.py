"""Shared multi-provider REST LLM client with bounded timeouts, retries, and fallback.

Supports Gemini, Groq, and OpenRouter (plus optional OpenAI/Anthropic) using
environment variables only. Never hardcodes or logs API keys, and sanitizes
all exception strings before returning telemetry.
"""

from __future__ import annotations

import json
import os
import re
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

from dotenv import load_dotenv

load_dotenv()

DEFAULT_PROVIDER_CHAIN: tuple[str, ...] = ("gemini", "groq", "openrouter")
RETRYABLE_HTTP_STATUSES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
DEFAULT_TIMEOUT_SEC = 30.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_RETRY_BASE_SEC = 1.5
DEFAULT_MAX_RETRY_SLEEP_SEC = 10.0

_SECRET_ENV_KEYS = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GROQ_API_KEY",
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
)
_KEY_QUERY_RE = re.compile(r"([?&]key=)[^&\s\"']+", re.IGNORECASE)
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE)


@dataclass(frozen=True)
class ProviderConfig:
    provider: str
    api_key: str
    model: str
    endpoint: str


@dataclass(frozen=True)
class ProviderAttempt:
    provider: str
    model: str
    attempt: int
    status: str  # "ok" | "retryable_error" | "fatal_error" | "skipped"
    http_status: int | None
    input_tokens: int
    output_tokens: int
    latency_ms: int
    error_summary: str | None = None


@dataclass(frozen=True)
class FallbackLLMResult:
    parsed_json: dict[str, Any] | None
    provider: str | None
    model: str | None
    input_tokens: int
    output_tokens: int
    latency_ms: int
    attempts: tuple[ProviderAttempt, ...]


def sanitize_error_message(raw_message: str) -> str:
    """Redact API keys, query secrets, and bearer tokens from error strings."""
    cleaned = _KEY_QUERY_RE.sub(r"\1[REDACTED]", raw_message)
    cleaned = _BEARER_RE.sub(r"\1[REDACTED]", cleaned)
    for env_name in _SECRET_ENV_KEYS:
        secret = os.environ.get(env_name, "").strip()
        if secret and len(secret) >= 6:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned[:400]


def strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _read_float_env(name: str, default: float, *, minimum: float = 0.01, maximum: float = 120.0) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        return max(minimum, min(maximum, val))
    except ValueError:
        return default


def _read_int_env(name: str, default: int, *, minimum: int = 0, maximum: int = 5) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
        return max(minimum, min(maximum, val))
    except ValueError:
        return default


def resolve_provider_chain(
    *,
    purpose: str = "text",
    preferred_provider: str | None = None,
    model_override: str | None = None,
    offline_mode: bool = False,
) -> list[ProviderConfig]:
    """Build the ordered list of configured providers for text or multimodal calls."""
    if offline_mode:
        return []
    pref = (preferred_provider or os.environ.get("ORCHESTRATE_LLM_PROVIDER", "auto")).strip().lower()
    if pref == "offline":
        return []

    chain_env = os.environ.get("ORCHESTRATE_PROVIDER_CHAIN", "").strip()
    if chain_env:
        order = [p.strip().lower() for p in chain_env.split(",") if p.strip()]
    else:
        order = list(DEFAULT_PROVIDER_CHAIN)

    if pref not in ("", "auto"):
        if pref in order:
            order = [pref] + [p for p in order if p != pref]
        else:
            order = [pref] + order

    configs: list[ProviderConfig] = []
    seen: set[str] = set()
    for prov in order:
        if prov in seen:
            continue
        seen.add(prov)

        if prov == "gemini":
            key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
            if not key:
                continue
            default_model = (
                os.environ.get("ORCHESTRATE_MEDIA_MODEL", "gemini-3.5-flash-lite")
                if purpose == "media"
                else os.environ.get("ORCHESTRATE_GEMINI_MODEL", "gemini-3.5-flash-lite")
            )
            model = model_override if (model_override and pref == "gemini") else default_model
            configs.append(
                ProviderConfig(
                    provider="gemini",
                    api_key=key,
                    model=model,
                    endpoint=f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                )
            )
        elif prov == "groq":
            key = os.environ.get("GROQ_API_KEY", "").strip()
            if not key:
                continue
            if purpose == "media" and not os.environ.get("ORCHESTRATE_GROQ_VISION_MODEL"):
                continue
            default_model = (
                os.environ.get("ORCHESTRATE_GROQ_VISION_MODEL", "")
                if purpose == "media"
                else os.environ.get("ORCHESTRATE_GROQ_MODEL", "openai/gpt-oss-120b")
            )
            model = model_override if (model_override and pref == "groq") else default_model
            configs.append(
                ProviderConfig(
                    provider="groq",
                    api_key=key,
                    model=model,
                    endpoint="https://api.groq.com/openai/v1/chat/completions",
                )
            )
        elif prov == "openrouter":
            key = os.environ.get("OPENROUTER_API_KEY", "").strip()
            if not key:
                continue
            default_model = (
                os.environ.get("ORCHESTRATE_OPENROUTER_VISION_MODEL", "google/gemini-4-neon")
                if purpose == "media"
                else os.environ.get("ORCHESTRATE_OPENROUTER_MODEL", "google/gemini-4-neon")
            )
            model = model_override if (model_override and pref == "openrouter") else default_model
            configs.append(
                ProviderConfig(
                    provider="openrouter",
                    api_key=key,
                    model=model,
                    endpoint="https://openrouter.ai/api/v1/chat/completions",
                )
            )
        elif prov == "openai":
            key = os.environ.get("OPENAI_API_KEY", "").strip()
            if not key:
                continue
            default_model = (
                os.environ.get("ORCHESTRATE_OPENAI_VISION_MODEL", "gpt-4o-mini")
                if purpose == "media"
                else os.environ.get("ORCHESTRATE_OPENAI_MODEL", "gpt-4o-mini")
            )
            model = model_override if (model_override and pref == "openai") else default_model
            configs.append(
                ProviderConfig(
                    provider="openai",
                    api_key=key,
                    model=model,
                    endpoint="https://api.openai.com/v1/chat/completions",
                )
            )
        elif prov == "anthropic":
            key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
            if not key:
                continue
            default_model = os.environ.get("ORCHESTRATE_ANTHROPIC_MODEL", "claude-3-5-sonnet-latest")
            model = model_override if (model_override and pref == "anthropic") else default_model
            configs.append(
                ProviderConfig(
                    provider="anthropic",
                    api_key=key,
                    model=model,
                    endpoint="https://api.anthropic.com/v1/messages",
                )
            )

    return configs


def invoke_json_with_fallback(
    configs: list[ProviderConfig],
    call_fn: Callable[[ProviderConfig, float], tuple[dict[str, Any], int, int]],
    *,
    timeout_sec: float | None = None,
    max_retries: int | None = None,
    retry_base_sec: float | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> FallbackLLMResult:
    """Execute a structured JSON LLM call across providers with bounded retries."""
    eff_timeout = timeout_sec if timeout_sec is not None else _read_float_env("ORCHESTRATE_LLM_TIMEOUT_SEC", DEFAULT_TIMEOUT_SEC)
    eff_retries = max_retries if max_retries is not None else _read_int_env("ORCHESTRATE_LLM_MAX_RETRIES", DEFAULT_MAX_RETRIES)
    eff_base = retry_base_sec if retry_base_sec is not None else _read_float_env("ORCHESTRATE_RETRY_BASE_SEC", DEFAULT_RETRY_BASE_SEC, minimum=0.0, maximum=10.0)

    attempts: list[ProviderAttempt] = []

    for cfg in configs:
        for attempt_idx in range(eff_retries + 1):
            t0 = time.monotonic()
            try:
                parsed, in_tok, out_tok = call_fn(cfg, eff_timeout)
                latency = int((time.monotonic() - t0) * 1000)
                attempts.append(
                    ProviderAttempt(
                        provider=cfg.provider,
                        model=cfg.model,
                        attempt=attempt_idx + 1,
                        status="ok",
                        http_status=200,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        latency_ms=latency,
                    )
                )
                return FallbackLLMResult(
                    parsed_json=parsed,
                    provider=cfg.provider,
                    model=cfg.model,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    latency_ms=latency,
                    attempts=tuple(attempts),
                )
            except urllib.error.HTTPError as exc:
                latency = int((time.monotonic() - t0) * 1000)
                code = int(exc.code)
                msg = sanitize_error_message(f"HTTP {code}: {exc.reason}")
                retryable = code in RETRYABLE_HTTP_STATUSES
                attempts.append(
                    ProviderAttempt(
                        provider=cfg.provider,
                        model=cfg.model,
                        attempt=attempt_idx + 1,
                        status="retryable_error" if retryable else "fatal_error",
                        http_status=code,
                        input_tokens=0,
                        output_tokens=0,
                        latency_ms=latency,
                        error_summary=msg,
                    )
                )
                if not retryable or attempt_idx >= eff_retries:
                    break
                retry_after = 0.0
                if exc.headers:
                    ra_raw = exc.headers.get("Retry-After")
                    if ra_raw:
                        try:
                            retry_after = float(ra_raw)
                        except ValueError:
                            retry_after = 0.0
                delay = min(DEFAULT_MAX_RETRY_SLEEP_SEC, max(retry_after, eff_base * (2**attempt_idx)))
                if delay > 0:
                    sleep_fn(delay)
            except (TimeoutError, socket.timeout, urllib.error.URLError) as exc:
                latency = int((time.monotonic() - t0) * 1000)
                msg = sanitize_error_message(f"{type(exc).__name__}: {exc}")
                attempts.append(
                    ProviderAttempt(
                        provider=cfg.provider,
                        model=cfg.model,
                        attempt=attempt_idx + 1,
                        status="retryable_error",
                        http_status=None,
                        input_tokens=0,
                        output_tokens=0,
                        latency_ms=latency,
                        error_summary=msg,
                    )
                )
                if attempt_idx >= eff_retries:
                    break
                delay = min(DEFAULT_MAX_RETRY_SLEEP_SEC, eff_base * (2**attempt_idx))
                if delay > 0:
                    sleep_fn(delay)
            except (json.JSONDecodeError, KeyError, IndexError, TypeError, ValueError) as exc:
                latency = int((time.monotonic() - t0) * 1000)
                msg = sanitize_error_message(f"{type(exc).__name__}: {exc}")
                retryable = isinstance(exc, json.JSONDecodeError)
                attempts.append(
                    ProviderAttempt(
                        provider=cfg.provider,
                        model=cfg.model,
                        attempt=attempt_idx + 1,
                        status="retryable_error" if retryable else "fatal_error",
                        http_status=None,
                        input_tokens=0,
                        output_tokens=0,
                        latency_ms=latency,
                        error_summary=msg,
                    )
                )
                if not retryable or attempt_idx >= eff_retries:
                    break

    return FallbackLLMResult(
        parsed_json=None,
        provider=None,
        model=None,
        input_tokens=0,
        output_tokens=0,
        latency_ms=0,
        attempts=tuple(attempts),
    )


def post_json_request(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_sec: float,
) -> dict[str, Any]:
    """POST JSON payload and decode JSON response with bounded timeout."""
    req_headers = {"User-Agent": "OrchestrateAgent/1.0", **headers}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=req_headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        return json.loads(resp.read().decode("utf-8"))


def call_openai_compatible_chat(
    cfg: ProviderConfig,
    system_prompt: str,
    user_content: str | list[dict[str, Any]],
    timeout_sec: float,
    *,
    json_mode: bool = True,
) -> tuple[dict[str, Any], int, int]:
    """Invoke OpenAI-compatible chat completions (Groq, OpenRouter, OpenAI)."""
    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {cfg.api_key}",
    }
    if cfg.provider == "openrouter":
        headers["HTTP-Referer"] = "https://github.com/interviewstreet/hackerrank-orchestrate-december26"
        headers["X-Title"] = "HackerRank Orchestrate December 2026"

    payload: dict[str, Any] = {
        "model": cfg.model,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    }
    if json_mode and cfg.provider != "groq":
        payload["response_format"] = {"type": "json_object"}

    data = post_json_request(cfg.endpoint, payload, headers, timeout_sec)
    text = data["choices"][0]["message"]["content"]
    usage = data.get("usage", {})
    return (
        json.loads(strip_json_fences(text)),
        int(usage.get("prompt_tokens", 0)),
        int(usage.get("completion_tokens", 0)),
    )


def call_gemini_generate_content(
    cfg: ProviderConfig,
    system_prompt: str,
    user_parts: list[dict[str, Any]],
    timeout_sec: float,
) -> tuple[dict[str, Any], int, int]:
    """Invoke Gemini REST generateContent with header auth (x-goog-api-key)."""
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": user_parts}],
        "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
    }
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": cfg.api_key,
    }
    data = post_json_request(cfg.endpoint, payload, headers, timeout_sec)
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    meta = data.get("usageMetadata", {})
    return (
        json.loads(strip_json_fences(text)),
        int(meta.get("promptTokenCount", 0)),
        int(meta.get("candidatesTokenCount", 0)),
    )


def call_anthropic_messages(
    cfg: ProviderConfig,
    system_prompt: str,
    user_text: str,
    timeout_sec: float,
) -> tuple[dict[str, Any], int, int]:
    """Invoke Anthropic Messages API."""
    payload = {
        "model": cfg.model,
        "max_tokens": 2048,
        "temperature": 0.1,
        "system": system_prompt,
        "messages": [{"role": "user", "content": user_text}],
    }
    headers = {
        "Content-Type": "application/json",
        "x-api-key": cfg.api_key,
        "anthropic-version": "2023-06-01",
    }
    data = post_json_request(cfg.endpoint, payload, headers, timeout_sec)
    text = data["content"][0]["text"]
    usage = data.get("usage", {})
    return (
        json.loads(strip_json_fences(text)),
        int(usage.get("input_tokens", 0)),
        int(usage.get("output_tokens", 0)),
    )
