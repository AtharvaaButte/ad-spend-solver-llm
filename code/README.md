# Campaign Budget Allocation Agent & Evaluator

Solution for HackerRank Orchestrate · December 2026 (*Are the Campaigns Working?*).

## Architecture Overview

- `data_loader.py` — Read-only SQLite URI (`?mode=ro`) and CSV/brief loader that enforces `reported_on <= as_of` **before** selecting latest versions per `(delivery_id, event)` or `(delivery_id, metric)`, separates active `ad_limits` (`effective_on <= as_of`) from scheduled future releases, tracks `settles_by_deadline` for pending records, splits `\n`-delimited carousel `media_path`s, and retrieves peer benchmarks.
- `metrics_engine.py` — Deterministic calculator for primary objectives (`cost_per_outcome`, `net_value` including per-ad terms and `incentive_cost_usd`, and `max_confirmed_outcomes`), secondary percentage guardrails (`<=` / `>=`), multi-delivery pooling, scope/ad caps, and deployable budget bounds.
- `media_inspector.py` — Selective, SHA-256 disk/memory-cached multimodal inspector for `.jpg`, `\n`-delimited carousels, and `.mp4` assets (`mvhd` duration + Pillow dimensions + Gemini/OpenRouter vision), triggered only when creative, A/B comparison, video-segment, or peer cues apply.
- `llm_client.py` — Stdlib REST client supporting multi-provider fallback (`gemini` -> `groq` -> `openrouter`, plus optional `openai`/`anthropic`) with bounded timeouts (`30s`), short capped retries on `408`/`429`/`5xx`/timeouts, secret redaction, and per-attempt token/latency telemetry.
- `agent.py` — Combines deterministic metrics/allocation/guardrail verification (`solve_deterministic_allocations`, `verify_and_repair_allocations`, indivisible reservation projections, `_normalize_comparisons`, valid `source_id` checks) with LLM reasoning (`agent_v1.0`) and JSONL incremental per-case checkpointing/resume.
- `output_validator.py` — Enforces UTF-8 without BOM, LF line endings, exact 8-column header, compact single-line JSON arrays, `case_id` coverage, budget reconciliation, eligibility/caps/guardrails, and `as_of` provenance.
- `main.py` — CLI runner producing `output.csv` at the repository root (plus scored agent traces at `traces/scored_traces.jsonl` and usage records at `traces/scored_usage.json`).
- `evaluation/main.py` — Three-pillar evaluator (Evidence, Reasoning, Decision) emitting `evaluation/evaluation.md` and `evaluation/usage_report.md`.

## Setup

From the repository root (containing `dataset/` and `code/`):

```bash
python3 -m venv .venv
source .venv/bin/activate        # On Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r code/requirements.txt
cp code/.env.example .env        # Populate GEMINI_API_KEY / GROQ_API_KEY / OPENROUTER_API_KEY
```

## Reproduce `output.csv` and Evaluation Reports

Run the full 500-request scored pipeline with incremental checkpointing and 1.0s inter-case pacing:

```bash
python3 code/main.py --delay-sec 1.0
```

Then run the full-dataset evaluator to regenerate `evaluation/evaluation.md` and `evaluation/usage_report.md`:

```bash
python3 code/evaluation/main.py
```

For quick sample validation against `dataset/sample_marketing_requests.csv` (37 cases):

```bash
python3 code/main.py --sample --delay-sec 1.0
python3 code/evaluation/main.py --sample
```

For fully deterministic offline execution (no API keys required):

```bash
python3 code/main.py --offline
```

## How Comparisons, Guardrails, and Evaluation Work

- **A/B Comparisons (`comparisons_json`):** Completed `ab_tests` (`reported_on <= as_of`) are mapped by `comparison_id` and `arm_id` to their arm `delivery_id` metrics. Prompts and normalizers prevent crediting an isolated creative element when multiple factors changed, enforce string-array schemas for `arms`/`varied`/`held_fixed`, drop fabricated `analyzed` comparisons when `ab_tests` is empty, and deterministically reconcile `available_for_test_usd` and `fits_budget` against `unallocated_budget_usd` on priced proposed tests.
- **Evaluator (`evaluation/main.py`):** Checks every row for UTF-8/LF contract compliance, Evidence (`as_of` cutoff filtering and `valid_source_ids` provenance), Reasoning (exact primary/secondary/projected math, `ab_tests` coverage, creative citations, test pricing consistency), and Decision (scope/campaign eligibility, active caps, `remaining_capacity`, secondary guardrails, and budget reconciliation).

## Model Costs & Nondeterminism

- All numeric metrics, `allocations_json`, `unallocated_budget_usd`, `decision_metrics_json`, `source_id` filtering, and test budget math (`available_for_test_usd`, `fits_budget`) are deterministic and reproducible across runs.
- Free-text `rationale`, `creative_recommendations_json`, and `comparisons_json` wording come from LLM/multimodal calls (`temperature=0.1`) and may vary slightly across runs or if a rate limit (`429`) triggers fallback from `gemini-3.5-flash-lite` to `groq` (`openai/gpt-oss-120b`) or deterministic fallback.
- Exact per-model call counts, token counts, cache hits, and estimated USD costs for the scored run are recorded in `evaluation/usage_report.md`.
