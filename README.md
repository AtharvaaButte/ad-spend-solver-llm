# Ad Spend Solver (`ad-spend-solver-llm`)

Built by **Atharva Butte** for the **HackerRank Orchestrate – December 2026** challenge (*Are the Campaigns Working?*).  
Original challenge repository: https://github.com/interviewstreet/hackerrank-orchestrate-december26

This project decides how to split remaining marketing budgets across 30 client campaigns and 500 scored requests. Every allocation respects the request's `as_of` cutoff date, scope eligibility, spend/capacity caps, and secondary guardrails (e.g., max return or uninstall rates), while pairing deterministic math with multimodal creative and A/B test reasoning.

---

## How It Works

Instead of letting an LLM do budget math or guess missing numbers, the pipeline splits deterministic checks from language reasoning:

- **Cutoff-safe retrieval (`code/data_loader.py`):** Loads the 30 campaign briefs and 8 read-only SQLite databases, filtering `reported_on <= as_of` before picking latest report versions and separating active `ad_limits` from scheduled future releases.
- **Deterministic metrics & caps (`code/metrics_engine.py`):** Pools multi-delivery `(scope_id, ad_id)` pairs, computes `cost_per_outcome`, `net_value` (including incentives and per-ad terms), and `max_confirmed_outcomes`, and enforces `<=` / `>=` secondary limits. Unsettled (`pending`) cohorts stay `null` and receive `$0` rollout spend.
- **Selective media inspection (`code/media_inspector.py`):** Inspects `.jpg` images, multi-image carousels, and `.mp4` videos only on cases involving creative, video-segment, or A/B questions (`159/500` cases), caching results on disk by SHA-256 hash.
- **Multi-provider fallback & guardrails (`code/llm_client.py`, `code/agent.py`):** Routes JSON planning across `Gemini -> Groq -> OpenRouter` with a `30s` timeout, capped retries, `1.0s` sequential pacing, regex-based API key redaction in logs/traces, and incremental JSONL checkpointing. If all live providers hit rate/quota limits, it falls back deterministically (flagged in traces/reports) without inventing creative claims.
- **Validation & evaluation (`code/output_validator.py`, `code/evaluation/main.py`):** Verifies UTF-8/LF CSV formatting, budget reconciliation, valid `source_id` citations, and three-pillar checks (**Evidence**, **Reasoning**, **Decision**).

---

## Results

- **Sample benchmark (37 cases vs. `dataset/sample_output.csv`):** `0` allocation mismatches, `0` unallocated budget mismatches, `PASS: 30 | WARN: 7 | FAIL: 0`.
- **Full scored run (500 cases):**
  - Contract check: `passed=True` (`500` rows, `0` file/row errors).
  - Evaluator ([`code/evaluation/evaluation.md`](./code/evaluation/evaluation.md)): `PASS: 401 | WARN: 99 | FAIL: 0` (`500/500` Evidence, Reasoning, and Decision checks passed; `99` warnings are rate-limit deterministic fallbacks or cases without creative edits).
  - Usage ([`code/evaluation/usage_report.md`](./code/evaluation/usage_report.md)): `1,339,876` total tokens across Gemini & Groq (`324` cached media hits, `~$0.29` estimated total cost).

---

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r code/requirements.txt
cp .env.example .env             # Add GEMINI_API_KEY / GROQ_API_KEY / OPENROUTER_API_KEY
```

Run offline deterministic mode (no API keys needed):

```bash
python3 code/main.py --sample --offline --no-resume --output sample_check.csv
python3 code/evaluation/main.py --sample --csv sample_check.csv
```

Run the full 500-case pipeline and evaluator:

```bash
python3 code/main.py --delay-sec 1.0
python3 code/evaluation/main.py
python3 code/main.py --validate-only output.csv
```

For full problem rules and dataset schemas, see [`problem_statement.md`](./problem_statement.md) and [`dataset/output_json.md`](./dataset/output_json.md).
