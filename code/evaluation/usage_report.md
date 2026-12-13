# Token Usage and Cost Report

- **Run Scope:** Scored Full Run (500 requests)
- **Requests Evaluated:** 500
- **Usage Source:** `C:\Users\HP\OneDrive\Documents\Engg\Hackethons\Hackerank Orchetor\Hackerrank Orchestor dec 26\hackerrank-orchestrate-december26\code\traces\scored_usage.json`

## Overall Summary

| Metric | Value |
| --- | ---: |
| Total Model Call Records (incl. retries & cache hits) | 1631 |
| Successful Calls (`status=ok`) | 820 |
| Cached Media Hits | 324 |
| Retried / Failed Attempts | 811 |
| Total Input Tokens | 1,040,462 |
| Total Output Tokens | 299,414 |
| Total Tokens | 1,339,876 |
| Average Tokens per Request | 2,679.75 |
| Estimated Total Cost (USD) | $0.291203 |
| Estimated Cost per Request (USD) | $0.000582 |

## Per-Provider & Model Breakdown

| Provider | Model | Calls | OK | Cached | Failed/Retried | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cache` | `gemini-3-flash-preview` | 1 | 1 | 1 | 0 | 0 | 0 | 0 | $0.000000 |
| `cache` | `gemini-3.5-flash-lite` | 323 | 323 | 323 | 0 | 0 | 0 | 0 | $0.000000 |
| `gemini` | `gemini-3-flash-preview` | 51 | 11 | 0 | 40 | 25,434 | 5,974 | 31,408 | $0.022565 |
| `gemini` | `gemini-3.5-flash-lite` | 868 | 352 | 0 | 516 | 754,700 | 170,690 | 925,390 | $0.143746 |
| `groq` | `openai/gpt-oss-120b` | 84 | 67 | 0 | 17 | 124,423 | 77,458 | 201,881 | $0.076757 |
| `groq` | `openai/gpt-oss-20b` | 29 | 10 | 0 | 19 | 18,793 | 12,909 | 31,702 | $0.005282 |
| `groq` | `qwen/qwen3.8-27b` | 267 | 56 | 0 | 211 | 117,112 | 32,383 | 149,495 | $0.042852 |
| `openrouter` | `google/gemini-4-neon` | 8 | 0 | 0 | 8 | 0 | 0 | 0 | $0.000000 |

## Pricing Assumptions

- Estimated USD costs are computed from `ESTIMATED_PRICING_PER_1M` in `code/evaluation/main.py` (cache hits billed at `$0.00`).
- No API keys, credentials, or sensitive configuration values are logged or included in this report.
