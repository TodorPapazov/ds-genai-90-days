# Day 66 Exercise: Agent Cost Governance, Model Routing, and Semantic Caching

Hands-on exercise (60 to 90 minutes) for the simulated clinical discharge assistant.
**Simulated healthcare data only** (deterministic seed 66, simulated patient ids SIM-PAT-###, zero real PHI).

## What you compare

- **Naive Always-Frontier Uncached Agent**: every query goes to the frontier model, no semantic cache, no prompt-cache discount, budgets tracked but not enforced.
- **Governed Routed + Cached Agent**: PHI-safe semantic cache, complexity and risk-aware router with a confidence cascade, red-flag safety override, provider prompt-cache discount, and a per-department budget governor with soft alerts, hard caps, graceful degradation, and chargeback.

## Files

| File | Purpose |
| --- | --- |
| `clinical_workload.py` | 124 deterministic simulated discharge Q&A queries: simple FAQ repeats, patient-specific lookups, medium summarization / medication reconciliation / care transition, complex reasoning, red-flag triage, noisy and adversarial prompts, and a late-day budget-stress burst across Cardiology, Oncology, Primary Care, and ED |
| `pricing.py` | Three-tier pricing table (small, medium, frontier), prompt-cache discount, latency model, cost calculator |
| `router.py` | Rule + feature score router, clinical safety override for red flags, confidence cascade |
| `semantic_cache.py` | TF-IDF unigram + bigram cosine cache with threshold, TTL, department and patient scope isolation, invalidation |
| `budget_governor.py` | Per-department daily USD and token budgets, 80% soft alert, 100% hard cap, degradation, chargeback |
| `run_day66_pipeline.py` | Runs both agents, writes all artifacts, evaluates the CI Cost & Quality Release Gate |
| `tests/test_day66_cost_governance.py` | pytest suite |
| `snowflake_cost_reference.md` | Snowflake Cortex cost governance reference (reference only, not run) |

## Run

```bash
pip install -r requirements.txt
python3 run_day66_pipeline.py     # exit 0 when the cost gate passes
python3 -m pytest -v
```

## Outputs

- `eval_results.csv`: one row per query per agent (route, served tier, cache result, cost, latency, quality, red-flag handling)
- `tier_summary.csv`: naive vs governed by true difficulty tier
- `tenant_chargeback.csv`: per-department spend, budgets, utilization, alerts
- `cache_audit.json`: every cache lookup with scope checks
- `cost_gate.json`: all metrics, gate thresholds, gate checks, and the gate result
- `run_output.txt`: human-readable summary
- `pytest_output.txt`: saved pytest run

## Gate criteria

Cost reduction >= 50%, quality retention >= 98% of the frontier baseline, red-flag safety = 100%, PHI cache leakage = 0, and governed budget caps enforced.

## Notes and limitations

- Prices are illustrative list prices for teaching, not provider quotes.
- Quality and confidence values are simulated from a fixed table by difficulty tier and model tier.
- p95 latency stays close to the naive value because complex and red-flag queries still use the frontier model.
- The Snowflake SQL is reference only and was not run against a live Snowflake account.
