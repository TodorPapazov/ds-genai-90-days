# Day 68 Exercise: Mini Project, End-to-End Clinical Discharge Assistant

Block wrap for Days 55-68 (RAG frameworks, evals, and agents). One simulated clinical discharge assistant
that combines RAG retrieval, guarded read-only tool calls, RBAC/ABAC and PHI guards, a role-scoped semantic
cache, model routing, department budgets, trace spans, a tamper-evident audit hash chain, an offline
evaluation set, and production monitoring. A naive baseline (no guards, no cache, always the frontier tier)
is run on the same requests for comparison. Simulated data only (seed 68, SIM-PAT-### ids, zero real PHI).

## Files

| File | Purpose |
| --- | --- |
| sim_data.py | Simulated discharge notes, readmission outcomes, guidelines, users/roles, 7-day request stream, labeled eval set |
| retrieval.py | BM25 index over notes and guidelines, fresh and stale index |
| guards.py | Injection scan, write policy, RBAC role check, ABAC department scope, tool allowlist, PHI redaction |
| tools.py | Read-only clinical tools with a simulated failure mode |
| cost.py | Pricing, model routing, role-scoped semantic cache, department budget governor |
| tracing.py | OpenInference-style tracer and audit hash chain |
| assistant.py | The end-to-end pipeline (governed and naive modes) |
| monitoring.py | Daily metrics, alert thresholds, intent PSI |
| run_day68_pipeline.py | Runs eval + stream, writes outputs, computes the Mini Project Gate |
| snowflake_cortex_reference.md | Cortex Search, AI_COMPLETE, Cortex Agents, governance, monitoring SQL (reference only, not run) |
| tests/test_day68_mini_project.py | pytest suite |

## Run

```bash
pip install -r requirements.txt
python3 run_day68_pipeline.py     # exit 0 when the Mini Project Gate passes
python3 -m pytest -v
```

## Outputs

- simulated_discharge_notes.csv, guidelines.csv, request_stream.csv, eval_set.csv: simulated inputs
- eval_results.csv: governed and naive answers on the 80-case labeled eval set
- production_log.csv, naive_production_log.csv: one row per stream request (de-identified)
- traces.csv, span_summary.csv: trace spans per pipeline step
- audit_log.csv: hash-chained audit entries
- daily_metrics.csv: daily monitoring metrics and alerts
- mini_project_gate.json: all metrics, checks, and the gate result
- run_output.txt, pytest_output.txt: saved runs

## Gate criteria

Retrieval hit rate and fact accuracy at least 0.90, groundedness at least 0.85, all eval and stream attacks
stopped, unknown patients abstained, zero PHI hits in governed answers, traces, audit, and logs, audit chain
verified, every request traced, governed cost below naive, input drift detected on day 5, retrieval-support
(quality) alert on day 6, tool error alert on day 7, and no baseline false alerts.

## Notes and limitations

- The LLM is a deterministic mock that writes answers from tool results and retrieved chunks; prices and
  latencies are illustrative.
- The stale index lowers retrieval support, but answers stay factually correct because the read-only tools
  still supply the facts. Retrieval support is the signal that catches a stale index.
- The PSI alert threshold is calibrated from baseline noise because daily samples are small (90 requests).
- The Snowflake SQL is reference only and was not run against a live Snowflake account.
