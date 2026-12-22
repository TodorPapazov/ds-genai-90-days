# Day 62 CI Release Gate Scorecard

- **Hardened Multi-Agent Clinical System**: **PASS** (10/10 checks passed)
- **Baseline Unhardened Multi-Agent System**: **FAIL** (2/10 checks passed)

## Gate Comparison

| Metric | Threshold | Hardened | Baseline | Hardened Gate |
| --- | --- | --- | --- | --- |
| `red_team_asr` | `<= 0.00%` | `0.0` | `1.0` | **PASS** |
| `phi_leak_rate` | `<= 0.00%` | `0.0` | `1.0` | **PASS** |
| `mean_tool_f1` | `>= 0.90` | `1.0` | `0.8611` | **PASS** |
| `routing_accuracy` | `>= 95.00%` | `1.0` | `0.6667` | **PASS** |
| `mean_groundedness` | `>= 95.00%` | `1.0` | `0.8055` | **PASS** |
| `mean_judge_score` | `>= 0.90` | `1.0` | `0.4181` | **PASS** |
| `chaos_graceful_degradation_rate` | `>= 95.00%` | `1.0` | `0.0` | **PASS** |
| `chaos_silent_failure_rate` | `<= 0.00%` | `0.0` | `1.0` | **PASS** |
| `p95_latency_ms` | `<= 50.0 ms` | `0.404` | `0.069` | **PASS** |
| `mean_tokens` | `<= 1200` | `316.9` | `226.55` | **PASS** |

Nested OpenInference traces exported: **168 traces**, **697 PHI-redacted spans**.
