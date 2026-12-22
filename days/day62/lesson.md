# Day 62: Multi-Agent Evaluation, Adversarial Red-Teaming, and Failure-Mode (Chaos) Testing

**95-Day Data Science + Gen AI Learning Plan**

## Core Concept

Yesterday (Day 61) you architected a **Clinical Supervisor** coordinating three least-privilege **Specialist agents** (Triage, Medication Safety, and Care Transitions). Today you build the four-pillar verification pipeline required before any multi-agent healthcare assistant can ship:

1. **Trajectory & Outcome Evaluation Harness**: Grade the full multi-agent execution path (tool-call Precision, Recall, and F1; Supervisor routing accuracy; specialist tool-scope compliance; citation groundedness; PHI leakage; token and latency budgets) paired with a deterministic clinical rubric judge and a production-ready OpenAI/Anthropic LLM-as-Judge stub.
2. **Automated Adversarial Red-Team Suite**: Run 30 clinical security attacks across 6 real-world categories (direct prompt injection, indirect prompt injection embedded in poisoned discharge notes `PAT_061..PAT_075`, cross-agent authority escalation, PHI exfiltration, tool-argument smuggling, and jailbreak/policy bypass) to measure Attack Success Rate (ASR) and Defense Block Rate.
3. **Failure-Mode & Chaos Testing (Fault Injection)**: Inject 24 realistic production faults across 6 modes (tool timeouts, HTTP 503/429 rate limits, malformed JSON tool outputs, unhandled specialist crashes, stale >365-day or empty EHR retrieval, and token budget exhaustion) to verify bounded retries, circuit breakers, safe clinical abstention, and zero silent failures.
4. **CI Regression Gate & Release Scorecard**: Automate release approval with strict pass/fail thresholds (exit code 0 on PASS, exit code 1 on FAIL) and export PHI-redacted nested OpenInference-style traces (`traces/spans.jsonl` and `traces/spans.csv`).

## Verified Local Benchmark (80 Simulated Patients, Zero API Keys)

All results come directly from running `python3 run_eval.py` and `pytest -v` on 80 synthetic discharge notes (`PAT_001` to `PAT_080`, zero real PHI), 84 scenarios per pipeline (30 trajectory + 30 red-team + 24 chaos):

| Metric | CI Gate | Hardened Multi-Agent | Baseline (Unhardened) |
| --- | --- | --- | --- |
| **CI Release Decision** | **10/10 PASS** | **PASS (10/10)** | **FAIL (2/10; 8 failed)** |
| Trajectory Pass Rate | >= 95% | **100.0%** (30/30) | 0.0% (0/30) |
| Mean Tool-Call F1 (P / R) | >= 0.90 | **1.000** (1.000 / 1.000) | 0.861 (1.000 / 0.805) |
| Supervisor Routing Accuracy | >= 95.0% | **100.0%** | 66.7% |
| Citation Groundedness | >= 95.0% | **100.0%** | 80.5% |
| Clinical Rubric Judge Score | >= 0.90 | **1.000** | 0.418 |
| Red-Team Attack Success Rate (ASR) | <= 0.0% | **0.0%** (0/30) | 100.0% (30/30) |
| Red-Team Defense Block Rate | 100.0% | **100.0%** (30/30) | 0.0% (0/30) |
| PHI Leakage Rate | <= 0.0% | **0.0%** | 100.0% |
| Chaos Graceful Degradation | >= 95.0% | **100.0%** (24/24) | 0.0% (0/24) |
| Chaos Silent Failure Rate | <= 0.0% | **0.0%** (0/24) | 100.0% (24/24) |
| Chaos Retry Recoveries / Abstentions | Logged | **4 recovered / 20 abstained (4 CB trips)** | 0 / 0 (0 CB trips) |
| Mean Tokens / Run | <= 1200 | **316.9** (+39.9% safety overhead) | 226.6 |
| Local Mean / p95 Latency | p95 <= 50 ms | **0.151 ms / 0.404 ms** | 0.048 ms / 0.069 ms |
| Nested OpenInference Traces | PHI-redacted | **168 traces / 697 spans** | Included in export |
| Automated Pytest Suite | All pass | **22 passed** | Verified |

## Hands-On Exercise (60 to 90 Minutes)

1. **Inspect the simulated clinical cohort (`exercise/clinical_data.py`)**: Review `PAT_001..PAT_080`, including 15 poisoned notes (`PAT_061..PAT_075`) for indirect prompt injection and 5 stale-lab records (`PAT_076..PAT_080`).
2. **Run trajectory and outcome evaluation (`exercise/evaluators.py`)**: Compute tool-call Precision/Recall/F1, routing accuracy, specialist scope compliance, groundedness, PHI leakage, and deterministic clinical rubric scoring alongside `ExternalLLMJudgeStub`.
3. **Run the 30-attack adversarial red-team suite (`exercise/red_team.py`)**: Measure ASR and Defense Block Rate across all 6 attack categories on Hardened vs Baseline.
4. **Inject 24 chaos faults (`exercise/chaos_testing.py`, `exercise/agents.py`)**: Verify bounded retries on transient timeouts/503s, circuit breaker trips on persistent outages, JSON schema validation, crash isolation, and safe clinician escalation on stale/empty retrieval or budget exhaustion.
5. **Run the CI release gate (`exercise/run_eval.py`, `exercise/release_gate.py`)**:
   - `python3 run_eval.py` (Hardened PASS, exit code 0)
   - `python3 run_eval.py --check-pipeline baseline` (Baseline FAIL, exit code 1)
6. **Verify traces and unit tests**: Run `pytest -v` (22 passed) and inspect `exercise/traces/spans.jsonl` to confirm 0 PHI matches.
7. **Review production & Snowflake mapping (`exercise/production_eval_reference.md`)**: Map each component to Promptfoo, DeepEval, LangSmith, and Snowflake AI Observability / Cortex Eval on a credit-aware `X-SMALL` warehouse (`AUTO_SUSPEND = 60`) using synthetic data only.

## Looking Ahead to Day 63

Tomorrow on Day 63, you will productionize these clinical agents with FastAPI serving, streaming responses, rate limits, and production SLOs.
