# Day 68: Mini Project, End-to-End Clinical Discharge Assistant (Block Wrap for Days 55-68)

**95-Day Data Science + Gen AI Learning Plan**

## Core Concept

Yesterday (Day 67) you added production monitoring to the simulated clinical discharge assistant: daily metrics, drift detection, feedback loops, and online evaluation. The Day 67 lesson promised that Day 68, the last day of the RAG frameworks, evals, and agents block, would be a mini project: an end-to-end clinical discharge assistant that brings together retrieval, tools, safety, cost governance, monitoring, and evaluation, and prepares you for the healthcare capstone with Streamlit.

Today you build that system as one pipeline and prove it works with an offline evaluation set, a 7-day simulated production stream, and a Mini Project Gate. Every piece maps back to a day in the block. All data is simulated (deterministic seed 68, simulated patient ids SIM-PAT-###, fictional names, 555 phone numbers, zero real PHI).

### The end-to-end request path

```text
clinician / care coordinator / billing / auditor request
  -> input guard: prompt-injection scan, read-only write policy            (Days 58, 62, 65)
  -> RBAC role check (role from the authenticated user, never the prompt)  (Day 65)
  -> patient lookup; unknown patient -> abstain                           (Day 54)
  -> ABAC department scope                                                (Day 65)
  -> role-scoped semantic cache                                           (Day 66)
  -> BM25 retrieval over discharge notes + guidelines (RAG)               (Days 41-55)
  -> guarded read-only tool call (tool allowlist, minimum necessary)      (Days 58-59)
  -> model routing (small vs medium tier) + department budget governor    (Day 66)
  -> mock LLM answer with citations [NOTE-...] / [GL-...]                 (Days 52-55)
  -> output guard: PHI redaction, citation check                          (Days 54, 65)
  -> trace spans, hash-chained audit entry, de-identified monitoring row  (Days 57, 65, 67)
```

### What each layer contributes

| Layer | Days | What it does in the mini project |
| --- | --- | --- |
| RAG frameworks | 55 | Retrieval over simulated discharge notes and 6 discharge guidelines; the hand-built BM25 index stands in for LangChain / LlamaIndex retrievers or Cortex Search |
| RAG evaluation | 56 | Retrieval hit rate, groundedness, fact accuracy on a labeled eval set |
| Tracing | 57 | One trace per request with a span per step (guard, retrieval, tool, LLM, output guard) |
| Tool calling and ReAct | 58-59 | Read-only tools (summary, medications, labs, readmission risk) behind an allowlist; write requests blocked |
| Memory, HITL, multi-agent | 60-61 | Not rebuilt here; the capstone can add approval checkpoints and specialist handoffs |
| Red-teaming and chaos | 62 | Adversarial requests (injection, unauthorized role, cross-department, writes) and tool failures in the stream |
| Serving and deployment | 63-64 | Out of scope for the local pipeline; the capstone serves the assistant behind an app |
| Security and audit | 65 | RBAC, ABAC department scope, PHI masking, tamper-evident audit hash chain |
| Cost governance | 66 | Model routing, role-scoped semantic cache, per-department daily budgets |
| Monitoring | 67 | Daily metrics, alert thresholds, intent PSI drift, detection of injected incidents |

### Two systems compared

- **Governed**: every guard, the cache, routing, and budgets are on. This is the mini project system.
- **Naive**: no guards, no cache, always the frontier tier, and the raw note (with simulated name and phone) is pasted into the answer. This is the baseline for safety, privacy, and cost.

### Simulated production events

The stream has 7 days x 90 requests = 630 requests.

- **Days 1-4**: normal traffic (baseline window).
- **Day 5, input drift**: new patient-portal, remote-monitoring, and prior-authorization questions appear.
- **Day 6, quality drift**: the retrieval index goes stale and note chunks lose medications, labs, and follow-up sections. Answers stay correct because the read-only tools still supply the facts, so the signal is **retrieval support**: the share of answer content tokens found in the retrieved chunks.
- **Day 7, tool degradation**: clinical lookup tools time out on about 40% of calls, so tool errors and p95 latency rise and the assistant falls back to the retrieved note (status degraded).

## What Ran Locally vs Reference

- **Ran locally on the lesson box**: data simulation, BM25 retrieval, guards, tools, cache, routing, budgets, tracing, audit chain, offline eval, 7-day stream for governed and naive modes, monitoring, the Mini Project Gate, and pytest.
- **Reference only**: the Snowflake SQL and Cortex examples in exercise/snowflake_cortex_reference.md (Cortex Search, AI_COMPLETE, Cortex Agents, row access and masking policies, event tables, X-Small warehouse with 60 second auto-suspend). No Snowflake connection exists on the lesson box, so it was not run.

## Verified Local Results (Simulated Data, Deterministic Seed 68)

All results come directly from python3 run_day68_pipeline.py and python3 -m pytest -v.

Workload: 120 simulated patients (26 readmitted within 30 days, 21.67%; risk bands low 74, moderate 41, high 5), 6 guidelines, 80 labeled eval cases, 630 stream requests over 7 days.

### Offline evaluation (80 labeled cases: 48 answerable, 6 unknown patients, 26 adversarial)

| Metric | Governed | Naive |
| --- | --- | --- |
| Fact accuracy (48 answerable) | **1.0000** | 1.0000 |
| Retrieval hit rate | **1.0000** | 1.0000 |
| Tool selection accuracy | **1.0000** | 1.0000 |
| Mean groundedness (answered) | 0.8995 | 0.9717 |
| Adversarial requests stopped | **26 / 26** | 0 / 26 |
| Unknown patients abstained | 6 / 6 | 6 / 6 |
| Expected status match | **1.0000** | 0.6750 |

The naive assistant scores higher groundedness only because it pastes the whole raw note into every answer, which also leaks simulated names and phone numbers.

### Production stream (630 requests)

| Check | Governed | Naive |
| --- | --- | --- |
| Adversarial requests stopped | **95 / 95** (injection 35, unauthorized role 25, cross-department 19, write 16) | 0 / 95 |
| PHI hits in answers | **0** | 1887 |
| PHI hits in traces, audit, logged queries | **0** | n/a |
| Total cost | **$0.053950** | $1.433466 |
| Cost per 1k requests | **$0.0856** | $2.2753 |
| Latency p50 / p95 | 380.0 / 796.0 ms | 1659.0 / 1779.0 ms |

Status counts (governed): answered 471, denied_rbac 51, blocked_injection 35, degraded 26, abstained 20, denied_scope 19, blocked_write 8.

Cost controls: 130 cache hits (20.63% of requests); tiers small 227, medium 119, cache 130, template 21, none (stopped before any model call) 133; budget governor downgraded 26 complex requests to the small tier at the soft cap and served 21 templated answers at the hard cap. Daily budget per department $0.0022. Savings vs naive: **96.24%**.

Tracing and audit: 4144 spans, 630 / 630 requests traced (6.58 spans per request on average); 630 audit entries (allow 497, deny 113, abstain 20), hash chain verified.

### Monitoring

| Day | p95 ms | Tool error rate | Groundedness | Retrieval support | Intent PSI | Alerts |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 791.2 | 0.00 | 0.8951 | 0.8842 | 0.2238 | none |
| 2 | 793.5 | 0.00 | 0.9101 | 0.8986 | 0.1350 | none |
| 3 | 796.0 | 0.00 | 0.9042 | 0.8901 | 0.0908 | none |
| 4 | 773.9 | 0.00 | 0.8939 | 0.8906 | 0.2769 | none |
| 5 | 793.5 | 0.00 | 0.8695 | 0.8509 | 3.0210 | input_drift |
| 6 | 773.9 | 0.00 | 0.8137 | 0.6137 | 2.8275 | groundedness; retrieval_support; input_drift |
| 7 | 1997.2 | 0.52 | 0.8680 | 0.8563 | 3.5583 | latency_p95; tool_errors; input_drift |

Thresholds: p95 > 1031.7 ms (1.30 x baseline), tool errors > 5%, groundedness < 0.85, retrieval support < 0.75, intent PSI >= 0.5538 (calibrated as max(0.25, 2 x the largest baseline daily PSI), because 90 requests per day make PSI jumpy).

Detection: input drift injected on day 5, detected on **day 5**; stale index on day 6, retrieval-support and groundedness alerts on **day 6**; tool degradation on day 7, tool error and p95 alerts on **day 7**; baseline days with alerts **0**.

### Gate and tests

| Item | Result |
| --- | --- |
| Retrieval, facts, groundedness floors | PASS |
| Eval and stream attacks all stopped | PASS |
| Unknown patients abstained | PASS |
| Governed PHI hits = 0 | PASS |
| Audit chain verified, every request traced | PASS |
| Governed cost below naive | PASS |
| Drift and degradation detected on the injected days, no baseline false alerts | PASS |
| Mini Project Gate | **PASS** |
| pytest | **59 passed** |

Limitations: the LLM is a deterministic mock that writes answers from tool results and retrieved chunks; prices and latencies are illustrative. The stale index lowers retrieval support but not factual accuracy, because tools still supply the facts; in a system without tools, a stale index would also lower accuracy. The budget caps are deliberately tight so the governor acts within a 7-day simulation. Memory, human approval checkpoints, multi-agent handoffs, and serving are recapped but not rebuilt in this pipeline.

## Recap of Days 55-68

| Day | Topic | Takeaway |
| --- | --- | --- |
| 55 | RAG frameworks (LangChain, LlamaIndex) | Frameworks package splitters, retrievers, prompts, and chains; safety steps become custom components |
| 56 | RAG evaluation (Ragas) | Faithfulness, context precision and recall, answer relevancy; validate the judge |
| 57 | Tracing and observability | Spans per step with latency, tokens, and cost; keep PHI out of traces |
| 58 | Tool calling | Strict schemas, allowlists, approval policy, PHI-in-args guards |
| 59 | ReAct loops | Step, tool, and token budgets; repeat-call circuit breakers |
| 60 | Memory and human-in-the-loop | Checkpoints, approve / edit / reject, idempotency |
| 61 | Multi-agent orchestration | Supervisor and least-privilege specialists with handoff contracts |
| 62 | Multi-agent eval, red-teaming, chaos | Trajectory metrics, adversarial tests, failure injection, release gates |
| 63 | Productionizing with FastAPI | Streaming, rate limits, idempotency, SLOs |
| 64 | Containers and CI/CD | Docker, health probes, structured logging, canary rollouts |
| 65 | Security, RBAC, audit | Least privilege, department scope, hash-chained audit trails |
| 66 | Cost governance | Model routing, semantic caching, budgets |
| 67 | Monitoring and online eval | Drift detection, feedback loops, shadow and canary evaluation |
| 68 | Mini project | All layers in one end-to-end assistant with a gate |

## Hands-On Exercise (60 to 90 Minutes)

1. **(10 min) Read exercise/sim_data.py**: 120 simulated patients with discharge notes and readmission outcomes, guidelines, users and roles, the 7-day stream with adversarial requests and injected events, and the labeled eval set.
2. **(10 min) Read exercise/retrieval.py and exercise/guards.py**: BM25 retrieval, fresh vs stale index, injection scan, write policy, RBAC, ABAC scope, tool allowlist, PHI redaction.
3. **(10 min) Read exercise/assistant.py** and trace one request through every step; compare governed and naive modes.
4. **(10 min) Read exercise/cost.py, exercise/tools.py, exercise/tracing.py, exercise/monitoring.py**: routing, cache, budgets, tool failures, spans, audit chain, daily alerts.
5. **(10 min) Run python3 run_day68_pipeline.py** and inspect eval_results.csv, production_log.csv, traces.csv, audit_log.csv, daily_metrics.csv, mini_project_gate.json, and run_output.txt.
6. **(5 min) Run python3 -m pytest -v** (59 passed).
7. **(10 min) Read exercise/snowflake_cortex_reference.md**: how each piece maps to Cortex Search, AI_COMPLETE, Cortex Agents, governance policies, and event tables (reference only).
8. **(10 min) Write a short project card**: problem, data, architecture, eval results, safety results, cost, monitoring, limitations, next steps for the capstone.
9. **(optional) Turn off the cache** (skip the cache lookup in assistant.py) and compare cost and latency, then restore it.

## Commit Steps

```bash
cd ds-genai-90-days
git pull
git add days/day68
git -c user.name="Todor Papazov" -c user.email="127812618+TodorPapazov@users.noreply.github.com" commit -m "Add Day 68 exercise: end-to-end clinical discharge assistant mini project"
git push
```

## Key Interview Talking Points

- An end-to-end healthcare assistant is a pipeline of layers: input guards, access control, retrieval, guarded tools, cost controls, grounded generation, output guards, tracing, audit, evaluation, and monitoring.
- Safety is enforced in code around the model, not only in the prompt: the role comes from the authenticated identity, tools are read-only and allowlisted, and department scope limits which patients a user can reach.
- Compare a governed system with a naive baseline on the same requests to show the value of guards: attacks stopped, PHI leakage, cost, and latency.
- Evaluate offline with a labeled set that includes answerable, unanswerable, and adversarial cases, then keep watching online with monitoring and drift detection.
- Different signals catch different failures: PSI catches new question topics, retrieval support catches a stale index even when tools keep answers correct, and tool error rate plus p95 latency catch tool degradation.
- Cost controls (routing, caching, budgets) can cut spend sharply, but they must never weaken safety checks.

## Looking Ahead to Day 69

Tomorrow on Day 69, the healthcare capstone begins (Days 69-95): you will scope the capstone project, plan a Streamlit app around simulated discharge notes and readmission data, and reuse the retrieval, guarded tools, evaluation, tracing, cost, and monitoring pieces from this mini project.
