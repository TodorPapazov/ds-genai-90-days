# Day 66: Agent Cost Governance, Model Routing, and Semantic Caching

**95-Day Data Science + Gen AI Learning Plan**

## Core Concept

Yesterday (Day 65) you secured the clinical discharge assistant with RBAC + ABAC, Minimum Necessary masking, break-glass access, and a tamper-evident audit trail. A secure agent can still be unsustainable if every question, including simple FAQ repeats, is answered by the most expensive frontier model. Today you add cost governance to the simulated clinical discharge assistant.

Healthcare AI and data engineering roles increasingly ask for cost awareness, FinOps, model selection, and reliability under budget limits. This lesson turns those ideas into working code, using simulated healthcare data only (deterministic seed 66, simulated patient ids `SIM-PAT-###`, zero real PHI):

1. **Simulated workload (`clinical_workload.py`)**: 124 discharge Q&A queries across Cardiology, Oncology, Primary Care, and ED: simple FAQ repeats and paraphrases, patient-specific lookups, medium summarization / medication reconciliation / care-transition extraction, complex multi-condition reasoning and drug interactions, red-flag triage, noisy and adversarial prompts, and a late-day budget-stress burst.
2. **Pricing (`pricing.py`)**: three illustrative tiers: small (gpt-4o-mini / llama-3.1-8b class, $0.15 / $0.60 per 1M input / output tokens), medium (claude-3.5-haiku / gpt-4o-class mid tier, $0.80 / $4.00), frontier (claude-3.7-sonnet / gpt-4.1 class, $3.00 / $15.00), plus a provider prompt-cache discount and a latency model.
3. **Risk-aware router (`router.py`)**: keyword rules plus a feature score pick small, medium, or frontier. A clinical safety override sends red-flag symptoms to frontier and never downgrades them. A confidence cascade escalates one tier when the chosen model's simulated confidence is below 0.70. Instructions in the query that try to pick a model are ignored.
4. **PHI-safe semantic cache (`semantic_cache.py`)**: TF-IDF word unigram + bigram cosine similarity, threshold 0.60, TTL 720 minutes, invalidation by scope or entry. Each entry is scoped to (department, patient) or (department, GENERAL), and lookups only search the same scope, so patient-specific answers are never served across patients or departments.
5. **Budget governor (`budget_governor.py`)**: per-department daily USD and token budgets, soft alert at 80%, hard cap at 100%, graceful degradation for non-critical queries (cached answer or templated fallback), red-flag queries never degraded, and a chargeback report.
6. **CI Cost & Quality Release Gate (`run_day66_pipeline.py`)**: compares a **Naive Always-Frontier Uncached Agent** with the **Governed Routed + Cached Agent**.

## Request Flow (Governed Agent)

```text
query -> PHI-safe semantic cache lookup (same department + patient scope, TTL)
      -> hit: return cached answer
      -> miss: red-flag safety override? -> frontier
               else rules + feature score -> small | medium | frontier
               -> confidence cascade (escalate while confidence < 0.70)
      -> budget governor pre-check (soft alert 80%, hard cap 100%: degrade non-critical only)
      -> model call (prompt-cache discount) -> store answer in its own scope -> chargeback
```

## What Ran Locally vs Reference

- **Ran locally on the lesson box**: workload generation, both agents, routing, cache, budget governor, chargeback, the cost gate, and pytest.
- **Reference only**: the Snowflake Cortex cost governance SQL and Python in `exercise/snowflake_cost_reference.md` (`CORTEX_FUNCTIONS_USAGE_HISTORY`, resource monitors, `llama3.1-8b` vs `llama3.1-70b` / `claude-3-5-sonnet`, X-Small warehouse with 60 second auto-suspend). It was not run against a live Snowflake account.

## Verified Local Results (124 Simulated Queries, Deterministic Seed 66)

All results come directly from `python3 run_day66_pipeline.py` and `python3 -m pytest -v`:

| Item | Naive Always-Frontier Uncached | Governed Routed + Cached |
| --- | --- | --- |
| Total cost | $0.811701 | **$0.377703** |
| Cost per 1k queries | $6.5460 | **$3.0460** |
| Mean quality | 0.9823 | 0.9648 |
| Red-flag recall | 100.0% | **100.0%** |
| Latency p50 | 1732.0 ms | **381.4 ms** |
| Latency p95 | 4016.6 ms | 4016.6 ms |
| Departments over hard cap | Oncology, ED | **none** |

Comparison: **cost reduction 53.47%** (saved $0.433998), **quality retention 98.22%**, latency p50 reduction 77.98%. p95 is unchanged because complex and red-flag queries still use the frontier model.

Workload: 124 queries; by category: simple FAQ 48, medium 32, complex 12, red flag 8, noisy 8, adversarial 4, budget burst 12; by true tier: simple 68, medium 32, complex 24; red-flag queries 12; patient-scoped queries 72. By department: Cardiology 28, Oncology 38, Primary Care 18, ED 40.

Governed serving: small 40, medium 24, frontier 23, cache hits 37 (cache:small 28, cache:medium 8, cache:frontier 1); confidence cascade escalations 2; red-flag safety overrides 11; degraded by budget 0.

Cost by true difficulty tier:

| True tier | Queries | Naive cost | Governed cost | Governed mean quality | Naive mean quality |
| --- | --- | --- | --- | --- | --- |
| simple | 68 | $0.152814 | $0.003715 | 0.97 | 0.99 |
| medium | 32 | $0.300738 | $0.056502 | 0.95 | 0.975 |
| complex | 24 | $0.358149 | $0.317487 | 0.97 | 0.97 |

Semantic cache:

| Item | Result |
| --- | --- |
| Threshold / TTL | 0.60 / 720 min |
| Hit rate | **29.84% (37/124)** |
| Misses | 33 plain misses, 54 misses where a similar entry existed only in another scope |
| False-positive hits | **0 (0.0%)** |
| PHI-scoped hits | 18 |
| PHI cross-patient / cross-department leaks | **0** |
| Similar cross-scope candidates blocked | 133 |
| Entries stored | 87 |

Department chargeback (daily budget $0.15 and 60,000 tokens per department):

| Department | Queries | Governed spend | Governed utilization | Governed status | Naive spend | Naive utilization |
| --- | --- | --- | --- | --- | --- | --- |
| Cardiology | 28 | $0.070441 | 46.96% | ok | $0.124812 | 83.21% |
| Oncology | 38 | $0.102719 | 68.48% | ok | $0.279912 | 186.61% (over cap) |
| Primary Care | 18 | $0.072759 | 48.51% | ok | $0.107952 | 71.97% |
| ED | 40 | $0.131784 | 87.86% | soft alert | $0.299025 | 199.35% (over cap) |

Gate and tests:

| Item | Result |
| --- | --- |
| Cost reduction >= 50% | PASS (53.47%) |
| Quality retention >= 98% | PASS (98.22%) |
| Red-flag safety = 100% | PASS (100.0%) |
| PHI cache leakage = 0 | PASS (0) |
| Budget caps enforced | PASS (no governed department over cap) |
| Cost & Quality Release Gate | **PASS** |
| pytest | **90 passed** |

Limitations: prices are illustrative, and quality and confidence values are simulated from fixed tables. The lexical TF-IDF cache misses some paraphrases with little word overlap; embedding models would raise the hit rate but need the same scope isolation. Graceful degradation did not trigger in the main run (budgets were not exhausted); a stress-budget pytest confirms that degradation only affects non-critical queries and never red flags.

## Hands-On Exercise (60 to 90 Minutes)

1. **(10 min) Read `exercise/clinical_workload.py` and `exercise/pricing.py`**: query tiers, departments, prices, prompt-cache discount, latency model.
2. **(10 min) Read `exercise/router.py`**: red-flag safety override, rule + feature score, confidence cascade.
3. **(10 min) Read `exercise/semantic_cache.py`**: TF-IDF cosine, threshold, TTL, department + patient scope isolation, invalidation.
4. **(10 min) Read `exercise/budget_governor.py`**: soft alert 80%, hard cap 100%, degradation, chargeback.
5. **(10 min) Run `python3 run_day66_pipeline.py`** and inspect `eval_results.csv`, `tier_summary.csv`, `tenant_chargeback.csv`, `cache_audit.json`, `cost_gate.json`, and `run_output.txt`.
6. **(10 min) Run `python3 -m pytest -v`** (90 passed).
7. **(10 min) Read `exercise/snowflake_cost_reference.md`**: Cortex usage history, resource monitors, model selection, small warehouse (reference only).
8. **(optional) Change `CACHE_THRESHOLD`** to 0.50 and observe false-positive hits and quality retention, then restore 0.60.

## Key Interview Talking Points

- Route by difficulty and risk: cheap models for simple repeats, frontier models for complex or high-risk questions.
- Safety overrides beat cost rules: red-flag symptoms always get the strongest model, and prompt text cannot choose the model.
- Confidence cascades escalate only when the cheaper model is unsure, balancing cost and quality.
- Semantic caches save cost on paraphrased repeats, but in healthcare they must be scoped by patient and department, with TTLs and invalidation.
- Budgets need soft alerts, hard caps, graceful degradation for non-critical traffic, and chargeback by tenant.
- Make cost and quality a CI release gate: block releases that save money by losing quality or safety.

## Looking Ahead to Day 67

Tomorrow on Day 67, you will cover production agent monitoring, drift detection, feedback loops, and online evaluation.
