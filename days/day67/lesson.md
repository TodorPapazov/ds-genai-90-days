# Day 67: Production Agent Monitoring, Drift Detection, Feedback Loops, and Online Evaluation

**95-Day Data Science + Gen AI Learning Plan**

## Core Concept

Yesterday (Day 66) you added cost governance to the simulated clinical discharge assistant: model routing, a PHI-safe semantic cache, and department budgets. A deployed agent can be cheap and secure on launch day and still get worse over time. Users start asking new kinds of questions, a retrieval index goes stale, a tool starts failing, or a model or prompt change quietly lowers quality. Today you build the production monitoring layer that notices these changes, learns from user feedback, and evaluates changes online before they reach everyone.

Healthcare AI, MLOps, and data science job postings increasingly ask for model monitoring, drift detection, observability, evaluation, human feedback, and safe rollout skills. This lesson turns those ideas into working code, using simulated healthcare data only (deterministic seed 67, simulated patient ids `SIM-PAT-###`, simulated discharge notes and readmission risk, zero real PHI).

The simulation covers 14 production days x 90 requests = 1260 requests:

- **Days 1-7, baseline reference window**: stable traffic, healthy agent.
- **Day 8, input drift**: new post-discharge portal, remote-monitoring, and prior-auth questions appear, queries get longer, and the Oncology share grows.
- **Day 10, quality drift**: the retrieval index goes stale and groundedness falls.
- **Day 11, tool degradation**: the lab lookup tool starts failing, so tool errors and latency rise.
- **Day 12, canary release**: 20% of traffic is served by a candidate with a refreshed index.

### 1. Monitoring metrics for agents

| Metric | What it tells you | Alert rule in this lesson |
| --- | --- | --- |
| Latency p50 / p95 | Typical and tail response time | p95 > 1.30 x baseline p95 |
| Tool-call error rate | Failed tool calls / all tool calls | > 5% |
| Groundedness | Is the answer supported by the discharge note | < 0.85 |
| Refusal rate | Share of requests the agent declined | > 8% |
| Cost per request | Spend per answered request | > 1.25 x baseline |
| Thumbs-down rate | Negative user feedback / feedback given | > 18% |
| Clinician correction rate | Corrected answers / clinician reviews | > 15% |

### 2. Input and embedding drift detection

- **PSI (Population Stability Index)**: `sum((cur - ref) * ln(cur / ref))` over baseline quantile bins (numeric features such as query length) or categories (intent, department). Below 0.10 is stable, 0.10 to 0.25 is moderate, 0.25 or more is significant.
- **KS test (two-sample Kolmogorov-Smirnov)**: the largest gap between the baseline and current cumulative distributions; drift is flagged when p < 0.01.
- **Embedding centroid shift**: embed each query (here a deterministic hashed bag-of-words embedding stands in for a sentence embedding model), average the embeddings into a centroid, and measure the cosine distance between the baseline centroid and the current day's centroid. The threshold is calibrated from baseline noise: max(0.02, baseline daily mean + 3 standard deviations).

### 3. Output and quality drift

Output drift compares the distribution of outputs or quality scores (groundedness, refusal, answer length) with the baseline, using PSI and KS. Input drift does not always mean quality dropped, and quality can drop without input drift (for example a stale index), so both are monitored.

### 4. User feedback loops

Thumbs up/down and clinician corrections are sparse and delayed, so they are aggregated by window and by intent. Intents with a clinician correction rate of 15% or more (at least 5 reviews) or a thumbs-down rate of 18% or more are flagged. Negative feedback goes into a de-identified review queue, and items from flagged intents become new labeled evaluation examples and retrieval refresh candidates.

### 5. Online evaluation

- **Shadow evaluation**: the candidate answers a copy of sampled production requests; users never see the shadow answer. Compare candidate and served groundedness on the same requests (paired t-test).
- **Sampled LLM-as-judge**: a deterministic mock judge scores about 20% of served answers. Check judge agreement with known scores (correlation, MAE) before trusting the trend.
- **Canary comparison**: a small share of traffic is served by the candidate. Compare canary vs stable with a Welch t-test and decision rules: promote if the groundedness gain is significant and tool errors, latency p95, and refusals are not worse; otherwise extend or roll back.
- **Alert thresholds**: baseline-relative for latency and cost, absolute safety floors for groundedness, tool errors, and refusals.

## Monitoring Flow

```text
request -> agent answer -> de-identified monitoring log (metrics, tool calls, cost, variant)
        -> daily metrics vs alert thresholds (latency p95, tool errors, groundedness, refusal, cost)
        -> drift checks vs baseline days 1-7 (PSI, KS, embedding centroid shift)
        -> feedback loop (thumbs, clinician corrections -> flagged intents -> eval set / refresh queue)
        -> online evaluation (shadow eval, sampled judge, canary comparison)
        -> decision: investigate, refresh retrieval, promote / extend / roll back canary
```

## What Ran Locally vs Reference

- **Ran locally on the lesson box**: traffic simulation, daily monitoring and alerts, PSI / KS / centroid drift, feedback loop, shadow eval, sampled mock judge, canary comparison, the monitoring gate, and pytest.
- **Reference only**: the Snowflake SQL in `exercise/snowflake_monitoring_reference.md` (event tables for telemetry, daily metrics with APPROX_PERCENTILE, PSI in SQL, VECTOR centroid shift, Cortex sampled judge, Snowflake ALERT, X-Small warehouse with 60 second auto-suspend). No Snowflake connection exists on the lesson box, so it was not run.

## Verified Local Results (1260 Simulated Requests, Deterministic Seed 67)

All results come directly from `python3 run_day67_pipeline.py` and `python3 -m pytest -v`:

| Metric | Baseline days 1-7 | Days 8-14 | Alert threshold |
| --- | --- | --- | --- |
| Latency p50 | 1041.8 ms | 1207.8 ms | n/a |
| Latency p95 | 1724.9 ms | 2650.9 ms | > 2242.4 ms |
| Tool-call error rate | 1.58% | 5.67% | > 5% |
| Mean groundedness | 0.9277 | 0.8357 | < 0.85 |
| Refusal rate | 3.02% | 7.30% | > 8% |
| Cost per request | $0.001827 | $0.001829 | > $0.002284 |
| Thumbs-down rate | 8.71% | 12.64% | > 18% |
| Clinician correction rate | 6.19% | 10.74% | > 15% |

Workload: 1260 requests; by department Cardiology 295, Oncology 428, Primary Care 273, ED 264; served stable 1204, canary 56; judge sampled 273; shadow evaluated 366; thumbs given 533; clinician reviewed 218; simulated patients 240.

Detection:

| Event | Injected | First detected |
| --- | --- | --- |
| Input drift | Day 8 | **Day 8** |
| Output drift flag | (new topics lower groundedness slightly) | Day 8 |
| Groundedness alert (quality drift) | Day 10 | **Day 10** |
| Tool error alert | Day 11 | **Day 11** |
| Latency p95 alert | Day 11 | Day 9 (one noisy day), then days 11-14 |
| Baseline days with alerts | none expected | **0** |

Drift on day 8: PSI query length 0.5269, PSI intent 3.0858, PSI department 0.2497, KS query length p 2.38e-28, centroid shift 0.2806 (threshold 0.0209, baseline daily mean 0.0123). Day 10 groundedness PSI 8.2811, KS statistic 0.9254.

Feedback loop (days 8-14): flagged intents diet, followup, medication, prior_auth, remote_monitoring; review queue 45 items (13 clinician corrections, 32 thumbs down); 32 new eval examples. Mean groundedness of thumbs-up answers 0.8415 vs thumbs-down answers 0.7790. The portal intent had low groundedness (0.7767) but was not flagged, because feedback is sparse.

Online evaluation:

| Check | Result |
| --- | --- |
| Shadow eval days 1-9 | 242 pairs, served 0.9244 vs candidate 0.9410, gain 0.0166, keep current |
| Shadow eval days 10-14 | 108 pairs, served 0.7891 vs candidate 0.9274, **gain 0.1383**, promote candidate to canary |
| Sampled mock judge | 273 answers (21.67%), correlation with truth 0.9347, MAE 0.0237, trusted; first drop day 10 |
| Canary days 12-14 | 56 canary (20.74%) vs 214 stable; groundedness 0.9143 vs 0.7874, gain 0.1269, Welch p 7.70e-31 |
| Canary safety | tool errors 9.32% vs 8.79%; p95 2801.6 vs 2730.9 ms; refusal 3.57% vs 10.75%; cost $0.001937 vs $0.001802 |
| Canary decision | **promote_canary** |

Gate and tests:

| Item | Result |
| --- | --- |
| Input drift detected on day 8 | PASS |
| Quality drift detected on day 10 | PASS |
| Tool error alert after degradation | PASS |
| No baseline false alerts | PASS |
| Feedback loop flagged intents | PASS |
| Judge trusted | PASS |
| Shadow recommends candidate after drift | PASS |
| Canary decision made | PASS |
| Monitoring log PHI hits = 0 | PASS |
| Monitoring & Online Eval Gate | **PASS** |
| pytest | **62 passed** |

Limitations: groundedness, judge scores, feedback, latency, and cost are simulated, and the mock judge is deterministic noise around the simulated truth. Output drift flags appear on day 8, before the stale index on day 10, because new topics lower groundedness slightly; read drift flags together with quality alerts. The latency p95 alert fired once on day 9 before the tool degradation, a reminder that single-day alerts need confirmation. Feedback is sparse, so some weak intents are not flagged by feedback alone.

## Hands-On Exercise (60 to 90 Minutes)

1. **(10 min) Read `exercise/simulated_production.py`**: 14 days of traffic, injected drift events, embeddings, redaction.
2. **(10 min) Read `exercise/monitoring.py`**: daily metrics, baseline-relative and absolute alert thresholds.
3. **(10 min) Read `exercise/drift.py`**: PSI for numeric and categorical features, KS test, centroid shift, threshold calibration.
4. **(10 min) Read `exercise/feedback.py` and `exercise/online_eval.py`**: feedback queue, shadow eval, sampled judge, canary comparison.
5. **(10 min) Run `python3 run_day67_pipeline.py`** and inspect `production_log.csv`, `daily_metrics.csv`, `drift_report.csv`, `feedback_queue.json`, `online_eval.json`, `monitoring_gate.json`, and `run_output.txt`.
6. **(10 min) Run `python3 -m pytest -v`** (62 passed).
7. **(10 min) Read `exercise/snowflake_monitoring_reference.md`**: event tables, PSI in SQL, vector centroid shift, Cortex sampled judge, alerts (reference only).
8. **(optional) Change the groundedness floor** in `monitoring.py` to 0.80 and see which day the alert first fires, then restore 0.85.

## Commit Steps

```bash
cd ds-genai-90-days
git pull
git add days/day67
git -c user.name="Todor Papazov" -c user.email="127812618+TodorPapazov@users.noreply.github.com" commit -m "Add Day 67 exercise: production agent monitoring"
git push
```

## Key Interview Talking Points

- Monitor agents with operational metrics (latency p50/p95, tool-call errors, cost) and quality metrics (groundedness, refusal rate), with thresholds tied to a baseline and to safety floors.
- Detect input drift with PSI, KS tests, and embedding centroid shift against a reference window; monitor output and quality drift separately.
- Input drift is an early warning: it can arrive before quality drops, and quality can drop without input drift.
- Feedback loops turn thumbs and clinician corrections into flagged intents, review queues, and new evaluation examples, while keeping logs de-identified.
- Online evaluation combines shadow evaluation, sampled LLM-as-judge (validated against known scores), and canary comparison with clear promote, extend, or rollback rules.
- Single-day alerts can be noisy; confirm with a second signal or a second day before acting.

## Looking Ahead to Day 68

Tomorrow on Day 68, the last agents and evals day, you will build a Week 10 mini project: an end-to-end clinical discharge assistant that combines RAG, tools, safety, cost governance, monitoring, and evaluation, and prepares you for the Days 69-95 healthcare capstone with Streamlit.
