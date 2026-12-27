# Day 67 Exercise: Production Agent Monitoring, Drift Detection, Feedback Loops, and Online Evaluation

Hands-on exercise (60 to 90 minutes) for the simulated clinical discharge assistant.
**Simulated healthcare data only** (deterministic seed 67, simulated patient ids SIM-PAT-###, simulated discharge notes and readmission risk, zero real PHI).

## What you monitor

14 simulated production days x 90 requests = 1260 requests from the clinical discharge assistant.

- Days 1-7: baseline reference window (stable traffic, healthy agent).
- Day 8: input drift starts (new portal, remote-monitoring, and prior-auth questions, longer queries, more Oncology traffic).
- Day 10: quality drift starts (stale retrieval index lowers groundedness).
- Day 11: the lab lookup tool degrades (tool errors and latency rise).
- Day 12: canary release, 20% of traffic served by a candidate with a refreshed index.

The monitoring system must detect each injected event on the right day, raise no false alerts during the baseline, turn feedback into a review queue, and decide on the canary.

## Files

| File | Purpose |
| --- | --- |
| `simulated_production.py` | Deterministic simulated production traffic, hashed bag-of-words embeddings, PHI redaction for monitoring logs |
| `monitoring.py` | Daily metrics (latency p50/p95, tool-call error rate, groundedness, refusal rate, cost, thumbs down, clinician corrections) and alert thresholds |
| `drift.py` | PSI (numeric and categorical), two-sample KS test, embedding centroid shift, threshold calibration from baseline noise |
| `feedback.py` | Thumbs and clinician correction summaries by window and intent, flagged intents, de-identified feedback queue |
| `online_eval.py` | Shadow evaluation (paired), sampled mock LLM-as-judge with agreement checks, canary comparison (Welch t-test) and decision rules |
| `run_day67_pipeline.py` | Runs everything, writes all artifacts, evaluates the Monitoring & Online Eval Gate |
| `tests/test_day67_monitoring.py` | pytest suite |
| `snowflake_monitoring_reference.md` | Snowflake event tables, PSI in SQL, vector centroid shift, Cortex sampled judge, alerts (reference only, not run) |

## Run

```bash
pip install -r requirements.txt
python3 run_day67_pipeline.py     # exit 0 when the monitoring gate passes
python3 -m pytest -v
```

## Outputs

- `production_log.csv`: one row per simulated request (de-identified query text, metrics, feedback, judge and shadow scores)
- `daily_metrics.csv`: daily monitoring metrics, alerts, input and output drift flags
- `drift_report.csv`: PSI, KS, and centroid shift per day against the baseline
- `feedback_queue.json`: feedback summaries, flagged intents, review queue
- `online_eval.json`: shadow eval, sampled judge, canary comparison
- `monitoring_gate.json`: all metrics, thresholds, detection days, gate checks, and the gate result
- `run_output.txt`: human-readable summary
- `pytest_output.txt`: saved pytest run

## Gate criteria

Input drift detected on day 8, groundedness alert on day 10, tool error alert on or after day 11, no baseline false alerts, feedback loop flags intents, judge trusted (correlation and MAE), shadow eval recommends the candidate after drift, a canary decision is made, and monitoring log PHI hits = 0.

## Notes and limitations

- Groundedness, judge scores, feedback, latency, and cost are simulated; the mock judge is deterministic noise around the simulated truth.
- Output drift flags appear on day 8, before the stale index on day 10, because new topics lower groundedness slightly. Input drift and quality drift can overlap, so read drift flags together with the groundedness alert.
- Feedback is sparse: the portal intent had low groundedness but was not flagged, because its correction and thumbs-down rates stayed under the flag thresholds.
- The Snowflake SQL is reference only and was not run against a live Snowflake account.
