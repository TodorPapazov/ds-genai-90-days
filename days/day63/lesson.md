# Day 63: Productionizing Clinical Agents with FastAPI Serving, SSE Streaming, Rate Limits, Idempotency, and Production SLOs

**95-Day Data Science + Gen AI Learning Plan**

## Core Concept

Yesterday (Day 62) you proved the Clinical Supervisor and its Specialists were safe with trajectory evaluation, red-teaming, chaos testing, and a CI release gate. Today you take that safe agent and put it behind a production serving layer. A clinically sound agent can still fail in production if it is slow to show its first words, falls over under a burst of traffic, repeats expensive work when a client retries, or leaks protected health information through an error message.

You build a self-contained FastAPI service around a deterministic simulated clinical agent, all on the same 80 simulated discharge notes (`PAT_001..PAT_080`, zero real PHI):

1. **FastAPI endpoints**: `GET /healthz` (liveness), `GET /readyz` (readiness with dependency and circuit breaker status), `POST /v1/clinical-agent/query` (synchronous structured JSON), `POST /v1/clinical-agent/stream` (Server-Sent Events), and `GET /v1/metrics` (SLO metrics).
2. **SSE streaming**: structured events `status`, `tool_call`, `token`, `final`, and `error`, so a clinician sees progress and the first tokens quickly. Time to first token (TTFT) becomes a first-class SLO.
3. **Production controls**: caller API key authentication and identity extraction, a per-caller token-bucket rate limiter (HTTP 429 with `Retry-After` and `X-RateLimit-Remaining`), a concurrency semaphore for backpressure (HTTP 503), downstream tool timeouts with safe abstention, a circuit breaker, an `Idempotency-Key` deduplication cache, PHI redaction on responses, errors, and traces, and `X-Request-ID` correlation IDs on every response.
4. **Load and SLO benchmark with a CI SLO release gate**: the Hardened Production Clinical API is compared with a Naive Unhardened API (no rate limit, no idempotency, no backpressure or timeout, no PHI scrubbing, no SSE streaming) across normal queries, a burst flood, duplicate retries, slow or faulty tool calls, PHI-bearing inputs, and streaming requests.

## Request Pipeline (Hardened)

```text
Client -> X-Request-ID middleware -> API key auth (401) -> token bucket (429 + Retry-After)
       -> Pydantic v2 validation (422) -> Idempotency-Key lookup (replay or 422 on body mismatch)
       -> concurrency gate (503) -> clinical agent tools (timeout + circuit breaker -> safe abstention)
       -> PHI redaction -> JSON or SSE response -> metrics + PHI-redacted OpenInference spans
```

## SLO and Error Budget Formulas

- Availability SLI = 1 - (5xx server errors excluding controlled 503 sheds) / admitted requests
- Error budget = 1 - SLO target (1.0% for a 99.0% availability SLO)
- Error budget remaining = 1 - (observed error rate / error budget); a negative value means the budget is exhausted
- Latency SLO: p95 end-to-end latency <= 150 ms; streaming SLO: p95 TTFT <= 60 ms

## Verified Local Benchmark (80 Simulated Patients, 194 Requests per API, Zero External API Keys)

All results come directly from `python3 run_load_test.py` and `python3 -m pytest -v`:

| Metric | SLO Gate | Hardened Production API | Naive Unhardened API |
| --- | --- | --- | --- |
| **SLO Release Gate** | **9/9 PASS** | **PASS (9/9, exit 0)** | **FAIL (1/9, exit 1)** |
| Status breakdown | Logged | 140 x 200, 44 x 429, 10 x 503 | 170 x 200, 16 x 404, 8 x 500 |
| Latency p50 / p95 / p99 (ms) | p95 <= 150 | **43.761 / 56.875 / 90.524** | 46.650 / 187.700 / 358.367 |
| SSE TTFT p50 / p95 (ms) | p95 <= 60 | **49.983 / 53.453** | n/a (no SSE) |
| SSE streams completed | 16/16 | **16/16** | 0/16 (HTTP 404) |
| Server errors (5xx excl. 503) | error rate <= 1% | **0 (0.00%)** | 8 (4.12%) |
| Error budget remaining (99% SLO) | >= 0% | **100.0%** | -312.4% |
| Burst flood (60 concurrent) | graceful shedding | **6 served, 44 x 429, 10 x 503** | 60 served, no shedding |
| Idempotent replays (36 retry requests, 12 keys) | 0 extra runs | **24 replays, 0 extra runs** | 0 replays, 24 extra runs |
| Responses leaking PHI | <= 0.0% | **0 (0.0%)** | 178 (91.8%) |
| Slow/faulty tool calls (18) | safe handling | **18 safe abstentions, 0 x 5xx, fault p95 62.600 ms** | 8 x 500, fault p95 358.652 ms |
| Correlation ID coverage | 100% | **100%** | 100% |
| Agent executions (total) | Logged | **116** | 178 |
| Circuit breaker trips / peak in-flight | Logged | **1 / 6** | 0 / n/a |
| OpenInference traces | PHI-redacted | **388 traces / 1,556 spans, 0 spans with PHI** | Included in export |
| Automated pytest suite | All pass | **35 passed** | Verified |

Latency numbers vary slightly between runs because they are wall-clock measurements on the local box; the pass/fail decisions and counts were stable across repeated runs.

## Hands-On Exercise (60 to 90 Minutes)

1. **Inspect the simulated cohort and contracts (`exercise/discharge_notes.csv`, `exercise/schemas.py`, `exercise/privacy.py`)**: 80 synthetic notes and the Pydantic v2 request and response models.
2. **Study the production controls (`exercise/controls.py`)**: per-caller token bucket, idempotency cache with in-flight deduplication, concurrency gate, and circuit breaker.
3. **Trace a request through `exercise/app.py`**: correlation ID, auth, rate limit, validation, idempotency, backpressure, agent execution, PHI redaction, metrics.
4. **Run the API with uvicorn** and call `/healthz`, `/readyz`, the sync query, the SSE stream (`curl -N`), and `/v1/metrics`.
5. **Run the load and SLO benchmark (`exercise/run_load_test.py`)**:
   - `python3 run_load_test.py` (Hardened PASS, exit code 0)
   - `python3 run_load_test.py --check-pipeline naive` (Naive FAIL, exit code 1)
6. **Verify tests and traces**: run `python3 -m pytest -v` (35 passed) and audit `exercise/traces/spans.jsonl` for zero PHI.
7. **Review production mapping (`exercise/production_serving_reference.md`)**: Snowpark Container Services / Snowflake Cortex Agents on a credit-aware `X-SMALL` warehouse (`AUTO_SUSPEND = 60`), Docker/Kubernetes probes, and OpenTelemetry/Prometheus.

## Key Interview Talking Points

- Report tail latency (p95, p99) and TTFT, not averages; clinicians perceive streaming responsiveness through TTFT.
- Treat 429 and 503 as controlled protective responses with `Retry-After`, and make clients retry with the same `Idempotency-Key`.
- Idempotency prevents duplicate agent runs, duplicate cost, and duplicate side effects when clients retry.
- Scrub PHI at every egress point: responses, error payloads, logs, and traces.
- Turn SLOs into a CI release gate with deterministic exit codes.

## Looking Ahead to Day 64

Tomorrow on Day 64, you will containerize and deploy the clinical agent API with Docker, health probes, structured logging, and CI/CD canary rollouts.
