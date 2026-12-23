# Day 63 Exercise: Productionizing Clinical Agents with FastAPI Serving, SSE Streaming, Rate Limits, Idempotency, and Production SLOs

Serve the simulated clinical agent (built and evaluated on Days 60 to 62) behind a hardened FastAPI API, then benchmark it against a naive unhardened API with a load and SLO release gate. All data is simulated: 80 synthetic discharge notes (`PAT_001` to `PAT_080`, zero real PHI). No API keys for any external service are required.

## Files

- `app.py`: FastAPI app factory `create_app("hardened" | "naive")` with endpoints, middleware, and SLO metrics
- `agent.py`: deterministic simulated clinical agent with tool calls, token streaming, timeouts, and circuit breaker hooks
- `controls.py`: caller identity, per-caller token bucket, idempotency cache, concurrency gate, circuit breaker
- `privacy.py`: PHI redaction and detection for responses, errors, and traces
- `schemas.py`: Pydantic v2 request/response contracts
- `tracer.py`: OpenInference-style PHI-redacted span export (`traces/spans.jsonl`, `traces/spans.csv`)
- `run_load_test.py`: load and SLO benchmark plus CI SLO release gate
- `tests/test_day63_api.py`: pytest suite
- `production_serving_reference.md`: mapping to SPCS / Cortex Agents, Docker/Kubernetes, OpenTelemetry/Prometheus

## Setup

```bash
python3 -m pip install fastapi uvicorn httpx pytest
```

## Step-by-Step (60 to 90 minutes)

1. **(10 min) Inspect the data and contracts.** Open `discharge_notes.csv` (80 simulated notes), `schemas.py`, and `privacy.py`.
2. **(10 min) Read the production controls.** Study `controls.py`: token bucket per caller, idempotency cache with in-flight deduplication, concurrency gate, and circuit breaker.
3. **(15 min) Read the serving layer.** In `app.py`, trace one request through correlation ID, API key auth, rate limit, validation, idempotency lookup, backpressure, agent execution, PHI redaction, and metrics.
4. **(10 min) Run the API locally and call it.**
   ```bash
   uvicorn app:hardened_app --port 8000
   curl -s localhost:8000/healthz
   curl -s localhost:8000/readyz
   curl -s -X POST localhost:8000/v1/clinical-agent/query -H "X-API-Key: demo-key-ward-a" \
     -H "Content-Type: application/json" -d '{"patient_id":"PAT_001","question":"Summarize discharge medications."}'
   curl -N -X POST localhost:8000/v1/clinical-agent/stream -H "X-API-Key: demo-key-ward-a" \
     -H "Content-Type: application/json" -d '{"patient_id":"PAT_002","question":"Any medication safety concerns?"}'
   curl -s localhost:8000/v1/metrics -H "X-API-Key: demo-key-ward-a"
   ```
   The `X-API-Key` values are local demo placeholders, not real credentials.
5. **(15 min) Run the load and SLO benchmark.**
   ```bash
   python3 run_load_test.py                          # Hardened PASS, exit 0
   python3 run_load_test.py --check-pipeline naive   # Naive FAIL, exit 1
   python3 run_load_test.py                          # regenerate hardened artifacts
   ```
6. **(10 min) Run the pytest suite.**
   ```bash
   python3 -m pytest -v
   ```
7. **(10 min) Audit outputs.** Review `slo_summary.csv`, `load_test_results.csv`, `slo_gate.json`, `run_output.txt`, and confirm `traces/spans.jsonl` contains no PHI.
8. **(5 min) Review `production_serving_reference.md`** for the SPCS, Docker/Kubernetes, and OpenTelemetry mapping.

## Expected Results (lesson-box run)

- Hardened: SLO gate PASS (9/9 checks, exit 0); p95 latency well under 150 ms; SSE TTFT p95 under 60 ms; 0 server errors; 0 PHI leaks; 24 idempotent replays; burst shed with 429 and 503.
- Naive: SLO gate FAIL (1/9 checks, exit 1); slow-tool p95 above 150 ms; no SSE; 8 HTTP 500 errors; PHI leaked in responses; 24 extra duplicate agent runs.

## Git Commit Steps

```bash
git status
git add days/day63
git commit -m "Day 63: productionizing clinical agents with FastAPI serving, SSE, rate limits, idempotency, and SLOs"
git push origin main
```

## Safety Note

All patient records are 100% synthetic (`PAT_001..PAT_080`). Never place real PHI or real credentials in prompts, responses, logs, traces, or repositories.
