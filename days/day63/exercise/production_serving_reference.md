# Production Serving Reference (Day 63)

This note maps the local Day 63 FastAPI clinical agent stack to production healthcare AI platforms. Every example uses simulated patient tokens only (`PAT_001..PAT_080`, zero real PHI) and contains no credentials.

## 1. Component Mapping

| Day 63 Local Component | Docker / Kubernetes | OpenTelemetry / Prometheus | Snowpark Container Services (SPCS) / Snowflake Cortex Agents |
| --- | --- | --- | --- |
| `app.py` FastAPI service (`uvicorn app:hardened_app`) | Container image, Deployment with N replicas, ClusterIP Service | `opentelemetry-instrumentation-fastapi` auto-spans per route | SPCS service spec exposing endpoint `clinical-api` on port 8000 |
| `GET /healthz` liveness | `livenessProbe: httpGet /healthz` | `up` metric, restart alerts | SPCS readiness/health check path |
| `GET /readyz` readiness + circuit state | `readinessProbe: httpGet /readyz`, removes pod from Service on failure | gauge `clinical_circuit_state{tool=...}` | Service status + endpoint health in `SHOW SERVICE CONTAINERS` |
| Per-caller token bucket (`controls.py`) | Ingress/API gateway rate limit (Envoy, NGINX, Kong) backed by Redis | counter `clinical_rate_limited_total{caller=...}` | Gateway or app-level limiter; per-caller quotas stored in a table |
| Concurrency gate (HTTP 503) | HPA on in-flight requests, pod limits | histogram `clinical_in_flight` | Scale `MIN_INSTANCES`/`MAX_INSTANCES` of the service |
| Idempotency-Key cache | Shared Redis with TTL | counter `clinical_idempotent_replays_total` | Hybrid table keyed by caller + idempotency key with expiry task |
| SSE `/v1/clinical-agent/stream` | Disable proxy buffering (`X-Accel-Buffering: no`) | TTFT histogram | Cortex Agents REST streaming responses (SSE-style event stream) |
| PHI redaction (`privacy.py`) | Sidecar log scrubber | span processor redaction before export | Masking policies and row access policies on output tables |
| `tracer.py` OpenInference spans | OTLP exporter to collector | Prometheus metrics + Tempo/Jaeger traces | Event tables for trace and log telemetry |
| `run_load_test.py` SLO gate | CI job (GitHub Actions) blocking merges on exit 1 | SLO dashboards and burn-rate alerts | Scheduled task evaluating SLO table, alerting on gate failure |

## 2. SLO and Error Budget Formulas

- Availability SLI = 1 - (server errors 5xx excluding controlled 503 sheds) / admitted requests.
- Error budget = 1 - SLO target. For a 99.0% availability SLO the budget is 1.0%.
- Error budget remaining = 1 - (observed error rate / error budget). Negative means the budget is exhausted.
- Latency SLO: p95 end-to-end latency <= 150 ms; streaming SLO: p95 TTFT <= 60 ms.
- Burn rate = observed error rate / error budget. A burn rate above 1 consumes the budget faster than planned.

## 3. Snowflake SPCS / Cortex Agents (Credit-Aware)

- Run ingestion, audit logging, and SLO aggregation on a dedicated `X-SMALL` warehouse with `AUTO_SUSPEND = 60` and `AUTO_RESUME = TRUE`.
- Keep simulated serving logs in an isolated schema (for example `SERVING_SANDBOX`) with no grants to production EHR tables.
- Store only redacted request and response text; keep caller identity as a service label, never patient identifiers.

```sql
CREATE WAREHOUSE IF NOT EXISTS CLINICAL_SERVING_WH
  WAREHOUSE_SIZE = 'XSMALL'
  AUTO_SUSPEND = 60
  AUTO_RESUME = TRUE
  INITIALLY_SUSPENDED = TRUE;

CREATE TABLE IF NOT EXISTS SERVING_SANDBOX.API_REQUEST_LOG (
  request_id STRING, caller STRING, endpoint STRING, status_code INT,
  latency_ms FLOAT, ttft_ms FLOAT, idempotent_replay BOOLEAN, redacted_answer STRING,
  logged_at TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP()
);

SELECT DATE_TRUNC('hour', logged_at) AS hr,
       COUNT(*) AS requests,
       APPROX_PERCENTILE(latency_ms, 0.95) AS p95_latency_ms,
       APPROX_PERCENTILE(ttft_ms, 0.95) AS p95_ttft_ms,
       AVG(IFF(status_code >= 500 AND status_code <> 503, 1, 0)) AS error_rate,
       1 - AVG(IFF(status_code >= 500 AND status_code <> 503, 1, 0)) / 0.01 AS error_budget_remaining
FROM SERVING_SANDBOX.API_REQUEST_LOG
GROUP BY hr
ORDER BY hr;
```

## 4. Docker and Kubernetes Sketch

```dockerfile
FROM python:3.13-slim
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["uvicorn", "app:hardened_app", "--host", "0.0.0.0", "--port", "8000"]
```

```yaml
livenessProbe:
  httpGet: { path: /healthz, port: 8000 }
  periodSeconds: 10
readinessProbe:
  httpGet: { path: /readyz, port: 8000 }
  periodSeconds: 5
```

Day 64 builds on this sketch: containerizing the API, health probes, structured JSON logging, and CI/CD canary rollouts.

## 5. Safety Notes

- Demo caller keys in `controls.py` are local placeholders for this exercise, not real credentials.
- Never log raw prompts or answers containing PHI; always export redacted text.
- 429 and 503 are controlled protective responses, not silent failures; clients must honor `Retry-After`.
