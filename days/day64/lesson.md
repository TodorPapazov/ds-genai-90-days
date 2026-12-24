# Day 64: Containerizing and Deploying the Clinical Agent API with Docker, Health Probes, Structured Logging, and CI/CD Canary Rollouts

**95-Day Data Science + Gen AI Learning Plan**

## Core Concept

Yesterday (Day 63) you productionized the clinical agent behind a FastAPI serving layer with SSE streaming, rate limits, idempotency, and production SLOs. Today you package that service into a container and release new versions safely. A correct API can still cause harm in production if its image runs as root, hides secrets badly, gives the platform no health signal, writes PHI into logs, or is switched to 100% of traffic in one step.

You prepare the Day 63 service for deployment with simulated healthcare data only (`PAT_001..PAT_080`, zero real PHI):

1. **Multi-stage Dockerfile**: a builder stage installs dependencies into a virtual environment; a slim runtime stage (`python:3.12.8-slim-bookworm`, pinned) copies only the virtual environment and app files.
2. **Non-root container hardening**: `USER appuser` (UID 10001), read-only root filesystem with tmpfs for `/tmp`, all Linux capabilities dropped, `no-new-privileges`, and memory, CPU, and PID limits in `docker-compose.yml`. A `.dockerignore` keeps `.env`, keys, and `.git` out of the build context.
3. **Health probes**: `HEALTHCHECK` and orchestrator probes call `/healthz` (liveness: restart if dead) and `/readyz` (readiness: stop sending traffic if not ready).
4. **PHI-redacted structured JSON logging**: one JSON object per line with `timestamp`, `level`, `message`, `request_id` (from `X-Request-ID`), `version`, and `stage`, with PHI redacted before writing.
5. **12-factor config and secret hygiene**: settings come from environment variables; secrets are injected at runtime and never baked into images, compose files, or workflows.
6. **CI/CD canary rollouts with rollback gates**: 5% -> 25% -> 50% -> 100%, gating each stage on canary error rate <= 1.0%, canary p95 latency <= 150 ms, readiness probe pass rate >= 99%, and zero PHI leaks. A GitHub Actions reference workflow and SPCS / Kubernetes references are included.

## What Ran Locally vs Reference

- **Ran locally on the lesson box**: the static container audit (Docker is not installed on the box, so `container_audit.py` parses the Dockerfile, `.dockerignore`, and compose files as text), live HTTP calls to `/healthz` and `/readyz` on the Day 63 FastAPI app started with uvicorn (both HTTP 200), the deterministic canary rollout simulation (seed 64), structured logging, and pytest.
- **Reference only**: `docker build` / `docker compose up`, image scanning, Kubernetes manifests, the GitHub Actions workflow (`exercise/workflows/ci_cd_canary.yml`, stored outside `.github/workflows/` so it never triggers in this repo), and Snowpark Container Services. SPCS compute pools and warehouses consume Snowflake credits; the reference uses `CPU_X64_XS` with `AUTO_SUSPEND_SECS = 60` and an X-Small warehouse.

## Rollout Flow

```text
commit -> pytest + container audit -> build pinned multi-stage image -> scan -> push immutable tag
       -> deploy canary 5%  -> gates -> 25% -> gates -> 50% -> gates -> 100% -> gates -> release complete
                                   any gate fails -> shift 100% back to stable (auto-rollback)
```

## Verified Local Results (3 Scenarios x 2,000 Simulated Requests, Deterministic Seed 64)

All results come directly from `python3 run_day64_pipeline.py` and `python3 -m pytest -v`:

| Item | Result |
| --- | --- |
| Container audit, hardened multi-stage image | **12/12 controls (100.0%), PASS**, final USER `appuser` |
| Container audit, naive single-stage image | **0/12 controls (0.0%), FAIL**, final USER `root`, 1 baked secret literal |
| Secret hygiene | missing secret detected: yes; placeholder secret detected: yes |
| Live probes (uvicorn, Day 63 app) | `/healthz` 200, `/readyz` 200, X-Request-ID echoed |
| Structured JSON logs | **490 lines**, 0 missing required fields, 475 lines redacted, **0 lines with PHI after redaction**, 0 with secrets |
| pytest | **47 passed** |

| Scenario | Strategy | Blast radius | Failed requests on buggy version | Overall error rate | Overall p95 | PHI leak attempts | Final state | Release gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **A: healthy v2.1** | Hardened canary | **0/2,000 (0.0%)** | 0 | 0.35% | 77.815 ms | 0 | serving 100% v2.1 | **PASS** (promoted) |
| **B: buggy v2.2** | Hardened canary | **25/2,000 (1.25%)** | 3 | 0.50% | 80.392 ms | 1 | rolled back to v2.0 | **PASS** (auto-rollback worked) |
| **C: buggy v2.2** | Naive direct to 100% | **2,000/2,000 (100.0%)** | 263 | 13.15% | 288.565 ms | 82 | still serving v2.2 | **FAIL** |

Stage details:

| Scenario | Stage | Canary weight | Canary requests | Canary errors | Canary p95 | Readiness | PHI leak attempts | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 1 | 5% | 25 | 0 (0.00%) | 68.559 ms | 100% | 0 | promote |
| A | 2 | 25% | 125 | 0 (0.00%) | 70.293 ms | 100% | 0 | promote |
| A | 3 | 50% | 250 | 0 (0.00%) | 69.701 ms | 100% | 0 | promote |
| A | 4 | 100% | 500 | 4 (0.80%) | 70.313 ms | 100% | 0 | promote to 100% |
| B | 1 | 5% | 25 | 3 (12.00%) | 306.622 ms | 55% | 1 | **rollback** (all 4 gates failed) |
| B | 2 to 4 | 0% | 0 | stable only | n/a | n/a | 0 | stable after rollback |
| C | 1 to 4 | 100% | 500 each | 55, 59, 76, 73 | 274.489 to 296.864 ms | n/a | 17, 24, 20, 21 | direct 100%, no gate |

**Blast radius reduction, hardened canary vs naive direct deploy (buggy v2.2): 98.75%.** Pipeline release decision: **PASS**.

## Hands-On Exercise (60 to 90 Minutes)

1. **(10 min) Compare `exercise/Dockerfile` and `exercise/naive_Dockerfile`** and list every hardening difference.
2. **(10 min) Review `exercise/.dockerignore` and `exercise/docker-compose.yml`**: non-root user, read-only filesystem, dropped capabilities, resource limits, readiness healthcheck, secret from host environment.
3. **(10 min) Study `exercise/config.py` and `exercise/logging_utils.py`**: 12-factor settings, public view that hides secrets, baked-secret detection, PHI-safe JSON logs.
4. **(10 min) Run `python3 container_audit.py`**: hardened 12/12 (exit 0).
5. **(15 min) Read `exercise/canary_rollout.py`**: stages, gates, rollback, blast radius, three scenarios.
6. **(10 min) Run `python3 run_day64_pipeline.py`** and inspect `container_audit.json`, `canary_rollout_log.csv`, `canary_summary.csv`, `release_gate.json`, `structured_logs.jsonl`, and `run_output.txt`.
7. **(10 min) Run `python3 -m pytest -v`** (47 passed).
8. **(5 min) Read `exercise/deployment_reference.md`**: local Docker commands, SPCS compute pool and service spec, Kubernetes Deployment with liveness and readiness probes, and canary weights.

## Key Interview Talking Points

- Multi-stage builds and pinned slim base images shrink image size and attack surface and make builds repeatable.
- Run containers as non-root, with a read-only filesystem, dropped capabilities, and resource limits.
- Separate liveness (restart) from readiness (remove from traffic); confusing them causes restart loops or dropped requests.
- Emit structured JSON logs with request ID, version, and stage, and redact PHI before writing.
- Keep configuration in the environment and inject secrets at runtime; never bake them into images.
- Use staged canary rollouts with automatic rollback gates to bound blast radius; measure exposure, not just success.

## Looking Ahead to Day 65

Tomorrow on Day 65, you will cover agent security, RBAC, audit trails, and healthcare compliance controls.
