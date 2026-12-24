# Day 64 Exercise: Containerizing and Deploying the Clinical Agent API with Docker, Health Probes, Structured Logging, and CI/CD Canary Rollouts

Take the Day 63 FastAPI clinical agent service and prepare it for deployment: a hardened multi-stage Docker image, non-root runtime, liveness and readiness probes, PHI-redacted structured JSON logs, 12-factor configuration with secret hygiene, and a canary rollout controller that promotes or rolls back in stages (5% -> 25% -> 50% -> 100%). All data is simulated (80 synthetic discharge notes, `PAT_001` to `PAT_080`, zero real PHI).

## What Runs Locally vs Reference

- **Ran locally on the lesson box:** the static container audit (Docker is not installed on the box, so the audit parses the Dockerfile, .dockerignore, and compose files as text), live HTTP calls to `/healthz` and `/readyz` on the Day 63 FastAPI app started with uvicorn, the deterministic canary rollout simulation, structured logging, and pytest.
- **Reference only:** `docker build` / `docker compose up`, Kubernetes manifests, the GitHub Actions workflow, and Snowpark Container Services (SPCS). SPCS compute pools and warehouses consume Snowflake credits; the reference uses `CPU_X64_XS` with `AUTO_SUSPEND_SECS = 60` and an X-Small warehouse.

## Files

- `Dockerfile`: hardened multi-stage build (builder + slim runtime), pinned `python:3.12.8-slim-bookworm`, `USER appuser` (UID 10001), `HEALTHCHECK`
- `naive_Dockerfile`: single-stage image with common mistakes, used only for the side-by-side audit
- `.dockerignore`: keeps `.env`, keys, `.git`, caches, and traces out of the build context
- `docker-compose.yml`: non-root user, read-only root filesystem, tmpfs, all capabilities dropped, no-new-privileges, memory/CPU/PID limits, readiness healthcheck, secret from host environment
- `workflows/ci_cd_canary.yml`: reference GitHub Actions canary workflow (kept out of `.github/workflows/` so it never triggers here)
- `app.py`, `agent.py`, `controls.py`, `privacy.py`, `schemas.py`, `clinical_data.py`, `tracer.py`, `discharge_notes.csv`: the Day 63 clinical agent FastAPI service being containerized
- `config.py`: 12-factor environment configuration and secret hygiene validator
- `logging_utils.py`: structured JSON logger with `request_id`, `version`, `stage`, and PHI redaction
- `container_audit.py`: 12-control container audit scoring hardened vs naive
- `canary_rollout.py`: deterministic canary rollout controller and simulator with three scenarios
- `run_day64_pipeline.py`: runs the audit, live probes, and all three rollout scenarios and writes the outputs
- `tests/test_day64_deploy.py`: pytest suite
- `deployment_reference.md`: Docker, SPCS, Kubernetes, and GitHub Actions reference

## Step-by-Step (60 to 90 minutes)

1. **(10 min) Compare the Dockerfiles.** Read `Dockerfile` and `naive_Dockerfile` side by side. Find the floating `:latest` tag, the root user, `COPY . .`, the baked `API_KEY` placeholder, and the missing `HEALTHCHECK` in the naive file.
2. **(10 min) Review hardening at runtime.** Read `.dockerignore` and `docker-compose.yml`: non-root user, read-only filesystem, dropped capabilities, resource limits, readiness healthcheck, and the secret read from the host environment.
3. **(10 min) Study configuration and logging.** Read `config.py` (environment-driven settings, public view that hides secrets, baked-secret detection) and `logging_utils.py` (one JSON object per line with `request_id`, `version`, `stage`, and PHI redaction).
4. **(10 min) Run the container audit.**
   ```bash
   python3 container_audit.py
   ```
   Hardened scores 12/12 (exit 0); naive scores 0/12.
5. **(15 min) Study the canary controller.** Read `canary_rollout.py`: stages 5% -> 25% -> 50% -> 100%, gates on canary error rate (<= 1.0%), p95 latency (<= 150 ms), readiness probe pass rate (>= 99%), and zero PHI leaks.
6. **(10 min) Run the full pipeline.**
   ```bash
   python3 run_day64_pipeline.py
   ```
   Inspect `container_audit.json`, `canary_rollout_log.csv`, `canary_summary.csv`, `release_gate.json`, `structured_logs.jsonl`, and `run_output.txt`.
7. **(10 min) Run the pytest suite.**
   ```bash
   python3 -m pytest -v
   ```
8. **(5 to 10 min, optional, on your own machine with Docker)** Build both images, confirm the hardened container runs as `uid=10001(appuser)`, and check `docker inspect` reports `healthy`.
9. **(5 min) Read `deployment_reference.md`** for SPCS (`CPU_X64_XS`, `AUTO_SUSPEND_SECS = 60`), Kubernetes probes and canary weights, and the CI/CD workflow.

## Expected Results (lesson-box run)

- Container audit: Hardened 12/12 (PASS) vs Naive 0/12 (FAIL).
- Live probes on the Day 63 FastAPI app: `/healthz` 200, `/readyz` 200.
- Scenario A (hardened canary, healthy v2.1): promoted through 5%, 25%, 50%, 100%; blast radius 0; release gate PASS.
- Scenario B (hardened canary, buggy v2.2): rolled back at the 5% stage; blast radius 25/2,000 requests (1.25%); release gate PASS because the rollback worked.
- Scenario C (naive direct-to-100%, buggy v2.2): blast radius 2,000/2,000 requests (100.0%); release gate FAIL.
- Structured logs: 0 lines containing PHI after redaction.
- pytest: 47 passed.

## Git Commit Steps

```bash
git status
git add days/day64
git commit -m "Day 64: containerizing and deploying the clinical agent API with Docker, health probes, structured logging, and canary rollouts"
git push origin main
```

## Safety Note

All patient records are 100% synthetic. Never bake real credentials into images, compose files, or workflows, and never log real PHI.
