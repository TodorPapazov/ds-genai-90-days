# Deployment Reference (Day 64)

This note maps the local Day 64 exercise to production deployment targets for the clinical agent API. Every example uses simulated patient tokens only (`PAT_001..PAT_080`, zero real PHI) and contains no real credentials.

## 0. What Ran Locally vs What Is a Reference

| Item | Where it ran | Notes |
| --- | --- | --- |
| `container_audit.py` static audit of `Dockerfile`, `naive_Dockerfile`, `.dockerignore`, `docker-compose.yml` | Locally on the lesson box | Text parsing, no Docker daemon (Docker is not installed on the box) |
| `/healthz` and `/readyz` probe calls on the Day 63 FastAPI app | Locally on the lesson box | uvicorn started on 127.0.0.1; both probes returned HTTP 200 |
| `canary_rollout.py` three rollout scenarios | Locally on the lesson box | Deterministic simulation (seed 64), 2,000 simulated requests per scenario |
| Structured JSON logging and PHI redaction | Locally on the lesson box | `structured_logs.jsonl` |
| `docker build`, `docker compose up`, image scan | Reference only | Run these on your own machine with Docker Desktop or Docker Engine |
| Kubernetes Deployment, probes, canary weights | Reference only | Not executed |
| GitHub Actions `workflows/ci_cd_canary.yml` | Reference only | Stored outside `.github/workflows/` so it never triggers in the docs repo |
| Snowpark Container Services compute pool and service | Reference only | Not executed; would consume Snowflake credits |

## 1. Local Docker Commands (reference, run on your own machine)

```bash
docker build -t clinical-agent-api:2.1.0 -f Dockerfile .
docker build -t clinical-agent-api:naive -f naive_Dockerfile .
docker image ls clinical-agent-api            # compare image sizes
docker run --rm clinical-agent-api:2.1.0 id    # expect uid=10001(appuser)
export CLINICAL_API_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(16))')"
docker compose up -d
docker inspect --format '{{.State.Health.Status}}' clinical-agent-api   # expect healthy
curl -s localhost:8000/readyz
docker compose down
```

## 2. Snowpark Container Services (SPCS) Reference

SPCS runs your container image inside Snowflake. Compute pools and warehouses consume credits while active, so keep them small and auto-suspend quickly.

```sql
-- Smallest CPU pool for a demo; suspends after 60 seconds idle to limit credit use.
CREATE COMPUTE POOL IF NOT EXISTS CLINICAL_API_POOL
  MIN_NODES = 1
  MAX_NODES = 1
  INSTANCE_FAMILY = CPU_X64_XS
  AUTO_SUSPEND_SECS = 60
  AUTO_RESUME = TRUE
  INITIALLY_SUSPENDED = TRUE;

-- X-Small warehouse for SQL analysis of service logs (also auto-suspends after 60 seconds).
CREATE WAREHOUSE IF NOT EXISTS CLINICAL_DEPLOY_WH
  WAREHOUSE_SIZE = 'XSMALL'
  AUTO_SUSPEND = 60
  AUTO_RESUME = TRUE
  INITIALLY_SUSPENDED = TRUE;

CREATE IMAGE REPOSITORY IF NOT EXISTS CLINICAL_AGENT_REPO;

-- Push the image from your machine (after docker login to the repository URL from SHOW IMAGE REPOSITORIES):
--   docker build --platform linux/amd64 -t <repo_url>/clinical-agent-api:2.1.0 .
--   docker push <repo_url>/clinical-agent-api:2.1.0

CREATE SERVICE IF NOT EXISTS CLINICAL_AGENT_API
  IN COMPUTE POOL CLINICAL_API_POOL
  FROM SPECIFICATION $$
spec:
  containers:
    - name: clinical-agent-api
      image: /clinical_db/clinical_schema/clinical_agent_repo/clinical-agent-api:2.1.0
      env:
        APP_ENV: production
        APP_VERSION: "2.1.0"
        DEPLOY_STAGE: spcs
      secrets:
        - snowflakeSecret: clinical_api_key_secret
          secretKeyRef: api_key
          envVarName: CLINICAL_API_KEY
      readinessProbe:
        path: /readyz
        port: 8000
      resources:
        requests:
          cpu: 0.5
          memory: 512Mi
        limits:
          cpu: 1
          memory: 1Gi
  endpoints:
    - name: clinical-api
      port: 8000
      public: true
$$
  MIN_INSTANCES = 1
  MAX_INSTANCES = 1
  QUERY_WAREHOUSE = CLINICAL_DEPLOY_WH;

SHOW SERVICES LIKE 'CLINICAL_AGENT_API';
SHOW SERVICE CONTAINERS IN SERVICE CLINICAL_AGENT_API;
SELECT SYSTEM$GET_SERVICE_STATUS('CLINICAL_AGENT_API');

-- Read container logs from the account event table (logs are PHI-redacted JSON from logging_utils.py).
SELECT TIMESTAMP, VALUE
FROM CLINICAL_DB.TELEMETRY.EVENTS
WHERE RESOURCE_ATTRIBUTES:"snow.service.name" = 'CLINICAL_AGENT_API'
ORDER BY TIMESTAMP DESC
LIMIT 50;

-- Stop credit consumption when finished.
ALTER SERVICE CLINICAL_AGENT_API SUSPEND;
ALTER COMPUTE POOL CLINICAL_API_POOL SUSPEND;
```

Credit notes:
- A compute pool bills credits per hour per node while active, even with no requests; `AUTO_SUSPEND_SECS = 60` releases it quickly when idle.
- `CPU_X64_XS` is the smallest CPU instance family and is enough for this simulated demo.
- Suspend services and pools after testing, and check `SNOWFLAKE.ACCOUNT_USAGE.METERING_HISTORY` for compute pool credits.
- SPCS does not shift traffic by percentage natively the way a service mesh does; for canary analysis, run the stable and candidate services side by side and compare their logged metrics, or place a gateway in front that supports weighted routing.

## 3. Kubernetes Reference (Deployment, Probes, Canary)

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: clinical-agent-api-canary
  labels:
    app: clinical-agent-api
    track: canary
spec:
  replicas: 1          # stable Deployment runs more replicas; the Service spreads traffic by pod count
  selector:
    matchLabels:
      app: clinical-agent-api
      track: canary
  template:
    metadata:
      labels:
        app: clinical-agent-api
        track: canary
    spec:
      securityContext:
        runAsNonRoot: true
        runAsUser: 10001
        seccompProfile:
          type: RuntimeDefault
      containers:
        - name: api
          image: ghcr.io/example-org/clinical-agent-api:2.1.0
          ports:
            - containerPort: 8000
          env:
            - name: APP_VERSION
              value: "2.1.0"
            - name: DEPLOY_STAGE
              value: canary-5
            - name: CLINICAL_API_KEY
              valueFrom:
                secretKeyRef:
                  name: clinical-agent-secrets
                  key: api-key
          securityContext:
            allowPrivilegeEscalation: false
            readOnlyRootFilesystem: true
            capabilities:
              drop: ["ALL"]
          livenessProbe:
            httpGet:
              path: /healthz
              port: 8000
            initialDelaySeconds: 10
            periodSeconds: 15
            failureThreshold: 3
          readinessProbe:
            httpGet:
              path: /readyz
              port: 8000
            initialDelaySeconds: 5
            periodSeconds: 10
            failureThreshold: 2
          resources:
            requests:
              cpu: 250m
              memory: 256Mi
            limits:
              cpu: "1"
              memory: 512Mi
---
apiVersion: v1
kind: Service
metadata:
  name: clinical-agent-api
spec:
  selector:
    app: clinical-agent-api     # selects both stable and canary pods
  ports:
    - port: 80
      targetPort: 8000
```

Canary weights: with plain Kubernetes Services, traffic is split roughly by the number of ready pods (for example 1 canary pod and 19 stable pods gives about 5%). For exact weights use a service mesh or ingress that supports weighted routing (Istio VirtualService weights, Argo Rollouts, Flagger), driven by the same gates used in `canary_rollout.py`: canary error rate <= 1.0%, p95 <= 150 ms, readiness pass rate >= 99%, zero PHI leaks.

Probe rules of thumb:
- Liveness (`/healthz`): is the process alive? Failure restarts the container. Keep it cheap and independent of downstream systems.
- Readiness (`/readyz`): can this container serve traffic now? Failure removes it from Service endpoints without restarting it.
- Startup probe (optional): protects slow-starting model loads from premature liveness restarts.

## 4. GitHub Actions Reference

See `workflows/ci_cd_canary.yml`: test, audit, build, scan, push an immutable image tagged with the commit SHA, deploy at 5%, evaluate the gate, then promote to 25%, 50%, and 100% with a gate after each stage and `rollback.sh` on any failure.
