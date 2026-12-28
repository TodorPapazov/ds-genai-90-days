# Snowflake Cortex Reference for the Day 68 Mini Project (Reference Only)

> **Reference only.** The SQL below was **not run against a live Snowflake account**. No Snowflake
> connection was found on the lesson box (no ~/.snowflake/connections.toml and no SNOWFLAKE_* environment
> variables). Function names, arguments, and features can change; check the current Snowflake documentation
> before using them. All examples assume simulated data only (SIM-PAT-### ids, zero real PHI). Never put
> credentials in code, notebooks, or the repository.

## 1. Small warehouse with auto-suspend (credit control)

Use an X-Small warehouse that suspends after 60 seconds so idle time does not consume credits. Credits are
billed per second of warehouse runtime (60 second minimum per resume), plus Cortex token costs.

```sql
CREATE WAREHOUSE IF NOT EXISTS CLINICAL_AGENT_WH
  WAREHOUSE_SIZE = 'XSMALL'
  AUTO_SUSPEND = 60
  AUTO_RESUME = TRUE
  INITIALLY_SUSPENDED = TRUE
  COMMENT = 'Day 68 mini project: X-Small, 60s auto-suspend';
USE WAREHOUSE CLINICAL_AGENT_WH;
```

## 2. Simulated tables (Days 37-40 recap)

```sql
CREATE OR REPLACE TABLE SIM_DISCHARGE_NOTES (
  patient_id STRING, department STRING, diagnosis STRING, medications STRING,
  readmission_risk FLOAT, readmitted_30d NUMBER, note_text STRING
);
-- Load exercise/simulated_discharge_notes.csv with a stage + COPY INTO, or Snowsight upload.

-- Readmission outcomes by department (simulated).
SELECT department, COUNT(*) AS discharges, AVG(readmitted_30d) AS readmission_rate,
       AVG(readmission_risk) AS mean_risk
FROM SIM_DISCHARGE_NOTES
GROUP BY department
ORDER BY readmission_rate DESC;
```

## 3. RAG with Cortex Search (Days 41-55)

```sql
CREATE OR REPLACE CORTEX SEARCH SERVICE SIM_DISCHARGE_SEARCH
  ON note_text
  ATTRIBUTES department, patient_id
  WAREHOUSE = CLINICAL_AGENT_WH
  TARGET_LAG = '1 day'
  AS SELECT patient_id, department, note_text FROM SIM_DISCHARGE_NOTES;
```

```python
# Python client (run locally with your own connection; not run on the lesson box)
from snowflake.core import Root
svc = Root(session).databases["CLINICAL_AI"].schemas["RAG"].cortex_search_services["SIM_DISCHARGE_SEARCH"]
hits = svc.search(query="discharge medications for SIM-PAT-012",
                  columns=["patient_id", "note_text"],
                  filter={"@eq": {"department": "Cardiology"}},   # department scope (ABAC)
                  limit=3)
```

## 4. Grounded answers with AI_COMPLETE and a routed model (Days 52, 66)

```sql
-- Small tier for simple lookups; swap to a larger model for multi-fact summaries (model routing).
SELECT SNOWFLAKE.CORTEX.COMPLETE(
  'llama3.1-8b',
  'Answer only from the discharge note. Cite the note id. If the note lacks the answer, say so.'
  || ' Question: ' || :question || ' Note: ' || :note_text
) AS answer;
```

## 5. Guarded tools with Cortex Agents (Days 58-61)

Cortex Agents can call Cortex Search services and Cortex Analyst / custom tools. Keep tools read-only,
grant each tool to the least-privilege role, and enforce department scope with row access policies.

```sql
-- Row access policy: clinicians see only their own department (ABAC from Day 65).
CREATE OR REPLACE ROW ACCESS POLICY DEPT_SCOPE AS (dept STRING) RETURNS BOOLEAN ->
  CURRENT_ROLE() IN ('CLINICAL_ADMIN')
  OR dept = (SELECT department FROM USER_DEPARTMENT_MAP WHERE user_name = CURRENT_USER());
ALTER TABLE SIM_DISCHARGE_NOTES ADD ROW ACCESS POLICY DEPT_SCOPE ON (department);

-- Mask simulated names and phone numbers for roles without full PHI access.
CREATE OR REPLACE MASKING POLICY PHI_MASK AS (v STRING) RETURNS STRING ->
  CASE WHEN CURRENT_ROLE() IN ('CLINICIAN_ROLE') THEN v
       ELSE REGEXP_REPLACE(v, '555-[0-9]{3}-[0-9]{4}', '[PHONE]') END;
```

## 6. Tracing, audit, and monitoring (Days 57, 65, 67)

```sql
CREATE EVENT TABLE IF NOT EXISTS CLINICAL_AI.MONITORING.AGENT_EVENTS;
ALTER ACCOUNT SET EVENT_TABLE = CLINICAL_AI.MONITORING.AGENT_EVENTS;

-- Daily monitoring metrics from the de-identified production log (exercise/production_log.csv).
SELECT day,
       COUNT(*) AS requests,
       APPROX_PERCENTILE(latency_ms, 0.95) AS latency_p95_ms,
       SUM(IFF(tool_error, 1, 0)) / NULLIF(SUM(IFF(tool_called, 1, 0)), 0) AS tool_error_rate,
       AVG(groundedness) AS mean_groundedness,
       AVG(retrieval_support) AS mean_retrieval_support,
       AVG(IFF(cache_hit, 1, 0)) AS cache_hit_rate,
       SUM(cost_usd) AS cost_usd
FROM SIM_AGENT_PRODUCTION_LOG
GROUP BY day
ORDER BY day;

-- Access history for audit review.
SELECT query_start_time, user_name, role_name, direct_objects_accessed
FROM SNOWFLAKE.ACCOUNT_USAGE.ACCESS_HISTORY
WHERE query_start_time >= DATEADD('day', -7, CURRENT_TIMESTAMP())
ORDER BY query_start_time DESC;
```

## Mapping to the Day 68 mini project

| Mini project piece | Snowflake analogue |
| --- | --- |
| BM25 retrieval over notes and guidelines | Cortex Search service with attribute filters |
| Mock LLM answer with citations | SNOWFLAKE.CORTEX.COMPLETE / AI_COMPLETE |
| Guarded read-only tools | Cortex Agents tools with role grants |
| RBAC and department scope | Roles, grants, row access policies |
| PHI redaction | Masking policies |
| Model routing, cache, budgets | Model choice per query, result reuse, resource monitors |
| Trace spans | Event tables / Snowflake AI Observability (TruLens) |
| Audit hash chain | ACCESS_HISTORY and audit tables |
| Daily monitoring and drift alerts | SQL aggregation + Snowflake ALERT |
| Cost control | X-Small warehouse, AUTO_SUSPEND = 60, credit awareness |
