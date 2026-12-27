# Snowflake Monitoring, Drift, and Online Evaluation Reference (Day 67, Reference Only)

> **Reference only.** The SQL below was **not run against a live Snowflake account**. No Snowflake
> connection was found on the lesson box (no ~/.snowflake/connections.toml and no SNOWFLAKE_* environment
> variables). View names, columns, and features can change; check the current Snowflake documentation
> before using them. All examples assume simulated data only (SIM-PAT-### ids, zero real PHI).

## 1. Small warehouse with auto-suspend (credit control)

Monitoring queries are small aggregations. Use an X-Small warehouse that suspends after 60 seconds so idle
time does not consume credits. Credits are billed per second of warehouse runtime (60 second minimum per
resume), plus any serverless or Cortex costs.

```sql
CREATE WAREHOUSE IF NOT EXISTS CLINICAL_MONITOR_WH
  WAREHOUSE_SIZE = 'XSMALL'
  AUTO_SUSPEND = 60
  AUTO_RESUME = TRUE
  INITIALLY_SUSPENDED = TRUE
  COMMENT = 'Day 67 agent monitoring: X-Small, 60s auto-suspend';
```

## 2. Event tables for agent telemetry

Snowflake event tables store logs, traces, and metrics emitted through the telemetry APIs (used by
Snowflake AI Observability / TruLens tracing, as covered on Day 57). Store only de-identified fields.

```sql
CREATE EVENT TABLE IF NOT EXISTS CLINICAL_AI.MONITORING.AGENT_EVENTS;
ALTER ACCOUNT SET EVENT_TABLE = CLINICAL_AI.MONITORING.AGENT_EVENTS;

-- Daily monitoring metrics from trace spans (latency, errors) recorded as attributes.
SELECT DATE_TRUNC('day', timestamp) AS usage_day,
       COUNT(*) AS spans,
       APPROX_PERCENTILE(TRY_TO_DOUBLE(record_attributes:"latency_ms"::STRING), 0.50) AS latency_p50_ms,
       APPROX_PERCENTILE(TRY_TO_DOUBLE(record_attributes:"latency_ms"::STRING), 0.95) AS latency_p95_ms,
       AVG(IFF(record:severity_text::STRING = 'ERROR', 1, 0)) AS error_share
FROM CLINICAL_AI.MONITORING.AGENT_EVENTS
WHERE timestamp >= DATEADD('day', -14, CURRENT_TIMESTAMP())
GROUP BY 1
ORDER BY 1;
```

## 3. Daily monitoring table for the simulated production log

```sql
-- SIM_AGENT_PRODUCTION_LOG mirrors exercise/production_log.csv (simulated data only).
SELECT day,
       COUNT(*) AS requests,
       APPROX_PERCENTILE(latency_ms, 0.95) AS latency_p95_ms,
       SUM(tool_errors) / NULLIF(SUM(tool_calls), 0) AS tool_error_rate,
       AVG(groundedness) AS mean_groundedness,
       AVG(IFF(refused, 1, 0)) AS refusal_rate,
       AVG(cost_usd) AS cost_per_request_usd,
       AVG(IFF(thumbs = 'down', 1, 0)) / NULLIF(AVG(IFF(thumbs <> 'none', 1, 0)), 0) AS thumbs_down_rate
FROM SIM_AGENT_PRODUCTION_LOG
GROUP BY day
ORDER BY day;
```

## 4. PSI in SQL (intent mix, baseline days 1-7 vs one production day)

```sql
WITH ref AS (
  SELECT intent, COUNT(*) / SUM(COUNT(*)) OVER () AS p
  FROM SIM_AGENT_PRODUCTION_LOG WHERE day BETWEEN 1 AND 7 GROUP BY intent
),
cur AS (
  SELECT intent, COUNT(*) / SUM(COUNT(*)) OVER () AS q
  FROM SIM_AGENT_PRODUCTION_LOG WHERE day = 8 GROUP BY intent
),
cats AS (
  SELECT COALESCE(ref.intent, cur.intent) AS intent,
         COALESCE(ref.p, 0) + 0.0001 AS p,
         COALESCE(cur.q, 0) + 0.0001 AS q
  FROM ref FULL OUTER JOIN cur ON ref.intent = cur.intent
)
SELECT SUM((q / SUM(q) OVER () - p / SUM(p) OVER ()) * LN((q / SUM(q) OVER ()) / (p / SUM(p) OVER ()))) AS psi_intent
FROM cats;
-- PSI < 0.10 stable, 0.10 to 0.25 moderate, >= 0.25 significant drift.
```

## 5. Embedding centroid shift with VECTOR types

```sql
-- query_embedding: VECTOR(FLOAT, 48) computed when the request is logged (de-identified text).
WITH base AS (
  SELECT AVG(query_embedding) AS c FROM SIM_AGENT_PRODUCTION_LOG WHERE day BETWEEN 1 AND 7
),
cur AS (
  SELECT day, AVG(query_embedding) AS c FROM SIM_AGENT_PRODUCTION_LOG WHERE day >= 8 GROUP BY day
)
SELECT cur.day, 1 - VECTOR_COSINE_SIMILARITY(cur.c, base.c) AS centroid_shift
FROM cur, base
ORDER BY cur.day;
```

## 6. Cortex as a sampled judge and drift alerts

```sql
-- Sampled LLM-as-judge: score about 20% of served answers, store the score for trend monitoring.
INSERT INTO SIM_AGENT_JUDGE_SCORES (request_id, day, judge_groundedness)
SELECT request_id, day,
       SNOWFLAKE.CORTEX.COMPLETE('llama3.1-8b',
         'Score groundedness from 0 to 1 using only the discharge note. Return a number. Note: '
         || note_excerpt || ' Answer: ' || answer_text)::FLOAT
FROM SIM_AGENT_PRODUCTION_LOG SAMPLE (20);

-- Scheduled alert: groundedness below the floor on the latest day.
CREATE ALERT IF NOT EXISTS CLINICAL_GROUNDEDNESS_ALERT
  WAREHOUSE = CLINICAL_MONITOR_WH
  SCHEDULE = 'USING CRON 0 6 * * * America/Indiana/Indianapolis'
  IF (EXISTS (SELECT 1 FROM SIM_AGENT_DAILY_METRICS
              WHERE day = (SELECT MAX(day) FROM SIM_AGENT_DAILY_METRICS) AND mean_groundedness < 0.85))
  THEN CALL SYSTEM$SEND_EMAIL('clinical_ai_alerts', 'ops@example.test',
                              'Groundedness below 0.85', 'Review drift report and feedback queue.');
```

Cortex judge calls consume credits per token; sample instead of judging every answer, and run deterministic
checks (PSI, KS, thresholds) first.

## Mapping to the Day 67 simulation

| Day 67 simulation | Snowflake analogue |
| --- | --- |
| production_log.csv (de-identified) | Event table or SIM_AGENT_PRODUCTION_LOG table |
| daily_metrics.csv | SQL aggregation with APPROX_PERCENTILE |
| PSI on intent / department | PSI computed in SQL with FULL OUTER JOIN |
| Embedding centroid shift | VECTOR type + VECTOR_COSINE_SIMILARITY |
| Sampled mock LLM-as-judge | SNOWFLAKE.CORTEX.COMPLETE on SAMPLE (20) |
| Alert thresholds | Snowflake ALERT on a schedule |
| Cost control | X-Small warehouse, AUTO_SUSPEND = 60, credit awareness |
