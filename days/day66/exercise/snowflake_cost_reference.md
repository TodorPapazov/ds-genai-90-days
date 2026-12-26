# Snowflake Cortex Cost Governance and Credit Monitoring (Reference Only)

> **Reference only.** The SQL and Python below were **not run against a live Snowflake account**.
> They show how the Day 66 ideas (usage tracking, budgets, model selection, small warehouses)
> map to Snowflake features. View names, columns, and credit rates can change; check the current
> Snowflake documentation before using them. All examples assume simulated data only.

## 1. Cortex function usage history

```sql
-- Credits consumed by Cortex AI functions per day, function, and model (account level, up to 365 days).
SELECT DATE_TRUNC('day', start_time) AS usage_day,
       function_name,
       model_name,
       SUM(token_credits) AS credits,
       SUM(tokens)        AS tokens
FROM SNOWFLAKE.ACCOUNT_USAGE.CORTEX_FUNCTIONS_USAGE_HISTORY
WHERE start_time >= DATEADD('day', -30, CURRENT_TIMESTAMP())
GROUP BY 1, 2, 3
ORDER BY usage_day DESC, credits DESC;
```

```sql
-- Near real-time view (lower latency, shorter retention) for hourly monitoring.
SELECT start_time, function_name, model_name, tokens, token_credits, warehouse_id
FROM SNOWFLAKE.ACCOUNT_USAGE.CORTEX_FUNCTIONS_QUERY_USAGE_HISTORY
WHERE start_time >= DATEADD('hour', -24, CURRENT_TIMESTAMP())
ORDER BY token_credits DESC;
```

## 2. Warehouse credits and a small warehouse with auto-suspend

```sql
-- X-Small warehouse, auto-suspend after 60 seconds, auto-resume on demand.
CREATE WAREHOUSE IF NOT EXISTS CLINICAL_AGENT_WH
  WAREHOUSE_SIZE = 'XSMALL'
  AUTO_SUSPEND = 60
  AUTO_RESUME = TRUE
  INITIALLY_SUSPENDED = TRUE
  COMMENT = 'Clinical discharge assistant: small warehouse, 60s auto-suspend';

SELECT DATE_TRUNC('day', start_time) AS usage_day,
       warehouse_name,
       SUM(credits_used) AS credits_used
FROM SNOWFLAKE.ACCOUNT_USAGE.WAREHOUSE_METERING_HISTORY
WHERE warehouse_name = 'CLINICAL_AGENT_WH'
  AND start_time >= DATEADD('day', -30, CURRENT_TIMESTAMP())
GROUP BY 1, 2
ORDER BY 1 DESC;
```

## 3. Resource monitor (credit quota with alerts and suspend)

```sql
CREATE RESOURCE MONITOR IF NOT EXISTS CLINICAL_AGENT_RM
  WITH CREDIT_QUOTA = 50            -- monthly credits
       FREQUENCY = MONTHLY
       START_TIMESTAMP = IMMEDIATELY
  TRIGGERS
    ON 80 PERCENT DO NOTIFY         -- soft alert
    ON 100 PERCENT DO SUSPEND       -- hard cap: suspend after running queries finish
    ON 110 PERCENT DO SUSPEND_IMMEDIATE;

ALTER WAREHOUSE CLINICAL_AGENT_WH SET RESOURCE_MONITOR = CLINICAL_AGENT_RM;

SHOW RESOURCE MONITORS;
```

## 4. Model selection: small vs larger Cortex models

```sql
-- Small / fast model for simple FAQ and templated discharge instructions.
SELECT SNOWFLAKE.CORTEX.COMPLETE('llama3.1-8b',
       'Answer briefly from the discharge FAQ: ' || question) AS answer
FROM SIM_DISCHARGE_FAQ
WHERE complexity_tier = 'simple';

-- Larger models for complex reasoning; reserve them for high-risk or low-confidence queries.
SELECT SNOWFLAKE.CORTEX.COMPLETE('llama3.1-70b',
       'Review drug interactions and red flags: ' || question) AS answer
FROM SIM_DISCHARGE_FAQ
WHERE complexity_tier = 'complex' OR red_flag = TRUE;

-- claude-3-5-sonnet is another larger option where it is available in your region.
-- Compare credit consumption per model with CORTEX_FUNCTIONS_USAGE_HISTORY (section 1).
```

## 5. Python reference: pull Cortex usage into a chargeback table

```python
# Reference only: requires a configured Snowflake connection (snowflake-connector-python).
import snowflake.connector  # not installed or used on the lesson box

SQL = '''
SELECT DATE_TRUNC('day', start_time) AS usage_day, model_name,
       SUM(tokens) AS tokens, SUM(token_credits) AS credits
FROM SNOWFLAKE.ACCOUNT_USAGE.CORTEX_FUNCTIONS_USAGE_HISTORY
WHERE start_time >= DATEADD('day', -7, CURRENT_TIMESTAMP())
GROUP BY 1, 2
ORDER BY 1, 2
'''

def fetch_cortex_usage(conn_params: dict):
    with snowflake.connector.connect(**conn_params) as conn:
        cur = conn.cursor()
        cur.execute(SQL)
        return cur.fetchall()
```

## Mapping to the Day 66 simulation

| Day 66 simulation | Snowflake analogue |
| --- | --- |
| Per-department USD and token budgets | Resource monitors, budgets, credit quotas |
| Soft alert at 80% | Resource monitor `ON 80 PERCENT DO NOTIFY` |
| Hard cap at 100% with graceful degradation | `ON 100 PERCENT DO SUSPEND` (plus application-level fallback) |
| Tenant chargeback report | `CORTEX_FUNCTIONS_USAGE_HISTORY` grouped by model, plus query tags per department |
| Small vs medium vs frontier routing | `llama3.1-8b` vs `llama3.1-70b` / `claude-3-5-sonnet` |
| Prompt-cache discount | Provider prompt caching where supported; measure with usage history |
