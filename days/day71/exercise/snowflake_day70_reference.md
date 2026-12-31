# Snowflake Reference for Day 70 (Reference Only)

> **Not run.** No Snowflake connection was found on the lesson box (no ~/.snowflake/connections.toml
> and no SNOWFLAKE_* environment variables). Use only simulated data.
> Do not put credentials in code, notebooks, or the repository.

Use the CAPSTONE_DB.DISCHARGE.SIM_DISCHARGES table from Day 69.
An optional Snowflake version of today's analysis follows.
The local exercise reproduces the sodium summary with SQLite, which did run.

## Warehouse and credits

Use an **X-Small** warehouse with **AUTO_SUSPEND = 60**.
Warehouses consume Snowflake credits while running. Billing is per second, with a 60 second minimum
each time a warehouse starts. Any Cortex calls would consume additional credits; today's queries
do not call Cortex. ALTER WAREHOUSE changes the settings of this capstone warehouse if your role allows it.

```sql
CREATE WAREHOUSE IF NOT EXISTS CAPSTONE_WH
  WAREHOUSE_SIZE = 'XSMALL'
  AUTO_SUSPEND = 60
  AUTO_RESUME = TRUE
  INITIALLY_SUSPENDED = TRUE;

ALTER WAREHOUSE CAPSTONE_WH SET WAREHOUSE_SIZE = 'XSMALL' AUTO_SUSPEND = 60;
USE WAREHOUSE CAPSTONE_WH;
USE SCHEMA CAPSTONE_DB.DISCHARGE;
```

## Sodium groups in the training period

These date limits reproduce the current Day 69 training split. If the dataset changes, recalculate
the split with the Python pipeline.

```sql
WITH training AS (
  SELECT *
  FROM CAPSTONE_DB.DISCHARGE.SIM_DISCHARGES
  WHERE simulated = 1
    AND discharge_date BETWEEN '2026-01-01' AND '2026-06-16'
)
SELECT
  CASE
    WHEN sodium IS NULL THEN 'Missing'
    WHEN sodium < 135 THEN '<135'
    WHEN sodium < 137 THEN '135-136.9'
    WHEN sodium < 141 THEN '137-140.9'
    WHEN sodium < 143 THEN '141-142.9'
    ELSE '143+'
  END AS sodium_group,
  COUNT(*) AS discharges,
  SUM(readmitted_30d) AS readmitted,
  1.0 * SUM(readmitted_30d) / COUNT(*) AS readmission_rate
FROM training
GROUP BY 1
ORDER BY 1;
```

## Age and living arrangement

```sql
SELECT
  CASE
    WHEN age < 50 THEN '18-49'
    WHEN age < 65 THEN '50-64'
    WHEN age < 80 THEN '65-79'
    ELSE '80+'
  END AS age_group,
  lives_alone,
  COUNT(*) AS discharges,
  SUM(readmitted_30d) AS readmitted,
  1.0 * SUM(readmitted_30d) / COUNT(*) AS readmission_rate,
  COUNT_IF(sodium IS NULL) AS sodium_missing
FROM CAPSTONE_DB.DISCHARGE.SIM_DISCHARGES
WHERE simulated = 1
  AND discharge_date BETWEEN '2026-01-01' AND '2026-06-16'
GROUP BY 1, 2
ORDER BY 1, 2;
```

The Day 69 Snowflake reference also describes Streamlit in Snowflake and Cortex.
