# Snowflake Reference for Day 73 (Reference Only)

> **Not run.** No Snowflake connection was found on the lesson box (no ~/.snowflake/connections.toml
> and no SNOWFLAKE_* environment variables). Use only simulated data.
> Do not put credentials in code, notebooks, or the repository.

Use the CAPSTONE_DB.DISCHARGE.SIM_DISCHARGES table from Day 69.
An optional Snowflake version of today's analysis follows.
The local exercise calculates the department summary with SQLite, which did run.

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

## Test calibration by department

Suppose you load the test rows of outputs/day73_predictions.csv into a Snowflake table named
DAY73_TEST_PREDICTIONS in CAPSTONE_DB.DISCHARGE. The selected method in the saved run is sigmoid.

```sql
SELECT department,
       COUNT(*) AS discharges,
       SUM(readmitted_30d) AS readmitted,
       AVG(p_uncalibrated) AS mean_uncalibrated,
       AVG(p_selected) AS mean_selected,
       AVG(1.0 * readmitted_30d) AS observed_rate,
       AVG((p_selected - readmitted_30d) * (p_selected - readmitted_30d)) AS brier_selected
FROM CAPSTONE_DB.DISCHARGE.DAY73_TEST_PREDICTIONS
GROUP BY department
ORDER BY department;
```

After loading all rows of day73_predictions.csv into DAY73_PREDICTIONS, this query compares
average predicted risk and observed rate for each period:

```sql
SELECT period,
       COUNT(*) AS discharges,
       SUM(readmitted_30d) AS readmitted,
       AVG(1.0 * readmitted_30d) AS observed_rate,
       AVG(p_uncalibrated) AS mean_uncalibrated,
       AVG(p_sigmoid) AS mean_sigmoid,
       AVG(p_isotonic) AS mean_isotonic
FROM CAPSTONE_DB.DISCHARGE.DAY73_PREDICTIONS
GROUP BY period
ORDER BY period;
```

Suspend the warehouse after use if you do not want to wait for auto-suspend:
`ALTER WAREHOUSE CAPSTONE_WH SUSPEND;`
