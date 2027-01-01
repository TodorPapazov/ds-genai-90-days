# Snowflake Reference for the Capstone (Reference Only)

> **Not run.** No Snowflake connection was found on the lesson box (no ~/.snowflake/connections.toml
> and no SNOWFLAKE_* environment variables). Run these steps yourself in Snowsight if you want to try them.
> Check the current Snowflake documentation, because syntax and available models change.
> Use simulated data only. Do not put credentials in code, notebooks, or the repository.

## 1. Warehouse and credit use

Use an **X-Small** warehouse with **AUTO_SUSPEND = 60**, which suspends it after 60 seconds of inactivity.
Warehouse use consumes **Snowflake credits**. Billing is per second, with a 60 second minimum each time
the warehouse starts or resumes. Cortex calls consume additional credits, and Cortex Search services
have ongoing refresh and serving costs. An existing warehouse is not changed by CREATE ... IF NOT EXISTS,
so check its settings with SHOW WAREHOUSES.

```sql
CREATE WAREHOUSE IF NOT EXISTS CAPSTONE_WH
  WAREHOUSE_SIZE = 'XSMALL'
  AUTO_SUSPEND = 60
  AUTO_RESUME = TRUE
  INITIALLY_SUSPENDED = TRUE;

USE WAREHOUSE CAPSTONE_WH;
CREATE DATABASE IF NOT EXISTS CAPSTONE_DB;
CREATE SCHEMA IF NOT EXISTS CAPSTONE_DB.DISCHARGE;
USE SCHEMA CAPSTONE_DB.DISCHARGE;
```

## 2. Load the simulated discharges

Create the table, then upload data/simulated_discharges.csv into it from Snowsight, or use a stage
and COPY INTO. Match column names rather than relying on upload order.

```sql
CREATE OR REPLACE TABLE SIM_DISCHARGES (
  encounter_id STRING,
  patient_id STRING,
  discharge_date DATE,
  department STRING,
  diagnosis STRING,
  age NUMBER,
  length_of_stay NUMBER,
  prior_admissions_12m NUMBER,
  comorbidity_count NUMBER,
  medication_count NUMBER,
  sodium FLOAT,
  lives_alone NUMBER,
  post_discharge_calls_30d NUMBER,
  readmitted_30d NUMBER,
  note_text STRING,
  simulated NUMBER
);

-- Data quality checks to run after loading.
SELECT COUNT(*) AS encounters,
       COUNT(DISTINCT encounter_id) AS unique_encounters,
       COUNT_IF(simulated <> 1 OR simulated IS NULL) AS non_simulated,
       COUNT_IF(sodium IS NULL) AS missing_sodium
FROM SIM_DISCHARGES;

SELECT department, COUNT(*) AS discharges, AVG(readmitted_30d) AS readmission_rate
FROM SIM_DISCHARGES
GROUP BY department
ORDER BY readmission_rate DESC;
```

## 3. Streamlit in Snowflake

In Snowsight, create a Streamlit app and attach CAPSTONE_WH as its query warehouse.
The following is a starting reference. The local app uses several files and its own navigation,
so move the files together and check the supported packages and Streamlit features for your runtime.
Snowflake authenticates viewers, but the app must still map the current user to an authorized role.

```python
import streamlit as st
from snowflake.snowpark.context import get_active_session

session = get_active_session()

@st.cache_data(ttl=600)
def cohort_summary():
    return get_active_session().sql("""
        SELECT department, COUNT(*) AS discharges,
               AVG(readmitted_30d) AS readmission_rate
        FROM CAPSTONE_DB.DISCHARGE.SIM_DISCHARGES
        GROUP BY department
        ORDER BY department
    """).to_pandas()

st.title("Simulated discharge cohort")
st.dataframe(cohort_summary())
```

## 4. Cortex Search and Cortex generation

```sql
CREATE OR REPLACE CORTEX SEARCH SERVICE SIM_CAPSTONE_SEARCH
  ON note_text
  ATTRIBUTES department, encounter_id
  WAREHOUSE = CAPSTONE_WH
  TARGET_LAG = '1 day'
  AS SELECT encounter_id, department, note_text FROM SIM_DISCHARGES;

-- Generate a short draft for one simulated encounter after removing the simulated phone number.
SELECT encounter_id,
       AI_COMPLETE(
         'llama3.1-8b',
         'Summarize only the following simulated discharge note in two sentences. '
         || 'If information is missing, say so. Note: '
         || REGEXP_REPLACE(note_text, '555-[0-9]{3}-[0-9]{4}', '[PHONE]')
       ) AS draft_summary
FROM SIM_DISCHARGES
LIMIT 3;
```

Keep generation to a few rows while testing, because every call consumes credits.

## 5. Mapping and cleanup

| Local capstone | Snowflake counterpart |
| --- | --- |
| CSV and pandas | Snowflake table and Snowpark |
| Data contract | SQL quality checks |
| scikit-learn pipeline | Snowpark ML or a model registered in Snowflake Model Registry |
| BM25 retrieval | Cortex Search |
| Extractive assistant stub | Cortex AI_COMPLETE, with the same access checks before retrieval |
| Local Streamlit app | Streamlit in Snowflake |
| Demo user and department checks | Snowflake roles, row access policies, and masking policies |

```sql
-- Suspend the warehouse when finished. Remove optional Cortex objects if you no longer need them.
ALTER WAREHOUSE CAPSTONE_WH SUSPEND;
-- DROP CORTEX SEARCH SERVICE IF EXISTS SIM_CAPSTONE_SEARCH;
```
