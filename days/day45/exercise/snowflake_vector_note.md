# The same vector table in Snowflake (reference SQL, run it yourself in Snowsight)

Not run on the lesson box (no Snowflake connection there). Simulated data only.

Snowflake stores embeddings in a `VECTOR(FLOAT, 768)` column. `AI_EMBED` (older name: `SNOWFLAKE.CORTEX.EMBED_TEXT_768`)
fills it, and `VECTOR_COSINE_SIMILARITY` with `ORDER BY ... DESC LIMIT k` searches it. That query scores every row the
WHERE clause lets through: an exact, brute-force search, like `VectorStore.search(mode="pre")` in `vector_store.py`.
For a managed index over text (hybrid keyword + vector search), Snowflake has Cortex Search (Day 38).
Notes: you cannot load a VECTOR column directly from a file or bind a vector as a parameter; load an ARRAY and cast it
(`[...]::VECTOR(FLOAT, 768)`), or compute it with AI_EMBED in the INSERT.

Cost: AI_EMBED bills input tokens. snowflake-arctic-embed-m-v1.5 is 0.03 AI Credits per 1M tokens (consumption table,
Nov 2026). 40,000 notes x about 30 tokens = 1.2M tokens, about 0.036 credits, embedded once. The X-Small warehouse bills
about 1 credit per hour while running, per second with a 60 second minimum each time it resumes. Keep AUTO_SUSPEND = 60.
Check model names and rates on the AI_EMBED docs page and the Service Consumption Table before you run it.

```sql
CREATE WAREHOUSE IF NOT EXISTS DS90_XS
  WAREHOUSE_SIZE = 'XSMALL' AUTO_SUSPEND = 60 AUTO_RESUME = TRUE INITIALLY_SUSPENDED = TRUE;
USE WAREHOUSE DS90_XS;
CREATE SCHEMA IF NOT EXISTS DS90.DAY45;
USE SCHEMA DS90.DAY45;
-- Load clinical_snippets.csv (Day 44) with Snowsight > Create > Table > From file, as CLINICAL_SNIPPETS
-- (NOTE_ID NUMBER, PATIENT_ID VARCHAR, TOPIC VARCHAR, NOTE_TEXT VARCHAR).

-- 1. The vector table: metadata columns + one VECTOR column
CREATE OR REPLACE TABLE NOTE_VECS (
  NOTE_ID   NUMBER,
  TOPIC     VARCHAR,
  NOTE_DATE DATE,
  UNIT      VARCHAR,
  NOTE_TEXT VARCHAR,
  EMB       VECTOR(FLOAT, 768)
);

INSERT INTO NOTE_VECS
SELECT NOTE_ID, TOPIC,
       DATEADD(day, UNIFORM(0, 698, RANDOM()), '2025-01-01'::DATE),           -- simulated date
       CASE WHEN TOPIC IN ('heart_failure', 'afib') THEN 'Cardiology 4W'
            WHEN TOPIC IN ('copd', 'pneumonia') THEN 'Pulmonary 5E'
            WHEN TOPIC = 'sepsis_uti' THEN 'ICU' ELSE 'Medicine 6N' END,      -- simulated unit
       NOTE_TEXT,
       AI_EMBED('snowflake-arctic-embed-m-v1.5', NOTE_TEXT)                  -- VECTOR(FLOAT, 768)
FROM CLINICAL_SNIPPETS;

-- 2. Exact top 5 for a question (same as VectorStore.search)
WITH q AS (
  SELECT AI_EMBED('snowflake-arctic-embed-m-v1.5',
                  'patient going home on diuretics after fluid buildup from a weak heart') AS QV)
SELECT n.NOTE_ID, n.TOPIC, n.UNIT, ROUND(VECTOR_COSINE_SIMILARITY(n.EMB, q.QV), 3) AS COS
FROM NOTE_VECS n, q
ORDER BY COS DESC
LIMIT 5;

-- 3. Pre-filter: the WHERE clause runs before the ranking, so you always get up to 5 matching rows
WITH q AS (
  SELECT AI_EMBED('snowflake-arctic-embed-m-v1.5', 'weak heart, fluid buildup, water pills') AS QV)
SELECT n.NOTE_ID, n.TOPIC, n.UNIT, n.NOTE_DATE, ROUND(VECTOR_COSINE_SIMILARITY(n.EMB, q.QV), 3) AS COS
FROM NOTE_VECS n, q
WHERE n.UNIT = 'Cardiology 4W' AND n.NOTE_DATE >= '2026-01-01'
ORDER BY COS DESC
LIMIT 5;

-- 4. Incremental add: embed only the notes that are not in the table yet (pay for new tokens only)
INSERT INTO NOTE_VECS
SELECT c.NOTE_ID, c.TOPIC, CURRENT_DATE(), 'Medicine 6N', c.NOTE_TEXT,
       AI_EMBED('snowflake-arctic-embed-m-v1.5', c.NOTE_TEXT)
FROM CLINICAL_SNIPPETS c
WHERE NOT EXISTS (SELECT 1 FROM NOTE_VECS v WHERE v.NOTE_ID = c.NOTE_ID);

SELECT COUNT(*) AS ROWS_IN_TABLE FROM NOTE_VECS;
ALTER WAREHOUSE DS90_XS SUSPEND;    -- optional, it auto-suspends after 60 seconds anyway
```
