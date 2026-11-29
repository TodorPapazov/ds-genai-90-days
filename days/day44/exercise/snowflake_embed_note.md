# The same idea in Snowflake (reference SQL, run it yourself in Snowsight)

Day 38 used Cortex Search, which embeds and searches for you. Today you see the pieces underneath: AI_EMBED turns text into a
VECTOR column, and VECTOR_COSINE_SIMILARITY scores it. Older name: SNOWFLAKE.CORTEX.EMBED_TEXT_768 (same models, returns VECTOR(FLOAT, 768)).
Cost: AI_EMBED bills input tokens only. snowflake-arctic-embed-m-v1.5 is 0.03 AI Credits per 1M tokens (consumption table, Nov 2026),
so 40 short notes are a tiny fraction of a credit. The X-Small warehouse also bills about 1 credit per hour while running,
per second with a 60 second minimum each time it resumes. Keep AUTO_SUSPEND = 60. Simulated data only.

```sql
USE WAREHOUSE DS90_XS;              -- X-Small, AUTO_SUSPEND = 60 (created on Day 37)
CREATE SCHEMA IF NOT EXISTS DS90.DAY44;
USE SCHEMA DS90.DAY44;
-- Load clinical_snippets.csv with Snowsight > Create > Table > From file, as CLINICAL_SNIPPETS
-- (NOTE_ID NUMBER, PATIENT_ID VARCHAR, TOPIC VARCHAR, NOTE_TEXT VARCHAR).

CREATE OR REPLACE TABLE SNIPPET_VECS AS
SELECT NOTE_ID, TOPIC, NOTE_TEXT,
       AI_EMBED('snowflake-arctic-embed-m-v1.5', NOTE_TEXT) AS EMB     -- VECTOR(FLOAT, 768)
FROM CLINICAL_SNIPPETS;

-- Brute-force nearest neighbors, the same as top_k() in similarity.py
WITH q AS (
  SELECT AI_EMBED('snowflake-arctic-embed-m-v1.5',
                  'patient going home on diuretics after fluid buildup from a weak heart') AS QV)
SELECT s.NOTE_ID, s.TOPIC, ROUND(VECTOR_COSINE_SIMILARITY(s.EMB, q.QV), 3) AS COS
FROM SNIPPET_VECS s, q
ORDER BY COS DESC
LIMIT 5;

-- Note-to-note: the 4 nearest other notes for note 1
SELECT b.NOTE_ID, b.TOPIC, ROUND(VECTOR_COSINE_SIMILARITY(a.EMB, b.EMB), 3) AS COS
FROM SNIPPET_VECS a JOIN SNIPPET_VECS b ON a.NOTE_ID = 1 AND b.NOTE_ID <> 1
ORDER BY COS DESC LIMIT 4;

ALTER WAREHOUSE DS90_XS SUSPEND;    -- optional, it auto-suspends after 60 seconds anyway
```

Not run on the lesson box (no Snowflake connection there). Check model names and credit rates on the AI_EMBED docs page and the
Snowflake Service Consumption Table before you run it.
