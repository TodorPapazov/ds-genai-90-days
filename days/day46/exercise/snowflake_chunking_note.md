# Chunking and embedding in Snowflake Cortex (reference SQL, run it yourself in Snowsight)

Not run on the lesson box: there is no Snowflake connection there (no ~/.snowflake config, no SNOWFLAKE_* variables).
Running it from the box would need a connection set up first (for example a key pair user stored outside git).
Simulated data only. Never paste a password or key into this file, a notebook, or git.

What each piece does:
- `SNOWFLAKE.CORTEX.SPLIT_TEXT_RECURSIVE_CHARACTER(text, 'none' | 'markdown', chunk_size, overlap)` returns an ARRAY of
  chunks. chunk_size and overlap are in CHARACTERS. It splits on "\n\n", then "\n", then " ", then between characters,
  like `recursive_spans` in `chunking.py`.
- `SNOWFLAKE.CORTEX.EMBED_TEXT_768('snowflake-arctic-embed-m-v1.5', text)` returns a `VECTOR(FLOAT, 768)`.
  `AI_EMBED('snowflake-arctic-embed-m-v1.5', text)` is the newer name for the same job.
- `VECTOR_COSINE_SIMILARITY(a, b)` with `ORDER BY ... DESC LIMIT k` is an exact top k search (Day 45).
- The model reads at most 512 tokens per input; longer text is cut off. That is why you chunk first.

Cost (check before running): embedding bills input tokens. snowflake-arctic-embed-m-v1.5 is 0.03 AI credits per 1M
tokens (Service Consumption Table, Nov 2026). Notes 1-30 make about 430 section chunks, about 34,000 tokens with the 42
queries, so about 0.001 credits. The X-Small warehouse bills about 1 credit per hour while it runs (per second, 60 second
minimum per resume), so keep AUTO_SUSPEND = 60 and keep the run to a few hundred chunks. SPLIT_TEXT_RECURSIVE_CHARACTER
itself runs on the warehouse.

Load first: Snowsight > Create > Table > From file. `discharge_notes.csv` as DISCHARGE_NOTES (NOTE_ID NUMBER, DX VARCHAR,
TEXT VARCHAR; set "Field optionally enclosed by" to double quote, the notes have line breaks) and `chunk_queries.csv` as
CHUNK_QUERIES (QID NUMBER, NOTE_ID NUMBER, SECTION VARCHAR, KEY VARCHAR, QUERY VARCHAR).

```sql
CREATE WAREHOUSE IF NOT EXISTS DS90_XS
  WAREHOUSE_SIZE = 'XSMALL' AUTO_SUSPEND = 60 AUTO_RESUME = TRUE INITIALLY_SUSPENDED = TRUE;
USE WAREHOUSE DS90_XS;
CREATE SCHEMA IF NOT EXISTS DS90.DAY46;
USE SCHEMA DS90.DAY46;

-- 1. Simple chunking: recursive, 500 characters, 100 overlap (notes 1-30 only, to keep it small)
CREATE OR REPLACE TABLE CHUNKS_RECURSIVE AS
SELECT n.NOTE_ID, c.INDEX AS CHUNK_NO, c.VALUE::VARCHAR AS CHUNK_TEXT
FROM DISCHARGE_NOTES n,
     LATERAL FLATTEN(input => SNOWFLAKE.CORTEX.SPLIT_TEXT_RECURSIVE_CHARACTER(n.TEXT, 'none', 500, 100)) c
WHERE n.NOTE_ID <= 30;

-- 2. Section-aware chunking: cut the note at each header line ("ASSESSMENT:"), then split long sections
CREATE OR REPLACE TABLE NOTE_SECTIONS AS
SELECT n.NOTE_ID, s.INDEX AS SECTION_NO,
       COALESCE(REGEXP_SUBSTR(s.VALUE, '^([A-Z][A-Z0-9 /()-]+):', 1, 1, 'e', 1), 'HEADER') AS SECTION,
       TRIM(s.VALUE) AS SECTION_TEXT
FROM DISCHARGE_NOTES n,
     LATERAL SPLIT_TO_TABLE(REGEXP_REPLACE(n.TEXT, '\n\n([A-Z][A-Z0-9 /()-]+:\n)', CHAR(30) || '\\1'), CHAR(30)) s
WHERE n.NOTE_ID <= 30;

CREATE OR REPLACE TABLE NOTE_CHUNKS AS
SELECT s.NOTE_ID, s.SECTION, s.SECTION_NO, c.INDEX AS PART_NO,          -- metadata per chunk
       c.VALUE::VARCHAR AS CHUNK_TEXT,
       SNOWFLAKE.CORTEX.EMBED_TEXT_768('snowflake-arctic-embed-m-v1.5',
                                       '[' || s.SECTION || '] ' || c.VALUE::VARCHAR) AS EMB
FROM NOTE_SECTIONS s,
     LATERAL FLATTEN(input => SNOWFLAKE.CORTEX.SPLIT_TEXT_RECURSIVE_CHARACTER(s.SECTION_TEXT, 'none', 800, 0)) c;

SELECT SECTION, COUNT(*) AS CHUNKS, ROUND(AVG(LENGTH(CHUNK_TEXT))) AS AVG_CHARS
FROM NOTE_CHUNKS GROUP BY SECTION ORDER BY CHUNKS DESC;

-- 3. Embed the 42 labeled queries once
CREATE OR REPLACE TABLE Q_EMB AS
SELECT QID, NOTE_ID, SECTION, KEY, QUERY,
       SNOWFLAKE.CORTEX.EMBED_TEXT_768('snowflake-arctic-embed-m-v1.5', QUERY) AS QV
FROM CHUNK_QUERIES;

-- 4. recall@k and MRR@10 in SQL (relevant = right note AND the whole key phrase is in the chunk)
WITH ranked AS (
  SELECT q.QID,
         (c.NOTE_ID = q.NOTE_ID AND CONTAINS(c.CHUNK_TEXT, q.KEY)) AS REL,
         ROW_NUMBER() OVER (PARTITION BY q.QID ORDER BY VECTOR_COSINE_SIMILARITY(c.EMB, q.QV) DESC) AS RNK
  FROM Q_EMB q CROSS JOIN NOTE_CHUNKS c
  QUALIFY RNK <= 10
), first_hit AS (
  SELECT QID, MIN(IFF(REL, RNK, NULL)) AS R FROM ranked GROUP BY QID
)
SELECT ROUND(AVG(IFF(R <= 1, 1, 0)), 2) AS RECALL_AT_1,
       ROUND(AVG(IFF(R <= 5, 1, 0)), 2) AS RECALL_AT_5,
       ROUND(AVG(COALESCE(1 / R, 0)), 2) AS MRR_AT_10
FROM first_hit;

-- 5. One question with a metadata pre-filter on section (search medications only)
WITH q AS (SELECT SNOWFLAKE.CORTEX.EMBED_TEXT_768('snowflake-arctic-embed-m-v1.5',
             'long acting insulin dose at night for the patient admitted with ketoacidosis') AS QV)
SELECT c.NOTE_ID, c.SECTION, c.PART_NO, ROUND(VECTOR_COSINE_SIMILARITY(c.EMB, q.QV), 3) AS COS,
       LEFT(c.CHUNK_TEXT, 120) AS PREVIEW
FROM NOTE_CHUNKS c, q
WHERE c.SECTION = 'DISCHARGE MEDICATIONS'
ORDER BY COS DESC
LIMIT 5;

ALTER WAREHOUSE DS90_XS SUSPEND;    -- optional, it auto-suspends after 60 seconds anyway
```

Compare the step 4 numbers with the "local ... on the same 30-note subset" line in section 7 of `run_output.txt`.
Labels in Snowflake are the full header names (for example 'DISCHARGE MEDICATIONS'), not the short labels used in Python.
Check the Snowsight query history for credits used.
