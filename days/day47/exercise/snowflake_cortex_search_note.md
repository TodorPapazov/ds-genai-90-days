# Hybrid search in Snowflake: Cortex Search (reference SQL and Python, run it yourself in Snowsight)

Not run on the lesson box: there is no Snowflake connection there (no ~/.snowflake config, no SNOWFLAKE_* variables).
Simulated data only. Never paste a password, token or key into this file, a notebook, or git.

Day 38 built your first Cortex Search service. What is new today: Cortex Search is a HYBRID engine by default.
Each query runs a keyword (lexical) search and a vector search, merges them, and then a semantic reranker reorders the
top results. That is the same pipeline you built by hand in `day47_hybrid.py` (BM25 + MiniLM, fusion, cross-encoder).
- `scoring_config.weights` sets the relative weight of `texts` (keyword), `vectors` and `reranker`
  ({"texts": 3, "vectors": 2, "reranker": 1} is the same as {"texts": 30, "vectors": 20, "reranker": 10}).
- `scoring_config: {"reranker": "none"}` turns the reranker off (faster, sometimes less accurate). Omit it to keep the default.
- Filters on ATTRIBUTES columns (`@eq`, `@contains`, `@and` ...) work like the Day 46 section pre-filter.
Syntax checked against "Query a Cortex Search Service" and "Understanding cost for Cortex Search Services" on Dec 2, 2026.

Cost (check the Service Consumption Table before running):
- Warehouse: builds and refreshes the index. Use X-Small DS90_XS with AUTO_SUSPEND = 60 (about 1 credit per hour while
  running, billed per second with a 60 second minimum each time it resumes).
- Embedding: per token, once per inserted or changed row (snowflake-arctic-embed-m-v1.5: 0.03 AI credits per 1M tokens).
  Notes 1-30 make 427 chunks, about 33,000 tokens, so about 0.001 AI credits.
- Serving: 6.3 AI credits per GB-month of indexed data (text plus 768-dimension vectors), charged while the service is
  RESUMED, even with zero queries. 427 chunks is about 1.5 MB, so about 0.01 credits per month. Suspend, then drop it.

Load first (same as Day 46): `discharge_notes.csv` as DISCHARGE_NOTES (NOTE_ID, DX, TEXT; "Field optionally enclosed by" =
double quote) and `hybrid_queries.csv` as HYBRID_QUERIES (QID, FACT_ID, QTYPE, NOTE_ID, SECTION, KEY, QUERY).

```sql
-- Day 47: hybrid search with Cortex Search on SIMULATED discharge summaries (reference, not run by the lesson bot)
CREATE WAREHOUSE IF NOT EXISTS DS90_XS
  WAREHOUSE_SIZE = 'XSMALL' AUTO_SUSPEND = 60 AUTO_RESUME = TRUE INITIALLY_SUSPENDED = TRUE;
USE WAREHOUSE DS90_XS;
CREATE SCHEMA IF NOT EXISTS DS90.DAY47;
USE SCHEMA DS90.DAY47;

-- 1. Section-aware chunks for notes 1-30 (one row per section; long sections split at 800 characters)
CREATE OR REPLACE TABLE NOTE_CHUNKS AS
WITH sec AS (
  SELECT n.NOTE_ID, s.INDEX AS SEC_NO,
         TRIM(SPLIT_PART(s.VALUE::VARCHAR, ':', 1)) AS SECTION_HEADER,
         s.VALUE::VARCHAR AS SECTION_TEXT
  FROM DISCHARGE_NOTES n,
       LATERAL FLATTEN(input => SPLIT(REGEXP_REPLACE(n.TEXT, '\n\n([A-Z][A-Z0-9 /()-]+:\n)', '\n\n§\\1'), '§')) s
  WHERE n.NOTE_ID <= 30
)
SELECT sec.NOTE_ID, sec.SEC_NO, c.INDEX AS PART_NO, sec.SECTION_HEADER AS SECTION,
       '[' || sec.SECTION_HEADER || '] ' || c.VALUE::VARCHAR AS CHUNK_TEXT
FROM sec, LATERAL FLATTEN(input => SNOWFLAKE.CORTEX.SPLIT_TEXT_RECURSIVE_CHARACTER(sec.SECTION_TEXT, 'none', 800, 0)) c;

-- 2. The search service: keyword + vector index on CHUNK_TEXT, SECTION and NOTE_ID filterable
CREATE OR REPLACE CORTEX SEARCH SERVICE NOTE_SEARCH
  ON CHUNK_TEXT
  ATTRIBUTES SECTION, NOTE_ID
  WAREHOUSE = DS90_XS
  TARGET_LAG = '1 day'
  EMBEDDING_MODEL = 'snowflake-arctic-embed-m-v1.5'
AS SELECT CHUNK_TEXT, SECTION, NOTE_ID, SEC_NO, PART_NO FROM NOTE_CHUNKS;

-- 3a. Default: hybrid keyword + vector, then the semantic reranker
SELECT r.INDEX + 1 AS RANK, r.VALUE:NOTE_ID::INT AS NOTE_ID, r.VALUE:SECTION::VARCHAR AS SECTION,
       LEFT(r.VALUE:CHUNK_TEXT::VARCHAR, 90) AS PREVIEW
FROM TABLE(FLATTEN(PARSE_JSON(SNOWFLAKE.CORTEX.SEARCH_PREVIEW('DS90.DAY47.NOTE_SEARCH',
  '{"query": "highest lactic acid level during the septic shock admission",
    "columns": ["CHUNK_TEXT", "SECTION", "NOTE_ID"], "limit": 5}'))['results'])) r;

-- 3b. Same query, reranker off, keyword weighted 3 to 1 over vectors (compare the order with 3a)
SELECT r.INDEX + 1 AS RANK, r.VALUE:NOTE_ID::INT AS NOTE_ID, r.VALUE:SECTION::VARCHAR AS SECTION
FROM TABLE(FLATTEN(PARSE_JSON(SNOWFLAKE.CORTEX.SEARCH_PREVIEW('DS90.DAY47.NOTE_SEARCH',
  '{"query": "highest lactic acid level during the septic shock admission",
    "columns": ["CHUNK_TEXT", "SECTION", "NOTE_ID"], "limit": 5,
    "scoring_config": {"weights": {"texts": 3, "vectors": 1, "reranker": 0}, "reranker": "none"}}'))['results'])) r;

-- 3c. Keyword-style query with a section filter (the Day 46 pre-filter, done by the service)
SELECT r.INDEX + 1 AS RANK, r.VALUE:NOTE_ID::INT AS NOTE_ID, LEFT(r.VALUE:CHUNK_TEXT::VARCHAR, 90) AS PREVIEW
FROM TABLE(FLATTEN(PARSE_JSON(SNOWFLAKE.CORTEX.SEARCH_PREVIEW('DS90.DAY47.NOTE_SEARCH',
  '{"query": "glargine 22 units", "columns": ["CHUNK_TEXT", "NOTE_ID"],
    "filter": {"@eq": {"SECTION": "DISCHARGE MEDICATIONS"}}, "limit": 5}'))['results'])) r;

-- 4. Clean up when your numbers are written down: suspend serving first, then drop
ALTER CORTEX SEARCH SERVICE NOTE_SEARCH SUSPEND SERVING;
DROP CORTEX SEARCH SERVICE IF EXISTS NOTE_SEARCH;
ALTER WAREHOUSE DS90_XS SUSPEND;
```

Python (snowflake.core), to score recall@k and MRR for every query in `hybrid_queries.csv` with and without the reranker.
The connection comes from your own local config or environment, never from this file.

```python
# Day 47: score Cortex Search like the local run (reference, not run by the lesson bot). pip install snowflake snowflake-snowpark-python
import pandas as pd
from snowflake.core import Root
from snowflake.snowpark import Session

session = Session.builder.config("connection_name", "ds90").create()  # reads ~/.snowflake/connections.toml on YOUR machine
svc = Root(session).databases["DS90"].schemas["DAY47"].cortex_search_services["NOTE_SEARCH"]
q = pd.read_csv("hybrid_queries.csv").query("note_id <= 30")


def first_rank(row, cfg):
    kw = {"scoring_config": cfg} if cfg else {}  # no scoring_config = the default hybrid + reranker
    hits = svc.search(query=row.query, columns=["CHUNK_TEXT", "NOTE_ID"], limit=10, **kw).results
    for i, h in enumerate(hits, 1):
        if int(h["NOTE_ID"]) == row.note_id and row.key in " ".join(h["CHUNK_TEXT"].split()):
            return i
    return 0


for name, cfg in [("hybrid + reranker (default)", None), ("hybrid, no reranker", {"reranker": "none"}),
                  ("keyword heavy", {"weights": {"texts": 3, "vectors": 1, "reranker": 0}, "reranker": "none"})]:
    r = q.apply(lambda row: first_rank(row, cfg), axis=1)
    print(f"{name:28s} R@5 {((r > 0) & (r <= 5)).mean():.2f}  MRR {(1 / r.where(r > 0)).fillna(0).mean():.2f}")
session.close()
```
