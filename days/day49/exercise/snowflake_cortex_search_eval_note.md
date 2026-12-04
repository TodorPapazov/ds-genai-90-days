# The Day 49 eval harness on Snowflake Cortex Search (reference SQL and Python, run it yourself in Snowsight)

Not run on the lesson box: there is no Snowflake connection there (no ~/.snowflake config, no SNOWFLAKE_* variables).
Simulated data only. Never paste a password, token or key into this file, a notebook, or git.

Cortex Search already bundles several Day 49 components: keyword + vector retrieval, fusion and a semantic reranker
(Day 47), plus filters on ATTRIBUTES columns (Day 45 and today's dx filter). What it does NOT give you is the eval
harness: you still need labeled queries, recall@k, MRR, nDCG, latency, ablations and a regression floor. That is the
part you built today, and the Python below points the same harness at the service.
Syntax follows "Query a Cortex Search Service" and "Understanding cost for Cortex Search Services" (checked for Day 47,
Dec 2, 2026). Check the current docs and the Service Consumption Table before you run anything.

Cost (check the Service Consumption Table before running):
- Warehouse: builds and refreshes the index. Use X-Small DS90_XS with AUTO_SUSPEND = 60 (about 1 credit per hour while
  running, billed per second with a 60 second minimum each time it resumes).
- Embedding: per token, once per inserted or changed row (snowflake-arctic-embed-m-v1.5: 0.03 AI credits per 1M tokens).
  All 80 notes make about 1,100 section chunks and about 89,000 tokens: about 0.003 AI credits.
- Serving: 6.3 AI credits per GB-month of indexed data, charged while the service is RESUMED, even with zero queries.
  About 4 MB here, so about 0.02 credits per month. Suspend serving, then drop the service when you are done.
- Optional LLM steps for the shipped config (dx filter + router, with COMPLETE 'llama3.1-8b', 0.132 AI credits per 1M
  tokens): about 31,000 tokens for 126 queries, about 0.004 AI credits.

Load first (same as Days 46-48): `discharge_notes.csv` as DISCHARGE_NOTES (NOTE_ID, DX, TEXT; "Field optionally enclosed
by" = double quote) and `day49_queries.csv` as DAY49_QUERIES (QID, FACT_ID, QTYPE, NOTE_ID, SECTION, KEY, QUERY).

```sql
-- Day 49: Cortex Search with DX and SECTION attributes, ready for the eval harness (reference, not run by the lesson bot)
CREATE WAREHOUSE IF NOT EXISTS DS90_XS
  WAREHOUSE_SIZE = 'XSMALL' AUTO_SUSPEND = 60 AUTO_RESUME = TRUE INITIALLY_SUSPENDED = TRUE;
USE WAREHOUSE DS90_XS;
CREATE SCHEMA IF NOT EXISTS DS90.DAY49;
USE SCHEMA DS90.DAY49;

-- 1. Section-aware chunks for all 80 notes, with the note's diagnosis as metadata (the Day 49 dx filter)
CREATE OR REPLACE TABLE NOTE_CHUNKS AS
WITH sec AS (
  SELECT n.NOTE_ID, n.DX, s.INDEX AS SEC_NO,
         TRIM(SPLIT_PART(s.VALUE::VARCHAR, ':', 1)) AS SECTION_HEADER,
         s.VALUE::VARCHAR AS SECTION_TEXT
  FROM DISCHARGE_NOTES n,
       LATERAL FLATTEN(input => SPLIT(REGEXP_REPLACE(n.TEXT, '\n\n([A-Z][A-Z0-9 /()-]+:\n)', '\n\n§\\1'), '§')) s
)
SELECT sec.NOTE_ID, sec.DX, sec.SEC_NO, c.INDEX AS PART_NO, sec.SECTION_HEADER AS SECTION,
       '[' || sec.SECTION_HEADER || '] ' || c.VALUE::VARCHAR AS CHUNK_TEXT
FROM sec, LATERAL FLATTEN(input => SNOWFLAKE.CORTEX.SPLIT_TEXT_RECURSIVE_CHARACTER(sec.SECTION_TEXT, 'none', 800, 0)) c;

-- 2. The service: hybrid index on CHUNK_TEXT; DX, SECTION and NOTE_ID can be filtered
CREATE OR REPLACE CORTEX SEARCH SERVICE NOTE_SEARCH_49
  ON CHUNK_TEXT
  ATTRIBUTES DX, SECTION, NOTE_ID
  WAREHOUSE = DS90_XS
  TARGET_LAG = '1 day'
  EMBEDDING_MODEL = 'snowflake-arctic-embed-m-v1.5'
AS SELECT CHUNK_TEXT, DX, SECTION, NOTE_ID, SEC_NO, PART_NO FROM NOTE_CHUNKS;

-- 3. One query with the dx filter the LLM would extract ({"dx": "stroke"})
SELECT r.INDEX + 1 AS RANK, r.VALUE:NOTE_ID::INT AS NOTE_ID, r.VALUE:SECTION::VARCHAR AS SECTION,
       LEFT(r.VALUE:CHUNK_TEXT::VARCHAR, 90) AS PREVIEW
FROM TABLE(FLATTEN(PARSE_JSON(SNOWFLAKE.CORTEX.SEARCH_PREVIEW('DS90.DAY49.NOTE_SEARCH_49',
  '{"query": "stroke patient who had trouble getting words out",
    "columns": ["CHUNK_TEXT", "SECTION", "NOTE_ID"], "filter": {"@eq": {"DX": "stroke"}}, "limit": 5}'))['results'])) r;

-- 4. Clean up when your numbers are written down: suspend serving first, then drop
ALTER CORTEX SEARCH SERVICE NOTE_SEARCH_49 SUSPEND SERVING;
DROP CORTEX SEARCH SERVICE IF EXISTS NOTE_SEARCH_49;
ALTER WAREHOUSE DS90_XS SUSPEND;
```

Python (snowflake.core): the same harness (recall@5, MRR@10, nDCG@10, p50/p95 latency) over three service configs,
with a regression floor at the end. The connection comes from your own local config, never from this file.

```python
# Day 49: ablations and a regression floor on Cortex Search (reference, not run by the lesson bot).
# pip install snowflake snowflake-snowpark-python ; the dx filter here uses the TRUE dx (an upper bound for the LLM filter)
import time
import numpy as np
import pandas as pd
from snowflake.core import Root
from snowflake.snowpark import Session

session = Session.builder.config("connection_name", "ds90").create()  # reads ~/.snowflake/connections.toml on YOUR machine
svc = Root(session).databases["DS90"].schemas["DAY49"].cortex_search_services["NOTE_SEARCH_49"]
q = pd.read_csv("day49_queries.csv")
dx = pd.read_csv("discharge_notes.csv").set_index("note_id").dx


def run(row, scoring=None, use_filter=False):
    kw = {"scoring_config": scoring} if scoring else {}
    if use_filter:
        kw["filter"] = {"@eq": {"DX": dx[row.note_id]}}
    t0 = time.perf_counter()
    hits = svc.search(query=row.query, columns=["CHUNK_TEXT", "NOTE_ID"], limit=10, **kw).results
    ms = (time.perf_counter() - t0) * 1000
    rel = [int(h["NOTE_ID"]) == row.note_id and row.key in " ".join(h["CHUNK_TEXT"].split()) for h in hits]
    rank = next((i + 1 for i, r in enumerate(rel) if r), 0)
    dcg = sum(r / np.log2(i + 2) for i, r in enumerate(rel))   # ideal DCG = 1 when one chunk holds the fact
    return rank, dcg, ms


configs = {"default (hybrid + reranker)": {}, "no reranker": {"scoring": {"reranker": "none"}},
           "default + dx filter": {"use_filter": True}}
rows = []
for name, kw in configs.items():
    out = np.array([run(r, **kw) for r in q.itertuples()])
    r = out[:, 0]
    rows.append({"config": name, "R@5": ((r > 0) & (r <= 5)).mean(), "MRR": np.where(r > 0, 1 / np.maximum(r, 1), 0).mean(),
                 "nDCG@10": out[:, 1].mean(), "p50_ms": np.percentile(out[:, 2], 50), "p95_ms": np.percentile(out[:, 2], 95)})
res = pd.DataFrame(rows)
print(res.round(3).to_string(index=False))
assert res.loc[0, "R@5"] >= 0.70, "regression: Cortex Search recall@5 fell below the floor you froze"   # set from YOUR first run
session.close()
```
