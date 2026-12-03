# Query rewriting before Cortex Search in Snowflake (reference SQL and Python, run it yourself in Snowsight)

Not run on the lesson box: there is no Snowflake connection there (no ~/.snowflake config, no SNOWFLAKE_* variables).
Simulated data only. Never paste a password, token or key into this file, a notebook, or git.

The idea from `day48_query_transform.py`, in Snowflake: let an LLM clean up the query first, then search.
- `SNOWFLAKE.CORTEX.COMPLETE(model, prompt)` rewrites the query (expand CHF, SOB, DM2; brand to generic names).
  The docs call COMPLETE a legacy function that will be deprecated by the end of 2026; `AI_COMPLETE(model, prompt)` is the
  new name with the same idea. Both are shown below.
- `SNOWFLAKE.CORTEX.SEARCH_PREVIEW` only accepts CONSTANT arguments, so you cannot feed it a column of rewritten queries
  in one SELECT. Rewrite in a batch with SQL, then search one query at a time (paste it in) or loop in Python (below).
- Cortex Search already runs keyword + vector + a reranker. Rewriting helps the keyword side most (abbreviations and
  brand names that are not in the notes), multi-query and HyDE help the vector side.
Syntax checked against "COMPLETE (SNOWFLAKE.CORTEX)" and "SEARCH_PREVIEW (SNOWFLAKE.CORTEX)" docs on Dec 3, 2026.

Cost (check the Service Consumption Table before running):
- COMPLETE / AI_COMPLETE bills AI credits per token, input and output. llama3.1-8b: 0.132 AI credits per 1M tokens
  (table effective Nov 20, 2026). One rewrite is about 100 tokens, so all 126 lesson queries are about 13,000 tokens,
  about 0.002 AI credits. Larger models cost 3 to 30 times more per token: a rewrite rarely needs one.
- Warehouse: X-Small DS90_XS with AUTO_SUSPEND = 60 (about 1 credit per hour while running, billed per second with a
  60 second minimum each time it resumes). Suspend it when done.
- Cortex Search serving: the Day 47 service charges per GB-month while RESUMED, even with zero queries. Suspend or drop it.

Load first: `day48_queries.csv` as DAY48_QUERIES (QID, FACT_ID, QTYPE, NOTE_ID, SECTION, KEY, QUERY; "Field optionally
enclosed by" = double quote). The service is the Day 47 one, DS90.DAY47.NOTE_SEARCH (notes 1-30); if you dropped it,
re-create it with the Day 47 SQL first.

```sql
-- Day 48: rewrite queries with Cortex COMPLETE, then search (reference, not run by the lesson bot)
CREATE WAREHOUSE IF NOT EXISTS DS90_XS
  WAREHOUSE_SIZE = 'XSMALL' AUTO_SUSPEND = 60 AUTO_RESUME = TRUE INITIALLY_SUSPENDED = TRUE;
USE WAREHOUSE DS90_XS;
CREATE SCHEMA IF NOT EXISTS DS90.DAY48;
USE SCHEMA DS90.DAY48;

-- 1. Batch rewrite: one COMPLETE call per query (shorthand and plain-language queries for notes 1-30 only)
CREATE OR REPLACE TABLE QUERY_REWRITES AS
SELECT QID, QTYPE, NOTE_ID, KEY, QUERY,
       TRIM(SNOWFLAKE.CORTEX.COMPLETE('llama3.1-8b',
         'You help search SIMULATED hospital discharge summaries. Rewrite the search query as one clear search query. ' ||
         'Expand clinical abbreviations, use generic drug names, keep numbers exactly as written, add no new facts. ' ||
         'Return only the query.\n<query>' || QUERY || '</query>')) AS REWRITE
FROM DAY48_QUERIES
WHERE NOTE_ID <= 30 AND QTYPE IN ('abbrev', 'semantic');
-- same with the newer function name:  AI_COMPLETE('llama3.1-8b', <same prompt>)

SELECT QTYPE, QUERY, REWRITE FROM QUERY_REWRITES ORDER BY QID LIMIT 20;   -- read them: did OP become osteoporosis?

-- 2. Multi-query: three phrasings as JSON in one call (parse with TRY_PARSE_JSON; models sometimes add extra text)
SELECT QID, QUERY,
       TRY_PARSE_JSON(SNOWFLAKE.CORTEX.COMPLETE('llama3.1-8b',
         'Write 3 different search queries for the same need: (1) abbreviations expanded, (2) clinical terms a discharge ' ||
         'summary would use, (3) a short keyword version. Return only JSON {"queries": [q1, q2, q3]}.\n<query>' ||
         QUERY || '</query>')):queries AS VARIANTS
FROM DAY48_QUERIES WHERE QID = 85;

-- 3. Search: raw vs rewritten (SEARCH_PREVIEW takes constants, so paste the REWRITE text from step 1)
SELECT r.INDEX + 1 AS RANK, r.VALUE:NOTE_ID::INT AS NOTE_ID, LEFT(r.VALUE:CHUNK_TEXT::VARCHAR, 90) AS PREVIEW
FROM TABLE(FLATTEN(PARSE_JSON(SNOWFLAKE.CORTEX.SEARCH_PREVIEW('DS90.DAY47.NOTE_SEARCH',
  '{"query": "CHF pt w/ SOB, lasix incr to 40 BID", "columns": ["CHUNK_TEXT", "NOTE_ID"], "limit": 5}'))['results'])) r;

SELECT r.INDEX + 1 AS RANK, r.VALUE:NOTE_ID::INT AS NOTE_ID, LEFT(r.VALUE:CHUNK_TEXT::VARCHAR, 90) AS PREVIEW
FROM TABLE(FLATTEN(PARSE_JSON(SNOWFLAKE.CORTEX.SEARCH_PREVIEW('DS90.DAY47.NOTE_SEARCH',
  '{"query": "congestive heart failure patient with shortness of breath, furosemide increased to 40 twice daily",
    "columns": ["CHUNK_TEXT", "NOTE_ID"], "limit": 5}'))['results'])) r;

-- 4. Clean up: suspend serving, then the warehouse
ALTER CORTEX SEARCH SERVICE DS90.DAY47.NOTE_SEARCH SUSPEND SERVING;
ALTER WAREHOUSE DS90_XS SUSPEND;
```

Python (Snowpark + snowflake.core), to score raw vs rewrite vs multi-query with recall@k and MRR, the same way as the
local run. The connection comes from your own local config, never from this file.

```python
# Day 48: rewrite with Cortex COMPLETE, then Cortex Search, then score (reference, not run by the lesson bot)
# pip install snowflake snowflake-snowpark-python
import json
import pandas as pd
from snowflake.core import Root
from snowflake.snowpark import Session

session = Session.builder.config("connection_name", "ds90").create()  # reads ~/.snowflake/connections.toml on YOUR machine
svc = Root(session).databases["DS90"].schemas["DAY47"].cortex_search_services["NOTE_SEARCH"]
q = pd.read_csv("day48_queries.csv").query("note_id <= 30")
MODEL, cache = "llama3.1-8b", {}


def complete(prompt):
    if prompt not in cache:  # never pay twice for the same prompt
        cache[prompt] = session.sql("SELECT SNOWFLAKE.CORTEX.COMPLETE(?, ?)", params=[MODEL, prompt]).collect()[0][0].strip()
    return cache[prompt]


def rewrite(text):
    return complete("Rewrite the search query as one clear search query. Expand clinical abbreviations, use generic drug "
                    f"names, keep numbers exactly as written, add no new facts. Return only the query.\n<query>{text}</query>")


def variants(text):
    out = complete("Write 3 different search queries for the same need. Return only JSON {\"queries\": [q1, q2, q3]}."
                   f"\n<query>{text}</query>")
    try:
        return json.loads(out[out.find("{"): out.rfind("}") + 1])["queries"][:3]
    except ValueError:
        return []


def hits(text):
    return svc.search(query=text, columns=["CHUNK_TEXT", "NOTE_ID"], limit=10).results


def first_rank(results, row):
    for i, h in enumerate(results, 1):
        if int(h["NOTE_ID"]) == row.note_id and row.key in " ".join(h["CHUNK_TEXT"].split()):
            return i
    return 0


def rrf(lists, k=60):
    score, keep = {}, {}
    for res in lists:
        for rank, h in enumerate(res, 1):
            key = (int(h["NOTE_ID"]), h["CHUNK_TEXT"])
            score[key] = score.get(key, 0) + 1 / (k + rank)
            keep[key] = h
    return [keep[x] for x in sorted(score, key=score.get, reverse=True)][:10]


rows = []
for row in q.itertuples():
    rows.append({"qtype": row.qtype,
                 "raw": first_rank(hits(row.query), row),
                 "rewrite": first_rank(hits(rewrite(row.query)), row),
                 "multi": first_rank(rrf([hits(v) for v in [row.query] + variants(row.query)]), row)})
df = pd.DataFrame(rows)
for col in ["raw", "rewrite", "multi"]:
    r = df[col]
    print(f"{col:8s} R@5 {((r > 0) & (r <= 5)).mean():.2f}  MRR {(1 / r.where(r > 0)).fillna(0).mean():.2f}")
print(df.groupby("qtype")[["raw", "rewrite", "multi"]].agg(lambda r: ((r > 0) & (r <= 5)).mean()).round(2))
session.close()
```
