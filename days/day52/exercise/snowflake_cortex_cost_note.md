# Day 52 on Snowflake: a cache table, routing between two AI_COMPLETE models, and token and credit tracking (reference SQL and Python, run it yourself)

NOT RUN on the lesson box: there is no Snowflake connection there (no ~/.snowflake/connections.toml, no SNOWFLAKE_* variables).
Simulated data only. Never paste a password, token or key into this file, a notebook, or git.

Docs checked Dec 7, 2026: "Caching for Cortex AI Functions" (response caching and prompt caching), "Cost considerations for
Cortex AI Functions", "AI_COUNT_TOKENS", and the Snowflake Service Consumption Table (Table 6(a), effective Dec 3, 2026).

What Snowflake already does for you, and what it does not:
- Response caching: inside ONE query, an AI_COMPLETE call whose row matches an earlier call exactly (model, prompt, options)
  can be served from cache and is not billed. Best effort, 24 hour TTL, only with deterministic settings (temperature 0).
  It does not carry over to tomorrow's query, so keep your own cache table (below) for answers you want to reuse.
- Prompt caching: rows that START with the same text (system prompt, rules, examples) can reuse that prefix at the
  model's cached-input rate. Put static content first, variable content last (the Day 52 static-first layout). Best
  effort, short retention (about five minutes), and only for supported models above a minimum prompt length.
- The usual query result cache reuses an identical query over unchanged tables for 24 hours. I did not verify whether a
  query that calls AI_COMPLETE qualifies, so do not count on it: persist answers in LLM_CACHE instead.
- AI_COUNT_TOKENS estimates INPUT tokens before you spend; output tokens are billed too. Billed tokens per query appear
  in SNOWFLAKE.ACCOUNT_USAGE.CORTEX_FUNCTIONS_QUERY_USAGE_HISTORY (account usage views lag, check them the next day).

Cost (check the Service Consumption Table before running):
- Warehouse: X-Small DS90_XS with AUTO_SUSPEND = 60 (about 1 credit per hour while running, billed per second with a
  60 second minimum each time it resumes). Suspend it when you finish.
- AI_COMPLETE: llama3.1-8b (small) 0.132 and llama3.3-70b (big) 0.432 AI credits per 1M tokens, input and output.
  The local token counts priced this way: baseline (big model, every request, top 5 chunks) about 0.459 AI credits
  for the 1000 simulated requests; the shipped habits about 0.045 AI credits. Start with LIMIT 50.

Load first: run `python export_for_snowflake.py` locally (no connection needed). It writes day52_requests.csv
(RID, INTENT, FORM, QUESTION, QUESTION_NORM, GUARD_SIG, ROUTE, PROMPT). Load it into DS90.DAY52.DAY52_REQUESTS with
Snowsight (Load data) or PUT + COPY INTO.

```sql
-- Day 52 reference (NOT run by the lesson bot). Simulated data only.
CREATE WAREHOUSE IF NOT EXISTS DS90_XS WAREHOUSE_SIZE = 'XSMALL' AUTO_SUSPEND = 60 AUTO_RESUME = TRUE INITIALLY_SUSPENDED = TRUE;
USE WAREHOUSE DS90_XS;
CREATE DATABASE IF NOT EXISTS DS90; CREATE SCHEMA IF NOT EXISTS DS90.DAY52; USE SCHEMA DS90.DAY52;

-- 1. Before spending: estimated input tokens per route (output tokens come on top)
SELECT ROUTE, COUNT(*) AS requests, COUNT(DISTINCT QUESTION_NORM) AS distinct_questions,
       SUM(AI_COUNT_TOKENS('ai_complete', IFF(ROUTE = 'big', 'llama3.3-70b', 'llama3.1-8b'), PROMPT)) AS est_input_tokens
FROM DAY52_REQUESTS GROUP BY ROUTE;

-- 2. Your own exact cache: key = prompt version + model + normalized question
CREATE TABLE IF NOT EXISTS LLM_CACHE (
  CACHE_KEY STRING, MODEL STRING, PROMPT_VERSION STRING, QUESTION_NORM STRING, GUARD_SIG STRING,
  ANSWER STRING, CREATED_AT TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP());

-- 3. Answer only DISTINCT misses, routed: the small model for plain questions, the big one for shorthand and lay words.
--    One INSERT per model keeps the model name a constant. temperature 0 keeps it cacheable.
INSERT INTO LLM_CACHE (CACHE_KEY, MODEL, PROMPT_VERSION, QUESTION_NORM, GUARD_SIG, ANSWER)
SELECT k, 'llama3.1-8b', 'grounded-v50', QUESTION_NORM, GUARD_SIG,
       AI_COMPLETE('llama3.1-8b', PROMPT, {'temperature': 0, 'max_tokens': 64})
FROM (SELECT SHA2('grounded-v50|small|' || QUESTION_NORM) AS k, QUESTION_NORM, GUARD_SIG, ANY_VALUE(PROMPT) AS PROMPT
      FROM DAY52_REQUESTS WHERE ROUTE = 'small' GROUP BY 1, 2, 3) m
WHERE NOT EXISTS (SELECT 1 FROM LLM_CACHE c WHERE c.CACHE_KEY = m.k);

INSERT INTO LLM_CACHE (CACHE_KEY, MODEL, PROMPT_VERSION, QUESTION_NORM, GUARD_SIG, ANSWER)
SELECT k, 'llama3.3-70b', 'grounded-v50', QUESTION_NORM, GUARD_SIG,
       AI_COMPLETE('llama3.3-70b', PROMPT, {'temperature': 0, 'max_tokens': 64})
FROM (SELECT SHA2('grounded-v50|big|' || QUESTION_NORM) AS k, QUESTION_NORM, GUARD_SIG, ANY_VALUE(PROMPT) AS PROMPT
      FROM DAY52_REQUESTS WHERE ROUTE = 'big' GROUP BY 1, 2, 3) m
WHERE NOT EXISTS (SELECT 1 FROM LLM_CACHE c WHERE c.CACHE_KEY = m.k);

-- 4. Hit rate: how many requests the cache answers once each distinct question has been answered once
SELECT COUNT(*) AS requests, COUNT(DISTINCT QUESTION_NORM) AS llm_calls_needed,
       1 - COUNT(DISTINCT QUESTION_NORM) / COUNT(*) AS exact_hit_rate
FROM DAY52_REQUESTS;

-- 5. Semantic cache lookup (optional): nearest cached question by cosine similarity, guard signature must match.
--    The threshold must be re-tuned for THIS embedding model on labeled pairs (the local 0.80 was for MiniLM).
SELECT r.RID, r.QUESTION, c.QUESTION_NORM AS cached_question,
       VECTOR_COSINE_SIMILARITY(AI_EMBED('snowflake-arctic-embed-m-v1.5', r.QUESTION_NORM),
                                AI_EMBED('snowflake-arctic-embed-m-v1.5', c.QUESTION_NORM)) AS sim
FROM DAY52_REQUESTS r JOIN LLM_CACHE c ON c.GUARD_SIG = r.GUARD_SIG
WHERE r.RID < 50
QUALIFY ROW_NUMBER() OVER (PARTITION BY r.RID ORDER BY sim DESC) = 1;

-- 6. What did it cost? (account usage views lag; check the next day)
SELECT * FROM SNOWFLAKE.ACCOUNT_USAGE.CORTEX_FUNCTIONS_QUERY_USAGE_HISTORY ORDER BY 1 DESC LIMIT 20;

ALTER WAREHOUSE DS90_XS SUSPEND;
```

The same from Python: read the cache, compare with the local run (reference, NOT run):

```python
# pip install snowflake-snowpark-python ; connection details live in ~/.snowflake/connections.toml, never in code
import pandas as pd
from snowflake.snowpark import Session
import serving as S

session = Session.builder.config("connection_name", "ds90").create()
session.sql("USE WAREHOUSE DS90_XS").collect()
cache = session.sql("SELECT QUESTION_NORM, MODEL, ANSWER FROM DS90.DAY52.LLM_CACHE").to_pandas()
reqs = pd.read_csv("day52_requests.csv")
hit = reqs.QUESTION_NORM.isin(cache.QUESTION_NORM)
print(f"exact cache covers {hit.mean():.0%} of requests; distinct LLM calls {reqs.QUESTION_NORM.nunique()}")
# score the answers with the Day 50 schema and support check before trusting them (see Day 50 and Day 51)
session.sql("ALTER WAREHOUSE DS90_XS SUSPEND").collect()
session.close()
```

Local reference numbers (MOCK models, xAI list prices): baseline $2.132 per 1,000 requests, shipped habits
$0.163 per 1,000 requests, quality 0.754 -> 0.728.
