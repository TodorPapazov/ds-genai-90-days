# Day 51 on Snowflake: AI_COMPLETE as the judge, agreement with labels in SQL (reference SQL and Python, run it yourself)

NOT RUN on the lesson box: there is no Snowflake connection there (no ~/.snowflake config, no SNOWFLAKE_* variables).
Simulated data only. Never paste a password, token or key into this file, a notebook, or git.

Same idea as the local run: every answer goes to a judge model with the rubric, the context chunks and the answer;
the reply is constrained by a JSON schema (response_format), and you compare the verdicts with the labels using
Cohen's kappa. Schema-constrained output fixes the SHAPE of the verdict. It does not make the judge right, and it does
not check that an "unsupported" index points at a real sentence: run the local Pydantic JudgeVerdict on the replies too.

Docs checked Dec 6, 2026: "AI_COMPLETE (Structured outputs)" (response_format => {'type': 'json', 'schema': ...}; for OpenAI
models every object needs additionalProperties false and a full required list) and the Snowflake Service Consumption
Table effective Dec 3, 2026. SNOWFLAKE.CORTEX.COMPLETE is the legacy form (see Day 50); AI_COMPLETE is the current one.

Cost (check the Service Consumption Table before running):
- Warehouse: X-Small DS90_XS with AUTO_SUSPEND = 60 (about 1 credit per hour while running, billed per second with a
  60 second minimum each time it resumes). Suspend it when you finish.
- Judge with AI_COMPLETE llama3.3-70b (0.432 AI credits per 1M tokens, input and output): the local prompts are about
  594,150 tokens zero-shot for the 622 answers (about 0.26 AI credits) and 758,688 tokens few-shot
  (about 0.33 AI credits). llama3.1-8b is 0.132 per 1M (cheaper, usually a weaker judge); bigger or newer
  models cost several times more. Start with LIMIT 50, check the kappa, then scale.
- A judge from a different model family than the generator reduces self-preference.

Load first: run `python export_for_snowflake.py` locally (no connection needed). It writes day51_judge_items.csv
(ITEM_ID, QID, VARIANT, N_SENTENCES, PROMPT_ZERO, PROMPT_FEW, GOLD_FAITHFUL, GOLD_CITATION, GOLD_RELEVANT).
Load it in Snowsight as DS90.DAY51.JUDGE_ITEMS ("Field optionally enclosed by" = double quote; the prompts have line breaks).

```sql
-- Day 51: AI_COMPLETE as an LLM judge over Day 50 answers, agreement with labels (reference, NOT run by the lesson bot)
USE WAREHOUSE DS90_XS;            -- X-Small, AUTO_SUSPEND = 60 (created on Day 49)
CREATE SCHEMA IF NOT EXISTS DS90.DAY51;
USE SCHEMA DS90.DAY51;
-- JUDGE_ITEMS was loaded from day51_judge_items.csv (see above)

-- 1. Judge a sample first (LIMIT 50), with a JSON schema for the verdict
CREATE OR REPLACE TABLE JUDGE_VERDICTS AS
SELECT ITEM_ID, QID, VARIANT, N_SENTENCES, GOLD_FAITHFUL, GOLD_CITATION, GOLD_RELEVANT,
       AI_COMPLETE(
         model => 'llama3.3-70b',
         prompt => PROMPT_FEW,                              -- PROMPT_ZERO for the zero-shot run
         model_parameters => {'temperature': 0, 'max_tokens': 200},
         response_format => {'type': 'json', 'schema': {
           'type': 'object', 'additionalProperties': false,
           'required': ['faithfulness', 'citation', 'relevance', 'unsupported', 'rationale'],
           'properties': {
             'faithfulness': {'type': 'integer'}, 'citation': {'type': 'integer'}, 'relevance': {'type': 'integer'},
             'unsupported': {'type': 'array', 'items': {'type': 'integer'}},
             'rationale': {'type': 'string'}}}}
       ) AS VERDICT_RAW
FROM JUDGE_ITEMS
ORDER BY ITEM_ID
LIMIT 50;

-- 2. Parse (works whether the reply comes back as an object or as text); PASS = score >= 4
CREATE OR REPLACE VIEW JUDGE_PASS AS
SELECT ITEM_ID, VARIANT, GOLD_FAITHFUL, GOLD_CITATION, GOLD_RELEVANT, V,
       V:faithfulness::INT >= 4 AS J_FAITHFUL, V:citation::INT >= 4 AS J_CITATION, V:relevance::INT >= 4 AS J_RELEVANT,
       V IS NULL OR V:faithfulness::INT NOT BETWEEN 1 AND 5 AS NEEDS_REVIEW      -- fail closed: never a PASS
FROM (SELECT *, TRY_PARSE_JSON(TO_VARCHAR(VERDICT_RAW)) AS V FROM JUDGE_VERDICTS);

-- 3. Cohen's kappa per criterion: (po - pe) / (1 - pe)
WITH pairs AS (
  SELECT 'faithful' AS CRITERION, GOLD_FAITHFUL::BOOLEAN AS G, COALESCE(J_FAITHFUL AND NOT NEEDS_REVIEW, FALSE) AS P FROM JUDGE_PASS
  UNION ALL SELECT 'citation', GOLD_CITATION::BOOLEAN, COALESCE(J_CITATION AND NOT NEEDS_REVIEW, FALSE) FROM JUDGE_PASS
  UNION ALL SELECT 'relevant', GOLD_RELEVANT::BOOLEAN, COALESCE(J_RELEVANT AND NOT NEEDS_REVIEW, FALSE) FROM JUDGE_PASS
), s AS (
  SELECT CRITERION, COUNT(*) AS N, AVG(IFF(G = P, 1, 0)) AS PO, AVG(IFF(G, 1, 0)) AS PG, AVG(IFF(P, 1, 0)) AS PP,
         SUM(IFF(NOT G AND P, 1, 0)) AS FALSE_PASS, SUM(IFF(G AND NOT P, 1, 0)) AS FALSE_FAIL
  FROM pairs GROUP BY CRITERION
)
SELECT CRITERION, N, ROUND(PO, 3) AS ACCURACY, FALSE_PASS, FALSE_FAIL,
       ROUND((PO - (PG * PP + (1 - PG) * (1 - PP))) / NULLIF(1 - (PG * PP + (1 - PG) * (1 - PP)), 0), 3) AS KAPPA
FROM s ORDER BY CRITERION;

-- 4. Where does it disagree? (compare with judge_disagreements.csv from the local run)
SELECT VARIANT, COUNT(*) AS N, AVG(IFF(J_FAITHFUL = GOLD_FAITHFUL::BOOLEAN, 1, 0)) AS FAITHFUL_AGREE,
       AVG(IFF(J_RELEVANT = GOLD_RELEVANT::BOOLEAN, 1, 0)) AS RELEVANT_AGREE
FROM JUDGE_PASS GROUP BY VARIANT ORDER BY VARIANT;

-- 5. Clean up when your numbers are written down
ALTER WAREHOUSE DS90_XS SUSPEND;
```

Python (snowflake-ml-python): the same judge prompts through snowflake.cortex.complete, then the SAME Pydantic
JudgeVerdict, fail-closed rule and kappa as the local run. The connection comes from your own local config, never
from this file.

```python
# Day 51: AI_COMPLETE as the judge, scored with the local schema and kappa (reference, NOT run by the lesson bot).
# pip install snowflake-snowpark-python snowflake-ml-python ; run inside your day51/ folder
import json, time
import numpy as np
from snowflake.cortex import complete
from snowflake.snowpark import Session
import judge as J
from day51_judge_eval import load_items
from judge_schema import JudgeVerdict

session = Session.builder.config("connection_name", "ds90").create()   # reads ~/.snowflake/connections.toml on YOUR machine
SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["faithfulness", "citation", "relevance", "unsupported", "rationale"],
          "properties": {"faithfulness": {"type": "integer"}, "citation": {"type": "integer"}, "relevance": {"type": "integer"},
                         "unsupported": {"type": "array", "items": {"type": "integer"}}, "rationale": {"type": "string"}}}
items = load_items()[:50]                      # a sample first; scale only after the kappa looks right
gold, pred, ms = [], [], []
for it in items:
    msgs = J.judge_messages(it["query"], it["ctx"], it["answer"], few_shot=True)   # the same prompt as the local run
    t0 = time.perf_counter()
    reply = complete("llama3.3-70b", msgs, session=session,
                     options={"temperature": 0, "max_tokens": 200, "response_format": {"type": "json", "schema": SCHEMA}})
    ms.append((time.perf_counter() - t0) * 1000)
    v, err = J.parse_json(reply if isinstance(reply, str) else json.dumps(reply), JudgeVerdict, {"n_sentences": len(it["answer"].sentences)})
    ok = v is not None and all(v.passes().values())                  # fail closed: no valid verdict -> not a PASS
    gold.append(it["gold"]["overall"]); pred.append(ok)
print(f"overall kappa {J.cohen_kappa(np.array(gold), np.array(pred)):.3f}; confusion {J.confusion(gold, pred).tolist()}; "
      f"p50 {np.percentile(ms, 50):.0f} ms, p95 {np.percentile(ms, 95):.0f} ms per verdict")
session.close()
```
