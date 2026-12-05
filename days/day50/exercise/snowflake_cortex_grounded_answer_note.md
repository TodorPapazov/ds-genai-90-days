# Day 50 on Snowflake: grounded answers with COMPLETE over Cortex Search results (reference SQL and Python, run it yourself)

NOT RUN on the lesson box: there is no Snowflake connection there (no ~/.snowflake config, no SNOWFLAKE_* variables).
Simulated data only. Never paste a password, token or key into this file, a notebook, or git.

Same idea as the local run: Cortex Search returns the top 5 chunks, each chunk gets an id like c123, the context block
and the rules go into the prompt, SNOWFLAKE.CORTEX.COMPLETE returns JSON constrained by a schema (response_format),
and Pydantic plus the citation and support checks from grounding.py validate it on your side. Schema-constrained output
fixes the SHAPE; it does not check that the cited ids were in the context or that a sentence is supported. Those checks
are still yours.

Docs checked Dec 5, 2026: "COMPLETE (SNOWFLAKE.CORTEX)" (legacy function, options object with temperature, max_tokens and
response_format; the page says it will be deprecated by the end of 2026), "AI_COMPLETE (Structured outputs)" (the
canonical replacement: response_format is its own argument) and "Migrate legacy SNOWFLAKE.CORTEX functions to AI Functions".
Cortex Search syntax follows the Day 47 to 49 notes. Check the current docs and the Service Consumption Table before running.

Cost (check the Service Consumption Table before running):
- Warehouse: X-Small DS90_XS with AUTO_SUSPEND = 60 (about 1 credit per hour while running, billed per second with a
  60 second minimum each time it resumes). Suspend it when you finish.
- Cortex Search: re-embedding the 1,144 chunks for the new service is about 0.003 AI credits (snowflake-arctic-embed-m-v1.5,
  0.03 AI credits per 1M tokens); serving is 6.3 AI credits per GB-month while RESUMED, about 0.02 credits per month here.
- COMPLETE with llama3.1-8b (0.132 AI credits per 1M tokens): the local run sent about 157,000 tokens for 162 questions,
  so about 0.02 AI credits. Bigger models cost many times more per token; price them in the table before you switch.
- Suspend serving, then drop the service when your numbers are written down.

Load first (same as Days 46 to 49): run the Day 49 script so DS90.DAY49.NOTE_CHUNKS exists, and load day50_queries.csv
as DAY50_QUERIES (QID, FACT_ID, QTYPE, NOTE_ID, SECTION, KEY, QUERY, KIND; "Field optionally enclosed by" = double quote).

```sql
-- Day 50: grounded answer with citations over Cortex Search results (reference, NOT run by the lesson bot)
USE WAREHOUSE DS90_XS;            -- X-Small, AUTO_SUSPEND = 60 (created on Day 49)
CREATE SCHEMA IF NOT EXISTS DS90.DAY50;
USE SCHEMA DS90.DAY50;

-- 1. Day 49 chunks plus a stable chunk id the model can cite
CREATE OR REPLACE TABLE NOTE_CHUNKS AS
SELECT 'c' || (ROW_NUMBER() OVER (ORDER BY NOTE_ID, SEC_NO, PART_NO) - 1) AS CHUNK_ID,
       NOTE_ID, DX, SECTION, CHUNK_TEXT
FROM DS90.DAY49.NOTE_CHUNKS;

CREATE OR REPLACE CORTEX SEARCH SERVICE NOTE_SEARCH_50
  ON CHUNK_TEXT
  ATTRIBUTES DX, SECTION, NOTE_ID
  WAREHOUSE = DS90_XS
  TARGET_LAG = '1 day'
  EMBEDDING_MODEL = 'snowflake-arctic-embed-m-v1.5'
AS SELECT CHUNK_ID, CHUNK_TEXT, DX, SECTION, NOTE_ID FROM NOTE_CHUNKS;

-- 2. One question: top 5 chunks -> context block with ids -> COMPLETE with a JSON schema
WITH hits AS (
  SELECT r.INDEX AS RNK, r.VALUE:CHUNK_ID::VARCHAR AS CHUNK_ID, r.VALUE:NOTE_ID::INT AS NOTE_ID,
         r.VALUE:SECTION::VARCHAR AS SECTION, r.VALUE:CHUNK_TEXT::VARCHAR AS CHUNK_TEXT
  FROM TABLE(FLATTEN(PARSE_JSON(SNOWFLAKE.CORTEX.SEARCH_PREVIEW('DS90.DAY50.NOTE_SEARCH_50',
    '{"query": "Which patient had the water pill dose raised to twice a day for leg swelling?",
      "columns": ["CHUNK_ID", "NOTE_ID", "SECTION", "CHUNK_TEXT"], "limit": 5}'))['results'])) r
),
ctx AS (
  SELECT LISTAGG('<chunk id="' || CHUNK_ID || '" note="N' || LPAD(NOTE_ID::VARCHAR, 3, '0') || '" section="' || SECTION
                 || '">\n' || CHUNK_TEXT || '\n</chunk>', '\n') WITHIN GROUP (ORDER BY RNK) AS CONTEXT,
         ARRAY_AGG(CHUNK_ID) WITHIN GROUP (ORDER BY RNK) AS CONTEXT_IDS
  FROM hits
)
SELECT CONTEXT_IDS,
       SNOWFLAKE.CORTEX.COMPLETE('llama3.1-8b',
         [{'role': 'system', 'content': 'You answer questions about SIMULATED hospital discharge summaries. Use ONLY the context chunks. Do not guess.'},
          {'role': 'user', 'content': '<context>\n' || CONTEXT || '\n</context>\n'
             || 'RULES: at most 3 sentences; every sentence cites the chunk ids it comes from; cite only ids in the context; '
             || 'copy numbers and drug names exactly; if the chunks do not contain the answer return status not_found with no sentences. Respond in JSON.\n'
             || '<question>Which patient had the water pill dose raised to twice a day for leg swelling?</question>'}],
         {'temperature': 0, 'max_tokens': 400,
          'response_format': {'type': 'json', 'schema': {
            'type': 'object', 'additionalProperties': false, 'required': ['status', 'sentences'],
            'properties': {
              'status': {'type': 'string', 'enum': ['answered', 'not_found']},
              'sentences': {'type': 'array', 'maxItems': 3, 'items': {
                'type': 'object', 'additionalProperties': false, 'required': ['text', 'citations'],
                'properties': {'text': {'type': 'string'},
                               'citations': {'type': 'array', 'minItems': 1, 'items': {'type': 'string', 'pattern': '^c[0-9]+$'}}}}}}}}}
       ) AS RESPONSE
FROM ctx;
-- Check in your result: every id in RESPONSE is inside CONTEXT_IDS (the schema cannot know that), every sentence has one.
-- AI_COMPLETE form (the canonical function): AI_COMPLETE(model => 'llama3.1-8b', prompt => ..., model_parameters =>
-- {'temperature': 0, 'max_tokens': 400}, response_format => <the same schema object>)

-- 3. Clean up when your numbers are written down: suspend serving first, then drop
ALTER CORTEX SEARCH SERVICE NOTE_SEARCH_50 SUSPEND SERVING;
DROP CORTEX SEARCH SERVICE IF EXISTS NOTE_SEARCH_50;
ALTER WAREHOUSE DS90_XS SUSPEND;
```

Python (snowflake.core + snowflake.cortex): all 162 questions through Cortex Search and COMPLETE, then the SAME Pydantic
validation, citation check, support check and metrics as the local run. The connection comes from your own local
config, never from this file.

```python
# Day 50: grounded answers on Snowflake, scored with the local Day 50 checks (reference, NOT run by the lesson bot).
# pip install snowflake snowflake-snowpark-python snowflake-ml-python ; run inside your day50/ folder
import json, time
import pandas as pd
from snowflake.core import Root
from snowflake.cortex import complete
from snowflake.snowpark import Session
import grounding as G

session = Session.builder.config("connection_name", "ds90").create()   # reads ~/.snowflake/connections.toml on YOUR machine
svc = Root(session).databases["DS90"].schemas["DAY50"].cortex_search_services["NOTE_SEARCH_50"]
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["status", "sentences"],
          "properties": {"status": {"type": "string", "enum": ["answered", "not_found"]},
                         "sentences": {"type": "array", "maxItems": 3, "items": {
                             "type": "object", "additionalProperties": False, "required": ["text", "citations"],
                             "properties": {"text": {"type": "string"},
                                            "citations": {"type": "array", "minItems": 1, "items": {"type": "string"}}}}}}}
q = pd.read_csv("day50_queries.csv")
rows = []
for r in q.itertuples():
    t0 = time.perf_counter()
    hits = svc.search(query=r.query, columns=["CHUNK_ID", "NOTE_ID", "SECTION", "CHUNK_TEXT"], limit=5).results
    ctx = [{"id": h["CHUNK_ID"], "note_id": int(h["NOTE_ID"]), "section": h["SECTION"], "text": h["CHUNK_TEXT"]} for h in hits]
    msgs = G.build_messages(r.query, ctx)                         # the same prompt as the local run
    reply = complete("llama3.1-8b", msgs, session=session,
                     options={"temperature": 0, "max_tokens": 400, "response_format": {"type": "json", "schema": SCHEMA}})
    ms = (time.perf_counter() - t0) * 1000
    ans, err = G.parse_answer(reply if isinstance(reply, str) else json.dumps(reply), [c["id"] for c in ctx])
    ans = ans or G.GroundedAnswer(status="not_found")             # fail closed
    checks, _ = G.support_check(ans, {c["id"]: c["text"] for c in ctx}, "overlap")
    final = G.keep_supported(ans, checks)
    key = " ".join(str(r.key).split()).lower()
    rows.append({"qid": r.qid, "kind": r.kind, "valid": err is None, "status": final.status, "ms": ms,
                 "correct": r.kind == "answerable" and final.status == "answered" and key in " ".join(final.render().split()).lower(),
                 "n_sent": len(ans.sentences), "n_supported": sum(c["supported"] for c in checks)})
d = pd.DataFrame(rows)
a, u = d[d.kind == "answerable"], d[d.kind == "unanswerable"]
print(f"valid JSON + ids: {d.valid.mean():.3f}; correct: {a.correct.mean():.3f}; false abstain: {(a.status == 'not_found').mean():.3f}; "
      f"correct not_found: {(u.status == 'not_found').mean():.3f}; support rate: {d.n_supported.sum() / max(d.n_sent.sum(), 1):.3f}; "
      f"p95 ms (search + COMPLETE): {d.ms.quantile(0.95):.0f}")
session.close()
```
