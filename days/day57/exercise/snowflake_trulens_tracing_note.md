# Day 57 Snowflake reference: tracing the RAG in the warehouse with AI Observability and TruLens (NOT run)

Status: NOT run. The lesson box has no Snowflake connection (no ~/.snowflake/connections.toml, no SNOWFLAKE_*
variables). Running it spends credits: the X-Small warehouse DS90_XS with AUTO_SUSPEND = 60 while the app runs and
while you query the events, plus Cortex tokens if the app calls Cortex models or you compute judge metrics (Day 56).
Simulated, de-identified data only. Never paste a password, key or token into code, notebooks or git.

Snowflake AI Observability uses TruLens, which is built on OpenTelemetry like Phoenix: `@instrument()` turns a
method into a span with a span type (RECORD_ROOT, RETRIEVAL, GENERATION), TruApp registers the app as an External
Agent object (metadata only), and the spans land in SNOWFLAKE.LOCAL.AI_OBSERVABILITY_EVENTS. You read them in
Snowsight (AI & ML > Evaluations, open a record to see its trace) or with SQL (docs checked Dec 15, 2026).

| Today on the box (tracer.py / Phoenix) | Snowflake AI Observability (TruLens) |
| --- | --- |
| rag.query, CHAIN (root) | span_type RECORD_ROOT (RECORD_ROOT.INPUT / OUTPUT) |
| retrieve:..., RETRIEVER | span_type RETRIEVAL (RETRIEVAL.QUERY_TEXT, RETRIEVED_CONTEXTS) |
| llm:..., LLM | span_type GENERATION |
| deid / scan / output checks, GUARDRAIL | plain @instrument() spans with your own attributes (lambda attributes) |
| traces/*.jsonl + pandas | AI_OBSERVABILITY_EVENTS via GET_AI_OBSERVABILITY_EVENTS / GET_AI_RECORD_TRACE + SQL |
| redact.Redactor, hashed question | de-identify before the app sees text; log ids and hashes in attributes |

```python
# Day 57 reference (NOT run). pip install trulens-core trulens-connectors-snowflake
# Connection from ~/.snowflake/connections.toml (named connection "ds90"), never from values in this file.
import os
from snowflake.snowpark import Session
from trulens.apps.app import TruApp
from trulens.connectors.snowflake import SnowflakeConnector
from trulens.core.otel.instrument import instrument
from trulens.otel.semconv.trace import SpanAttributes

os.environ["TRULENS_OTEL_TRACING"] = "1"
session = Session.builder.config("connection_name", "ds90").create()      # warehouse DS90_XS, AUTO_SUSPEND = 60


class TracedSafeRAG:
    """Day 55 LangChain pipeline with TruLens spans. The question is de-identified BEFORE the root span sees it."""
    def __init__(self, rag, base):
        self.rag, self.base = rag, base

    @instrument(attributes=lambda ret, exception, *args, **kwargs: {"deid.tokens": ret.count("[")})
    def deid(self, question: str) -> str:
        import fw_common as F
        return F.deid_question(self.base, question)

    @instrument(span_type=SpanAttributes.SpanType.RETRIEVAL,
                attributes={SpanAttributes.RETRIEVAL.QUERY_TEXT: "query", SpanAttributes.RETRIEVAL.RETRIEVED_CONTEXTS: "return"})
    def retrieve(self, query: str) -> list:
        return [c["text"] for c in self.out.context]                       # de-identified chunks after the scan

    @instrument(span_type=SpanAttributes.SpanType.GENERATION)
    def generate(self, query: str) -> str:
        return self.out.answer

    @instrument(span_type=SpanAttributes.SpanType.RECORD_ROOT,
                attributes={SpanAttributes.RECORD_ROOT.INPUT: "question", SpanAttributes.RECORD_ROOT.OUTPUT: "return"})
    def answer(self, question: str) -> str:                                # question arrives de-identified
        self.out = self.rag.ask(question)
        self.retrieve(question)
        return self.generate(question)


# app = TracedSafeRAG(lc_rag.LCSafeRAG(base, "bm25", "matched"), base); base = fw_common.load_base()
tru_app = TruApp(app, app_name="DS90_DAY57_RAG", app_version="lc_bm25_traced_v1",
                 connector=SnowflakeConnector(snowpark_session=session), main_method=app.answer)
with tru_app as recording:                                                 # traces are exported while recording
    for q in ["Who was sent to lung rehab several days a week after discharge?"]:
        app.answer(app.deid(q))
session.sql("ALTER WAREHOUSE DS90_XS SUSPEND").collect()
session.close()
```

```sql
-- Day 57 reference (NOT run): read the spans with SQL, find the slowest span types, then suspend.
USE WAREHOUSE DS90_XS;                      -- X-Small, AUTO_SUSPEND = 60
WITH ev AS (
  SELECT * FROM TABLE(SNOWFLAKE.LOCAL.GET_AI_OBSERVABILITY_EVENTS('DS90', 'DAY57', 'DS90_DAY57_RAG', 'EXTERNAL AGENT'))
)
SELECT RECORD:name::string                                   AS span_name,
       COUNT(*)                                              AS spans,
       MEDIAN(DATEDIFF('millisecond', START_TIMESTAMP, TIMESTAMP)) AS p50_ms
  FROM ev
 WHERE RECORD_TYPE = 'SPAN'
 GROUP BY 1
 ORDER BY p50_ms DESC;
ALTER WAREHOUSE DS90_XS SUSPEND;
```

Same rules as on the box: de-identify before anything is traced, log ids, counts and hashes instead of raw text when
in doubt, and check what your traces contain before sharing access. Uncertain (not checked against a live account):
exact TruLens package versions, the event column names in your account (RECORD, RECORD_ATTRIBUTES, START_TIMESTAMP,
TIMESTAMP follow the event table layout), required privileges (CORTEX_USER database role, USAGE on the External Agent).
