# Day 56 Snowflake reference: RAG evaluation in the warehouse with AI Observability and TruLens (NOT run)

Status: NOT run. The lesson box has no Snowflake connection (no ~/.snowflake/connections.toml, no SNOWFLAKE_*
variables), so box access needs setup first. Running it spends credits: the X-Small warehouse DS90_XS with
AUTO_SUSPEND = 60, plus Cortex tokens for the LLM judge on every metric of every record. Simulated, de-identified data
only. Never paste a password, key or token into code, notebooks or git.

Snowflake AI Observability (Cortex AI, docs checked Dec 14, 2026) runs the same idea as today's Ragas script inside
your account: TruLens traces your app, a run invokes it over a dataset, and a Cortex model judges each record
(default judge llama3.1-70b; you can pick another). Results land in Snowsight (AI & ML > Evaluations) and in
SNOWFLAKE.LOCAL.AI_OBSERVABILITY_EVENTS.

| Today (Ragas, ragas_mock.py) | AI Observability (TruLens) | Needs a reference? |
| --- | --- | --- |
| faithfulness | groundedness | no |
| context precision (with reference) | context relevance (judged against the query, not a reference) | no |
| context recall | (no direct twin; use correctness or your own label metric) | yes |
| answer relevancy | answer relevance | no |
| your Day 50 key phrase check | correctness (vs GROUND_TRUTH_OUTPUT) | yes |
| MockRagasJudge / llm_factory | llm_judge_name = a Cortex model | |

```python
# Day 56 reference (NOT run). pip install trulens-core trulens-connectors-snowflake trulens-providers-cortex
# Connection from ~/.snowflake/connections.toml (named connection "ds90"), never from values in this file.
import os
import pandas as pd
from snowflake.snowpark import Session
from trulens.apps.app import TruApp
from trulens.connectors.snowflake import SnowflakeConnector
from trulens.core.otel.instrument import instrument
from trulens.core.run import RunConfig
from trulens.otel.semconv.trace import SpanAttributes

os.environ["TRULENS_OTEL_TRACING"] = "1"
session = Session.builder.config("connection_name", "ds90").create()      # warehouse DS90_XS, AUTO_SUSPEND = 60


class TracedRAG:
    """Wraps the Day 55 LangChain pipeline (lc_rag.LCSafeRAG) so TruLens sees the retrieval and the answer."""
    def __init__(self, rag):
        self.rag = rag

    @instrument(span_type=SpanAttributes.SpanType.RETRIEVAL,
                attributes={SpanAttributes.RETRIEVAL.QUERY_TEXT: "query", SpanAttributes.RETRIEVAL.RETRIEVED_CONTEXTS: "return"})
    def retrieve(self, query: str) -> list:
        return [c["text"] for c in self.rag.ask(query).context]          # de-identified chunks after the scan

    @instrument(span_type=SpanAttributes.SpanType.RECORD_ROOT,
                attributes={SpanAttributes.RECORD_ROOT.INPUT: "query", SpanAttributes.RECORD_ROOT.OUTPUT: "return"})
    def answer(self, query: str) -> str:
        self.retrieve(query)
        return self.rag.ask(query).answer


app = TracedRAG(rag)    # rag = lc_rag.LCSafeRAG(fw_common.load_base(), "bm25", "matched")
tru_app = TruApp(app, app_name="DS90_DAY56_RAG", app_version="lc_bm25_v1",
                 connector=SnowflakeConnector(snowpark_session=session))
df = pd.read_csv("ragas_scores.csv").query("pipeline == 'lc_bm25' and kind == 'answerable'")[["question", "reference"]]
run = tru_app.add_run(run_config=RunConfig(
    run_name="day56_lc_bm25", source_type="DATAFRAME", dataset_name="day50_answerable_deid",
    dataset_spec={"RECORD_ROOT.INPUT": "question", "RETRIEVAL.QUERY_TEXT": "question", "RECORD_ROOT.GROUND_TRUTH_OUTPUT": "reference"},
    llm_judge_name="llama3.1-70b"))
run.start(input_df=df)                         # invokes the app on every row (blocking)
run.compute_metrics(metrics=["groundedness", "context_relevance", "answer_relevance", "correctness"])   # async, judge credits
session.sql("ALTER WAREHOUSE DS90_XS SUSPEND").collect()
session.close()
```

```sql
-- Day 56 reference (NOT run): read the scores back with SQL, then suspend.
USE WAREHOUSE DS90_XS;                      -- X-Small, AUTO_SUSPEND = 60
SELECT *
  FROM TABLE(SNOWFLAKE.LOCAL.GET_AI_OBSERVABILITY_EVENTS('DS90', 'DAY56', 'DS90_DAY56_RAG', 'EXTERNAL AGENT'))
 LIMIT 20;
ALTER WAREHOUSE DS90_XS SUSPEND;
```

Same rules as the box version: de-identify before anything reaches the judge, compare the judge with your own labels
on a sample before you trust it, and keep pytest floors on your own metrics. Uncertain (not checked against a live
account): exact TruLens package versions, required privileges in your account, and judge credit rates by region.
