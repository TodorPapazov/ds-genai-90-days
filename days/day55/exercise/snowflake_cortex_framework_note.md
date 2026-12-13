# Day 55 Snowflake reference: the managed alternative to a framework (NOT run)

Status: NOT run. The lesson box has no Snowflake connection (no ~/.snowflake/connections.toml, no SNOWFLAKE_*
variables). Running it from the box needs a named connection set up first, and it spends credits: use the X-Small
warehouse DS90_XS with AUTO_SUSPEND = 60 and drop the search service when you finish. Simulated, de-identified data
only. Never paste a password, key or token into code, notebooks or git.

You built the Cortex version of this RAG on Days 37-40 and as a reference on Day 54 (Cortex Search service over
CHUNKS_DEID, AI_COMPLETE with a JSON schema). Today's question is where it sits next to LangChain and LlamaIndex.

| Piece | Hand-built (Days 41-54) | LangChain / LlamaIndex | Snowflake Cortex |
| --- | --- | --- | --- |
| Loader + chunks | pandas + chunk_note | DataFrameLoader + splitter / Document + SentenceSplitter | SQL table + SPLIT_TEXT_RECURSIVE_CHARACTER |
| Embeddings + index | MiniLM + numpy | HuggingFaceEmbeddings + InMemoryVectorStore / VectorStoreIndex | managed inside Cortex Search |
| Keyword + hybrid | BM25 + RRF | BM25Retriever + EnsembleRetriever / QueryFusionRetriever | managed (vector + keyword + reranking) |
| LLM call | llm_client | chat model classes | AI_COMPLETE (SQL) |
| Structured output | Pydantic | PydanticOutputParser / your parser | response_format JSON schema |
| De-identification, scan, output checks | your code | still your code | masking policies, AI_REDACT, SQL checks (still yours) |
| Cost | tokens x list price | tokens x list price | credits: warehouse + search serving + AI tokens |

LangChain can also call the Cortex pieces from Python with the langchain-snowflake package
(SnowflakeCortexSearchRetriever, ChatSnowflake), so the framework becomes the glue and Snowflake does the indexing.

```python
# Day 55 reference (NOT run). pip install langchain-snowflake snowflake-snowpark-python
# Connection comes from ~/.snowflake/connections.toml (a named connection), never from values in this file.
from snowflake.snowpark import Session
from langchain_snowflake import ChatSnowflake, SnowflakeCortexSearchRetriever

session = Session.builder.config("connection_name", "ds90").create()      # warehouse DS90_XS, AUTO_SUSPEND = 60
retriever = SnowflakeCortexSearchRetriever(session=session, service_name="DS90.DAY54.DAY54_CHUNKS", k=5,
                                           search_columns=["CHUNK_ID", "NOTE_ID", "SECTION", "CHUNK_TEXT"],
                                           content_field="CHUNK_TEXT", auto_format_for_rag=False)
llm = ChatSnowflake(session=session, model="llama3.3-70b", temperature=0, max_tokens=300)
docs = retriever.invoke("Who was sent to lung rehab several days a week?")
chunks = [{"id": d.metadata["CHUNK_ID"], "note_id": int(d.metadata["NOTE_ID"]), "section": d.metadata["SECTION"],
           "text": d.metadata["CHUNK_TEXT"]} for d in docs]
# then the SAME steps as lc_rag.py: scan_chunks -> PROMPT (defended) -> llm -> PydanticOutputParser -> allowed ids
# -> one repair -> output checks. Cortex does not do those for you.
session.close()
```

```sql
-- Day 55 reference (NOT run): the same question fully in SQL, as on Day 54. Suspend the warehouse when done.
USE WAREHOUSE DS90_XS;                      -- X-Small, AUTO_SUSPEND = 60
SELECT SNOWFLAKE.CORTEX.SEARCH_PREVIEW('DS90.DAY54.DAY54_CHUNKS',
  '{"query": "Who was sent to lung rehab several days a week?", "columns": ["CHUNK_ID", "NOTE_ID", "SECTION", "CHUNK_TEXT"], "limit": 5}');
-- answer step: AI_COMPLETE(model => 'llama3.3-70b', prompt => ..., model_parameters => {'temperature': 0},
--              response_format => {'type': 'json', 'schema': {...SafeAnswer fields...}})   (see Day 54 note)
ALTER WAREHOUSE DS90_XS SUSPEND;
DROP CORTEX SEARCH SERVICE IF EXISTS DS90.DAY54.DAY54_CHUNKS;    -- serving credits accrue while it exists
```

When to pick which:
- Data already lives in Snowflake and governance matters most: Cortex Search + AI_COMPLETE (no embeddings to run, no
  index to host, access control and masking stay in the warehouse). You pay credits and give up control of the ranking.
- Many integrations, agents or tool calling around the RAG: a framework (LangChain / LlamaIndex) as glue, possibly
  with the Cortex retriever inside it.
- Small, fixed pipeline you must explain line by line and test: your own code (Day 54), as today's numbers show.

Not checked today: Cortex credit rates, model availability by region, and langchain-snowflake behavior against a live
account. Read the Snowflake Service Consumption Table before running.
