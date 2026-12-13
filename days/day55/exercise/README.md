# Day 55: the Day 54 safe RAG rebuilt in LangChain and LlamaIndex, compared with the hand-built version

Days 41-54 built every RAG step by hand. Today the same steps run inside two frameworks, on the same 80 SIMULATED
discharge summaries, the same 162 Day 50 questions and the same MOCK answering model, so any difference comes from the
framework pieces. No real patients, no API key needed, no Snowflake connection used.

## What maps to what

| Hand-built (Day) | LangChain | LlamaIndex |
| --- | --- | --- |
| notes CSV -> rows (46) | DataFrameLoader -> Document | Document |
| section chunker (46) | your chunks as Documents, or RecursiveCharacterTextSplitter | your chunks as TextNode, or SentenceSplitter |
| MiniLM embedder (44) | HuggingFaceEmbeddings | HuggingFaceEmbedding |
| numpy cosine top-k (44) | InMemoryVectorStore.as_retriever | VectorStoreIndex.as_retriever |
| BM25 (47) | BM25Retriever (rank_bm25, langchain-community) | BM25Retriever (bm25s) |
| RRF hybrid (47) | EnsembleRetriever (langchain-classic) | QueryFusionRetriever(mode="reciprocal_rerank") |
| query normalizer (48) | custom BaseRetriever (ExpandedBM25) | custom BaseRetriever (ExpandRetriever) |
| defended prompt (50, 53) | ChatPromptTemplate | ChatPromptTemplate |
| llm_client / mock (41) | BaseChatModel (MockChatModel, ChatOpenAI) | CustomLLM (MockLLM55, OpenAILike) |
| Pydantic SafeAnswer (43, 50) | PydanticOutputParser + your allowed-id rule | your parser |
| injection scan (53) | a step in your ask() | node postprocessor (ScanPostprocessor) |
| SafeRAG.ask (54) | LCEL runnables + your ask() | CustomQueryEngine (SafeQueryEngine) |

Still your code in both: de-identification before indexing, the scan rules, allowed ids, one repair, output checks,
re-identification, the cost log (fw_common.py reuses the Day 53-54 modules).

## Quick start

```bash
pip install -r requirements.txt
python lc_rag.py "Who was sent to lung rehab several days a week after discharge?" --variant framework
python lc_rag.py "Who was sent to lung rehab several days a week after discharge?"
python li_rag.py "Who was sent to lung rehab several days a week after discharge?"
python li_rag.py "Who was sent to lung rehab several days a week after discharge?" --variant defaults
python compare.py --fast        # about 1 minute: BM25 pipelines, rules-only de-identification
python compare.py               # about 5 minutes: adds vectors, hybrid and tutorial defaults
pytest -q
```

Variants: `framework` = framework pieces with your chunks, tokenizer and safety steps; `matched` (default) = plus your
Day 48 query normalizer on the BM25 leg; `rrf-expand` (LangChain) = the normalizer as an LCEL `.map()` with rank
fusion; `defaults` = what a quick tutorial gives you (default splitter, vector retriever, default k, plain prompt, no
scan, no repair, no output checks).

Real API (optional, not run on the lesson box): `pip install langchain-openai llama-index-llms-openai-like`, put the
key in `LLM_API_KEY` or `XAI_API_KEY` (environment only, never in a file), then add `--llm real`.

## Files

| File | What it does |
| --- | --- |
| `lc_rag.py` | LangChain build: Documents, splitter, BM25Retriever, vector store, EnsembleRetriever, ExpandedBM25, ChatPromptTemplate, MockChatModel, PydanticOutputParser, LCEL |
| `li_rag.py` | LlamaIndex build: TextNode, SentenceSplitter, BM25Retriever, VectorStoreIndex, QueryFusionRetriever, ExpandRetriever, ScanPostprocessor, MockLLM55, SafeQueryEngine |
| `fw_common.py` | the shared pieces frameworks do not provide: de-identified base, question de-identification, scan, allowed ids, output checks, fail closed |
| `compare.py` | retrieval metrics for 17 retrievers, 162 questions end to end for 10 pipelines, framework cost; writes `compare_card.json`, `compare_retrieval.csv`, `compare_answers.csv` |
| `tests/test_frameworks.py` | prompts identical to Day 54, mock adapters, same cited answer, fail closed, scan inside the frameworks, no real call without a key, floors vs hand-built |
| `snowflake_cortex_framework_note.md` | Cortex Search + AI_COMPLETE and langchain-snowflake as the managed alternative (reference, NOT run) |
| Day 41-54 files | notes, questions, chunker, embedders, BM25, query transforms, grounding, de-identification, injection defenses, `rag.py`, `evaluate.py`, reused unchanged |

## Notes

- langchain-community (BM25Retriever, DataFrameLoader) was sunset by its maintainers in May 2026 and prints a
  DeprecationWarning; EnsembleRetriever lives in langchain-classic. Pin versions and expect to replace these.
- LlamaIndex BM25Retriever warns that the `tokenizer` argument is deprecated (it wants a PyStemmer stemmer).
- LangChain retrievers return Documents without scores, so fusing two query wordings needs ranks (RRF) or a custom
  retriever that reads the scores; LlamaIndex returns NodeWithScore.

## My results
(fill in after your run: retrieval winner, answer agreement, one place the framework helped, one place it hurt)
