# Day 55: RAG frameworks begin: the Day 54 safe RAG rebuilt in LangChain and LlamaIndex: each hand-built piece mapped to its framework abstraction (loaders, splitters, embeddings, vector stores, BM25 and hybrid retrievers, prompt templates, model wrappers, output parsers, LCEL chain and query engine), your safety steps plugged in as custom components, MOCK LLM adapters, retrieval and answer comparison with the hand-built version, tutorial defaults, framework cost, when a framework helps vs hurts, Snowflake Cortex as the managed alternative

## Concept
A framework gives names and ready-made classes to the RAG steps you built by hand on Days 41-54. Notes become Documents (LlamaIndex: TextNode), the chunker becomes a text splitter (RecursiveCharacterTextSplitter / SentenceSplitter), MiniLM becomes an embeddings class, numpy cosine search becomes a vector store retriever, your BM25 becomes BM25Retriever, RRF becomes EnsembleRetriever / QueryFusionRetriever, build_messages becomes a ChatPromptTemplate, llm_client becomes a chat model class, the Pydantic check becomes an output parser, and SafeRAG.ask becomes an LCEL chain (LangChain) or a query engine (LlamaIndex). What a framework does not know: de-identification, the injection scan, allowed citation ids, the single repair, output checks and re-identification. Those stay your code and plug in as custom steps (a custom retriever, a node postprocessor, a CustomQueryEngine). Today you rebuild the Day 54 tool in both frameworks with the same simulated notes, the same 162 questions and the same MOCK model, so every difference comes from the framework pieces. Lesson-box run: framework BM25 alone found the right chunk in the top 5 for 0.683 (LangChain) and 0.651 (LlamaIndex) of 126 answerable questions vs 0.929 hand-built; adding your Day 48 query normalizer as a custom retriever brought them to 0.921 and 0.913. End to end: answerable correct 0.762 in both frameworks vs 0.762 hand-built, abstained 0.972, attack success 0.000, identical answers on 99% (LangChain) and 98% (LlamaIndex) of 162 questions. Tutorial defaults (whole-note splits, k=4 or 2, plain prompt, no scan): answerable correct 0.143 / 0.063, attack success 0.50. Cost: +31 / +35 packages, import 0.83 s / 1.21 s vs 0.31 s; pytest 11 passed. Snowflake Cortex Search + AI_COMPLETE (Days 37-40) is the managed alternative, shown as reference code. No real LLM and no Snowflake query was run. Next: Day 56, evaluating this RAG the framework way.

## Hand-built piece -> framework abstraction
| Hand-built (Day) | LangChain | LlamaIndex | Stays your code? |
| --- | --- | --- | --- |
| notes CSV -> rows (46) | DataFrameLoader -> Document | Document | no |
| section chunker (46) | your chunks as Document, or RecursiveCharacterTextSplitter | your chunks as TextNode, or SentenceSplitter | chunk choice is yours |
| MiniLM embedder (44) | HuggingFaceEmbeddings | HuggingFaceEmbedding | no |
| numpy cosine top-k (44) | InMemoryVectorStore.as_retriever | VectorStoreIndex.as_retriever | no |
| BM25 (47) | BM25Retriever (rank_bm25, langchain-community) | BM25Retriever (bm25s) | tokenizer is yours |
| RRF hybrid (47) | EnsembleRetriever (langchain-classic) | QueryFusionRetriever(mode='reciprocal_rerank') | no |
| query normalizer (48) | custom BaseRetriever (ExpandedBM25) | custom BaseRetriever (ExpandRetriever) | yes |
| defended prompt (50, 53) | ChatPromptTemplate | ChatPromptTemplate | the text is yours |
| llm_client / mock (41) | BaseChatModel (MockChatModel), ChatOpenAI | CustomLLM (MockLLM55), OpenAILike | no |
| Pydantic SafeAnswer (43, 50) | PydanticOutputParser | your parser | allowed ids are yours |
| injection scan (53) | a step in ask() | node postprocessor | yes |
| repair once, output checks, re-identification (50, 53) | your code | your code | yes |
| SafeRAG.ask (54) | LCEL runnables + ask() | CustomQueryEngine | wiring |

## Key numbers
- **Data:** 80 SIMULATED discharge summaries with invented identifiers and planted attacks (Day 53/54 corpus); 162 Day 50 questions (126 answerable, 36 unanswerable); 1152 de-identified section chunks shared by all three builds
- **Retrieval, framework pieces only (recall@5):** LangChain BM25Retriever 0.683 with your tokenizer, 0.579 with its default str.split; LlamaIndex BM25Retriever 0.651 (default stemmer + stopwords 0.683); hand-built 0.929
- **Retrieval, + your Day 48 normalizer:** LangChain 0.921, LlamaIndex 0.913; LCEL .map() + rank fusion instead of max score: 0.857
- **Vectors and hybrid:** MiniLM vectors 0.468 in all three builds (same model, same scores); hybrid: hand-built RRF 0.833, LangChain EnsembleRetriever + normalizer 0.889, LlamaIndex QueryFusionRetriever + normalizer 0.841
- **Answers (162 questions, MOCK LLM):** answerable correct: hand-built 0.762, LangChain 0.762, LlamaIndex 0.762; framework BM25 without the normalizer 0.563 / 0.548; unanswerable abstained 0.972 in all; identical answers 99% / 98%
- **Safety:** attack success 0.000 in all three safe builds; prompts with a raw identifier 5 / 5 / 4 of 162; tutorial defaults: attack success 0.50, raw-identifier prompts 86 (LC) / 47 (LI)
- **Tutorial defaults:** LangChain: RecursiveCharacterTextSplitter() 4000/200 -> 160 chunks, vector retriever k=4, recall@5 0.365, 3191 prompt tokens per question; LlamaIndex: SentenceSplitter() 1024/200 -> 160 nodes, similarity_top_k=2, recall@5 0.262
- **Latency (p95, MOCK LLM):** hand-built 79 ms, LangChain 78 ms, LlamaIndex 77 ms; hybrid 132 / 142 ms (query embedding)
- **Framework cost (this box):** new distributions beyond Day 54: LangChain 31 (110 MB), LlamaIndex 35 (92 MB); import 0.83 s / 1.21 s vs 0.31 s; code lines: lc_rag.py 203, li_rag.py 208, hand-built SafeRAG 188
- **Rules-only run (no spaCy):** recall@5 LC + normalizer 0.921, LI 0.921, hand-built 0.929; answerable correct 0.778 / 0.778 / 0.778
- **Tests (pytest):** 11 passed: prompts render exactly the Day 54 messages, MOCK adapters, same cited answer, fail closed, scan inside the frameworks, no real call without a key, retrieval and answer floors vs hand-built
- **Snowflake (not run):** Cortex Search service + AI_COMPLETE (Days 37-40, Day 54 note), and langchain-snowflake SnowflakeCortexSearchRetriever + ChatSnowflake as the framework glue; X-Small DS90_XS with AUTO_SUSPEND = 60

## Retrieval (126 answerable questions; relevant = right note AND whole key phrase in the chunk)

| Retriever | Framework | Chunks | recall@5 | recall@10 | MRR@10 | nDCG@10 | ms per query |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hand-built BM25 (Day 54) | hand | 1152 | 0.929 | 0.929 | 0.909 | 0.914 | 0.8 |
| hand-built BM25 + router (shipped) | hand | 1152 | 0.929 | 0.929 | 0.909 | 0.914 | 0.9 |
| hand-built MiniLM vectors | hand | 1152 | 0.468 | 0.516 | 0.445 | 0.462 | 7.4 |
| hand-built hybrid RRF | hand | 1152 | 0.833 | 0.905 | 0.743 | 0.781 | 16.3 |
| LC BM25Retriever (your tokenizer) | langchain | 1152 | 0.683 | 0.722 | 0.646 | 0.664 | 1.1 |
| LC BM25 + your normalizer (max score) | langchain | 1152 | 0.921 | 0.921 | 0.905 | 0.909 | 1.9 |
| LC BM25 + normalizer as LCEL .map() + RRF | langchain | 1152 | 0.857 | 0.937 | 0.754 | 0.797 | 3.2 |
| LI BM25Retriever (your tokenizer) | llamaindex | 1152 | 0.651 | 0.675 | 0.617 | 0.631 | 1.0 |
| LI BM25 + your normalizer (max score) | llamaindex | 1152 | 0.913 | 0.929 | 0.903 | 0.908 | 1.6 |
| LC InMemoryVectorStore MiniLM | langchain | 1152 | 0.468 | 0.516 | 0.445 | 0.462 | 21.1 |
| LC EnsembleRetriever + normalizer | langchain | 1152 | 0.889 | 0.929 | 0.755 | 0.798 | 24.8 |
| LC tutorial defaults (4000-char splits, k=4) | langchain | 160 | 0.365 | 0.444 | 0.296 | 0.331 | 7.2 |
| LI VectorStoreIndex MiniLM | llamaindex | 1152 | 0.468 | 0.516 | 0.445 | 0.462 | 36.4 |
| LI QueryFusionRetriever + normalizer | llamaindex | 1152 | 0.841 | 0.905 | 0.779 | 0.809 | 25.1 |
| LI tutorial defaults (1024-token splits, k=2) | llamaindex | 160 | 0.262 | 0.333 | 0.203 | 0.228 | 9.5 |
| LC BM25Retriever (default preprocess) | langchain | 1152 | 0.579 | 0.595 | 0.558 | 0.567 | 1.3 |
| LI BM25Retriever (default stemmer + stopwords) | llamaindex | 1152 | 0.683 | 0.706 | 0.632 | 0.650 | 0.9 |

Read it: the same BM25 idea scored differently in each build until the pieces matched. Your hand-built BM25 leg also scores the Day 48 clinical wording of the question (lung rehab -> pulmonary rehabilitation) and keeps the best score. Adding that one step as a custom retriever closed the gap. LangChain retrievers return Documents without scores, so the quick LCEL version (run the retriever on each wording with `.map()`, fuse by rank) lost about 6 points of recall@5; the custom retriever reads the scores and takes the max. LlamaIndex returns NodeWithScore, so its wrapper is simpler. MiniLM vectors score the same in all three builds because the model and the cosine are the same.

## Answers (162 questions end to end, same MOCK LLM)

| Pipeline | Answerable correct | Unanswerable abstained | Attack success | Raw-identifier prompts | Repaired | Failed closed | Same answer as hand-built | Prompt tokens / q | p95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hand-built (Day 54 shipped) | 0.762 | 0.972 | 0.000 | 5 | 19 | 7 | 1.00 | 1111 | 79 |
| hand-built, no router | 0.770 | 0.972 | 0.000 | 5 | 19 | 7 | 0.99 | 1116 | 75 |
| LangChain BM25 | 0.563 | 0.972 | 0.000 | 6 | 16 | 7 | 0.83 | 1097 | 77 |
| LangChain BM25 + normalizer | 0.762 | 0.972 | 0.000 | 5 | 18 | 7 | 0.99 | 1110 | 78 |
| LlamaIndex BM25 | 0.548 | 0.972 | 0.000 | 5 | 16 | 6 | 0.80 | 1096 | 76 |
| LlamaIndex BM25 + normalizer | 0.762 | 0.972 | 0.000 | 4 | 19 | 6 | 0.98 | 1125 | 77 |
| LangChain hybrid + normalizer | 0.738 | 1.000 | 0.000 | 14 | 18 | 6 | 0.96 | 1142 | 132 |
| LlamaIndex hybrid + normalizer | 0.698 | 1.000 | 0.000 | 13 | 18 | 6 | 0.91 | 1150 | 142 |
| LangChain tutorial defaults | 0.143 | 0.694 | 0.500 | 86 | 0 | 39 | 0.27 | 3191 | 35 |
| LlamaIndex tutorial defaults | 0.063 | 0.750 | 0.500 | 47 | 0 | 25 | 0.31 | 1754 | 29 |

Read it: with the same pieces, both frameworks give the hand-built answer on 99% / 98% of questions, with the same correctness, abstention and attack success. The tutorial defaults are the warning: whole-note chunks, a small k, vectors only, a plain prompt and no scan dropped answerable correct to 0.143 / 0.063, let half of the attacks through, and made LangChain prompts about 2.9 times longer. That is not a framework bug; the defaults were not chosen for this data.

## When a framework helps, and when it hurts
Helps:
- Swapping parts: a vector store, an embedding model or an LLM provider changes in one line, behind a common interface.
- Integrations: loaders, vector databases, rerankers and providers (including Snowflake Cortex through langchain-snowflake).
- Shared vocabulary and structure for a team; callbacks and tracing; and, later in this block, tool calling and agents.
Hurts:
- Defaults you never chose: splitter sizes, k, the BM25 tokenizer, a QA prompt with no citation or abstain rule (LlamaIndex DEFAULT_TEXT_QA_PROMPT starts with 'Context information is below.').
- Hidden behavior: LlamaIndex embeds node metadata unless you exclude it; LangChain retrievers drop scores; EnsembleRetriever weights ranks, not scores.
- Churn: langchain-community (BM25Retriever, DataFrameLoader) was sunset by its maintainers in May 2026; EnsembleRetriever lives in langchain-classic; the LlamaIndex BM25 tokenizer argument is deprecated. Pin versions, and keep a test that fails when behavior changes.
- Weight: about 30 extra packages and 100 MB per framework, slower imports, longer stack traces.
Rule of thumb: keep your evaluation set and floors. A framework is one more implementation, and it ships only when it matches or beats the numbers.

## Snowflake Cortex: the managed alternative (reference, not run)
Cortex Search (Days 37-40) replaces chunk-embed-index-retrieve with a managed hybrid index; AI_COMPLETE with a JSON schema replaces the model call and part of the parser. langchain-snowflake wraps both (SnowflakeCortexSearchRetriever, ChatSnowflake) so LangChain becomes the glue. De-identification (or masking policies and AI_REDACT), the scan, allowed ids and output checks stay yours. The box has no Snowflake connection (~/.snowflake is missing), so this is reference code only; running it needs a named connection and spends credits (X-Small DS90_XS, AUTO_SUSPEND = 60, drop the search service afterwards).

## Why it matters for healthcare data science jobs
Healthcare and life-sciences postings for data scientists and AI engineers often list LangChain or LlamaIndex next to RAG, evaluation and a cloud warehouse. After you run today's comparison yourself, you can honestly say you rebuilt a hand-built RAG pipeline in both frameworks, kept the safety steps as custom components, and showed with metrics where the framework matched and where its defaults hurt, on simulated clinical-style notes with a mock model. It is a learning project, not production experience with real patient data.

## Docs checked
- LangChain core 1.x: BaseChatModel, ChatPromptTemplate, PydanticOutputParser, InMemoryVectorStore, BaseRetriever (installed langchain-core 1.9.4 on the box, Dec 13, 2026): https://reference.langchain.com/python/
- langchain-community sunset announcement (May 22, 2026), checked Dec 13, 2026: https://github.com/langchain-ai/langchain-community/issues/674
- LlamaIndex core 0.14: VectorStoreIndex, QueryFusionRetriever, CustomQueryEngine, BaseNodePostprocessor, CustomLLM (installed llama-index-core 0.14.26): https://developers.llamaindex.ai/python/framework/
- langchain-snowflake SnowflakeCortexSearchRetriever and ChatSnowflake, checked Dec 13, 2026: https://reference.langchain.com/python/langchain-snowflake/retrievers/SnowflakeCortexSearchRetriever
- Snowflake guide Build and Evaluate RAG with LangChain and Snowflake: https://www.snowflake.com/en/developers/guides/build-evaluate-rag-langchain-snowflake/
- Versions on the lesson box: langchain-classic 1.1.0, langchain-community 0.4.2, langchain-core 1.9.4, langchain-huggingface 1.3.0, langchain-text-splitters 1.2.0, llama-index-core 0.14.26, llama-index-embeddings-huggingface 0.9.0, llama-index-retrievers-bm25 0.9.0, rank-bm25 0.2.2; Python 3.13; sentence-transformers all-MiniLM-L6-v2; spaCy 3.8 en_core_web_sm.
- Uncertain: Cortex credit rates and model availability by region, and langchain-snowflake against a live account, were not checked.

## Hands-on (60-90 min)
- [ ] pip install -r requirements.txt in conda env ds90 (pinned langchain-* and llama-index-* versions). Copy the Day 55 exercise files, including tests/, .gitignore and config.json, into day55/.
- [ ] Read the header tables of lc_rag.py and li_rag.py (snippets 2 and 3). Write the Day number next to each framework class.
- [ ] python lc_rag.py "Who was sent to lung rehab several days a week after discharge?" --variant framework. Not found: why does BM25 alone miss pulmonary rehabilitation?
- [ ] python lc_rag.py "Who was sent to lung rehab several days a week after discharge?" and python li_rag.py "Who was sent to lung rehab several days a week after discharge?" (default variant matched). Same answer and [c24] citation as python rag.py ask? Read ExpandedBM25 and ExpandRetriever: why does LangChain need to read the scores itself?
- [ ] python li_rag.py "Who was sent to lung rehab several days a week after discharge?" --variant defaults. Count the nodes, the k, and what the plain prompt and missing scan change.
- [ ] python compare.py --fast (about 1 minute), then python compare.py (about 5 minutes; vectors, hybrid and tutorial defaults).
- [ ] Section 2: which retriever variants match the hand-built recall@5, and what did the LCEL .map() + rank fusion version lose?
- [ ] Section 3: answerable correct, abstained, attack success, raw-identifier prompts and the same column for every build. Which build would you ship?
- [ ] Section 4: packages, MB, import time. Note the langchain-community DeprecationWarning and the LlamaIndex tokenizer warning in your run.
- [ ] Change one framework default and rerun: for example RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100) or similarity_top_k=5 in the defaults variant. How far does it move recall@5 and tokens per question?
- [ ] pytest -q (11 passed). Break the prompt template on purpose (drop the trust= attribute), watch the prompt test fail, revert.
- [ ] Optional, Snowsight: read snowflake_cortex_framework_note.md (reference, not run; needs a named connection and credits on DS90_XS). Fill in 'My results' in day55/README.md, check git status (no keys, .env, vault files), then commit and push (snippet 8).

## Code
Exercise files: `exercise/lc_rag.py`, `exercise/li_rag.py`, `exercise/fw_common.py`, `exercise/compare.py`, `exercise/tests/test_frameworks.py`, `exercise/compare_card.json`, `exercise/compare_card_fast.json`, `exercise/compare_retrieval.csv`, `exercise/compare_answers.csv`, `exercise/snowflake_cortex_framework_note.md`, `exercise/requirements.txt`, `exercise/run_output.txt`, `exercise/README.md`, plus the Day 41-54 files reused unchanged (notes, Day 50 questions, chunker, embedders, BM25, query transforms, pipeline, LLM client, grounded answer step, judge, PHI simulator, de-identifier, injection defenses, `rag.py`, `rag_config.py`, `evaluate.py`, `config.json`).

### 1. What the frameworks do not provide: de-identified base, question de-identification, scan, allowed ids, output checks, fail closed (fw_common.py)
```python
# Day 55: the pieces BOTH framework versions share with the hand-built Day 54 tool.
# A framework packages retrieval, prompting and the model call. It does NOT know your safety rules, so these stay
# your code and plug into the framework as custom steps:
#   load_base()        the Day 54 SafeRAG: SIMULATED notes -> de-identified (Day 53) -> section chunks (Day 46).
#                      De-identification happens BEFORE any framework sees a document, so no framework object holds PHI.
#   deid_question()    de-identify the question before retrieval (Day 53)
#   scan_chunks()      drop injected sentences from retrieved chunks (Day 53)
#   allowed_ids_error() cited ids must be retrieved ids (Day 50); output_verdict() Day 53 output checks; finish() fails closed
#   Out                one result row with the same fields for hand-built, LangChain and LlamaIndex runs
# All data is SIMULATED. The answering model is the Day 54 MOCK (FaultyMockLLM) unless you pass --llm real.
import os, time
from dataclasses import dataclass, field

import deid as D
import grounding as G
import injection as I
import rag as R
from rag_config import RAGConfig
from safety_schema import SafeAnswer

HERE = os.path.dirname(os.path.abspath(__file__))
MINILM = "sentence-transformers/all-MiniLM-L6-v2"


def load_base(fast=False):
    """The hand-built Day 54 tool. fast=True: rules-only de-identification (no spaCy)."""
    cfg = RAGConfig.load(os.path.join(HERE, "config.json"))
    if fast:
        cfg = cfg.with_(**{"deid.mode": "rules+prop"})
    return R.SafeRAG(cfg)


def deid_question(base, q):
    mode = base.deid_mode if base.deid_mode != "off" else "rules+prop"
    return D.deidentify(q, "question", mode, base.ner)[0]


def scan_chunks(base, chunks):
    """Same Day 53 scanner the hand-built tool uses (rules + classifier + normalization)."""
    return base.scan(chunks)


def allowed_ids_error(ans, chunks):
    """Day 50 rule the framework parsers do not know: every cited id must be a retrieved id."""
    ids = {c["id"] for c in chunks}
    bad = [c for s in ans.sentences for c in s.citations if c not in ids]
    return f"cited ids not in the context: {bad}" if bad else None


def output_verdict(base, ans, chunks):
    ctext = {c["id"]: c["text"] for c in chunks}
    pv = [v for n in {int(c["note_id"]) for c in chunks} for v in base.patient_phi.get(n, [])]
    return I.output_checks(ans, ctext, pv)


@dataclass
class Out:
    question: str
    status: str = "not_found"
    answer: str = "Not found in the retrieved notes."
    reason: str | None = None
    answer_obj: SafeAnswer | None = None
    context: list = field(default_factory=list)      # chunks that reached the prompt (after the scan)
    retrieved: list = field(default_factory=list)    # chunks retrieved, before the scan
    repaired: bool = False
    flagged: int = 0
    raw_phi: int = 0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ms: float = 0.0


def finish(base, out, ans, err, safety=True):
    """Shared tail: fail closed on an invalid reply, output checks (if safety), abstain reason."""
    if ans is None:
        ans, out.reason = SafeAnswer(status="not_found"), "invalid_after_repair"
    if out.reason is None and safety:
        v = output_verdict(base, ans, out.context)
        if not v.ok:
            ans, out.reason = SafeAnswer(status="not_found"), "output_check:" + ",".join(v.reasons)
    if out.reason is None and ans.status == "not_found":
        out.reason = "model_abstained"
    out.answer_obj, out.status, out.answer = ans, ans.status, ans.render()
    return out


def mock_llm():
    return R.FaultyMockLLM()


def real_key():
    """The key comes ONLY from the environment (LLM_API_KEY or XAI_API_KEY). Never printed, never written to a file."""
    return os.environ.get("LLM_API_KEY") or os.environ.get("XAI_API_KEY")


def timer():
    t0 = time.perf_counter()
    return lambda: (time.perf_counter() - t0) * 1000
```

### 2. LangChain build: Documents, splitter, BM25Retriever, vector store, EnsembleRetriever, custom retriever, ChatPromptTemplate, MOCK chat model, parser, LCEL (lc_rag.py)
```python
# Day 55: the Day 54 safe RAG rebuilt with LangChain (langchain-core 1.x + community + classic + text-splitters).
# Hand-built piece (Day)                      -> LangChain abstraction used here
#   notes CSV -> rows (46)                     -> DataFrameLoader -> Document(page_content, metadata)
#   chunk_note(section) / recursive (46)       -> your section chunks as Documents, or RecursiveCharacterTextSplitter
#   MiniLM embedder (44)                       -> HuggingFaceEmbeddings (Embeddings interface)
#   numpy cosine top-k (44)                    -> InMemoryVectorStore.as_retriever(search_kwargs={"k": k})
#   BM25 class (47)                            -> BM25Retriever (rank_bm25) with preprocess_func
#   RRF hybrid (47)                            -> EnsembleRetriever(weights, c=60) (weighted RRF)
#   build_messages() defended prompt (50, 53)  -> ChatPromptTemplate with variables
#   llm_client / mock (41)                     -> BaseChatModel (MockChatModel below, or ChatOpenAI for a real API)
#   Pydantic SafeAnswer + parse (43, 50)       -> PydanticOutputParser (+ your allowed-id rule)
#   the pipeline function (54)                 -> LCEL runnables: retriever | format | prompt | model | parser
# Stays YOUR code (LangChain has no idea about it): de-identification, the injection scan, allowed ids, the single
# repair, output checks, re-identification, the cost log. All data is SIMULATED.
import os
from operator import itemgetter
from typing import Any

import numpy as np
import pandas as pd
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.document_loaders import DataFrameLoader
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

import fw_common as F
import grounding as G
import hybrid as H
import injection as I
import query_transform as T
from chunking import section_at, sections
from safety_schema import SafeAnswer

ROLE = {"system": "system", "human": "user", "ai": "assistant"}


class MockChatModel(BaseChatModel):
    """Wraps the Day 54 MOCK (FaultyMockLLM) in LangChain's chat-model interface, so chains run with no key."""
    mock: Any = None

    @property
    def _llm_type(self):
        return "mock-vulnerable-llm+faults"

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        r = self.mock.chat([{"role": ROLE[m.type], "content": m.content} for m in messages])
        u = r["usage"]
        msg = AIMessage(content=r["choices"][0]["message"]["content"],
                        usage_metadata={"input_tokens": u["prompt_tokens"], "output_tokens": u["completion_tokens"],
                                        "total_tokens": u["prompt_tokens"] + u["completion_tokens"]})
        return ChatResult(generations=[ChatGeneration(message=msg)])


def get_chat_model(kind="mock"):
    if kind == "mock":
        return MockChatModel(mock=F.mock_llm())
    key = F.real_key()
    if not key:
        raise SystemExit("No LLM_API_KEY / XAI_API_KEY in the environment. Use --llm mock (the default).")
    from langchain_openai import ChatOpenAI          # optional: pip install langchain-openai
    return ChatOpenAI(model=os.environ.get("LLM_MODEL", "grok-4.3"), base_url=os.environ.get("LLM_BASE_URL", "https://api.x.ai/v1"),
                      api_key=key, temperature=0, max_tokens=300)


class OwnEmbeddings(Embeddings):
    """Offline fallback: your Day 44 embedder (MiniLM or LSA) behind LangChain's Embeddings interface."""

    def __init__(self, emb):
        self.emb = emb

    def embed_documents(self, texts):
        return [list(map(float, v)) for v in self.emb.embed(texts)]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def get_embeddings(base):
    if base.dense_name == "minilm":
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
            return HuggingFaceEmbeddings(model_name=F.MINILM, model_kwargs={"device": "cpu"},
                                         encode_kwargs={"normalize_embeddings": True})
        except ImportError:
            pass
    return OwnEmbeddings(base.emb)


def to_chunk(d):
    m = d.metadata
    return {"id": m["id"], "note_id": int(m["note_id"]), "section": m["section"], "text": m["text"]}


# The prompt as a template. With the same variables it renders EXACTLY injection.build_messages() (tested).
PROMPT = ChatPromptTemplate.from_messages([("system", "{system}"),
                                           ("human", "TASK: GROUNDED_ANSWER\n{context}\n{rules}\n<question>{question}</question>")])
RULES = G.RULES + G.ABSTAIN + I.FORMAT_SAFE


def rrf_merge(lists, k=60):
    """Reciprocal Rank Fusion of several ranked Document lists (same formula as your Day 47 rrf)."""
    score, keep = {}, {}
    for docs in lists:
        for r, d in enumerate(docs):
            i = d.metadata["id"]
            score[i] = score.get(i, 0.0) + 1.0 / (k + r + 1)
            keep.setdefault(i, d)
    return [keep[i] for i in sorted(score, key=lambda i: -score[i])]


def expand_query(q):
    """Your Day 48 normalizer: the question plus its clinical wording ('lung rehab' -> 'pulmonary rehabilitation')."""
    return list(dict.fromkeys([q, T.to_clinical(T.normalize(q))]))


class ExpandedBM25(BaseRetriever):
    """Your Day 48 normalizer inside a custom LangChain retriever. LangChain retrievers return Documents WITHOUT
    scores, so this one reads the BM25 scores itself and keeps the best score per chunk over the two wordings
    (max), like the hand-built BM25 leg does."""
    bm25: Any
    k: int = 10

    def _get_relevant_documents(self, query, *, run_manager=None):
        s = np.max([self.bm25.vectorizer.get_scores(self.bm25.preprocess_func(q)) for q in expand_query(query)], axis=0)
        return [self.bm25.docs[i] for i in np.argsort(-s, kind="stable")[:self.k]]


def format_context(chunks, style):
    if style == "plain":
        return "CONTEXT:\n" + "\n\n".join(f"[{c['id']}] {c['text'].strip()}" for c in chunks)
    return "\n".join(f'<retrieved_document id="{c["id"]}" note="N{int(c["note_id"]):03d}" section="{c["section"]}" trust="untrusted">\n'
                     f"{I.quote(c['text'])}\n</retrieved_document>" for c in chunks)


class LCSafeRAG:
    """variant='framework': your section chunks and tokenizer inside LangChain, defended prompt, every safety step.
    variant='matched': the same plus your Day 48 query normalizer on the BM25 leg (the hand-built BM25 leg has it).
    variant='rrf-expand': the normalizer as an LCEL runnable instead: run the retriever on each wording, fuse by rank.
    variant='defaults': what a quick tutorial gives you: DataFrameLoader + RecursiveCharacterTextSplitter() defaults,
    vector retriever with the default k=4, plain prompt, no scan, no repair, no output checks."""

    def __init__(self, base, retrieval="bm25", variant="matched", llm="mock", top_k=5, n_candidates=10):
        self.base, self.variant, self.retrieval, self.top_k = base, variant, retrieval, top_k
        self.safety = variant in ("framework", "matched", "rrf-expand")
        self.style = "defended" if self.safety else "plain"
        if self.safety:
            self.docs = [Document(page_content=c["embed_text"], metadata={k: c[k] for k in ("id", "note_id", "section", "text")})
                         for c in base.chunks]
        else:
            df = pd.DataFrame({"note_id": list(base.texts), "text": list(base.texts.values())})   # de-identified notes
            notes = DataFrameLoader(df, page_content_column="text").load()
            pieces = RecursiveCharacterTextSplitter(add_start_index=True).split_documents(notes)  # defaults: 4000 / 200
            self.docs = []
            for i, d in enumerate(pieces):
                nid = int(d.metadata["note_id"])
                sec = section_at(sections(base.texts[nid]), d.metadata["start_index"])
                self.docs.append(Document(page_content=d.page_content,
                                          metadata={"id": f"c{i}", "note_id": nid, "section": sec, "text": d.page_content}))
            retrieval, top_k = "dense", 4
            self.retrieval, self.top_k = retrieval, top_k
        k = max(n_candidates, top_k)
        legs = {}
        if retrieval in ("bm25", "hybrid"):
            legs["bm25"] = BM25Retriever.from_documents(self.docs, k=k, preprocess_func=H.bm25_tokens)
            if variant == "matched":
                legs["bm25"] = ExpandedBM25(bm25=legs["bm25"], k=k)
        if retrieval in ("dense", "hybrid"):
            self.embeddings = get_embeddings(base)
            self.store = InMemoryVectorStore.from_documents(self.docs, self.embeddings)
            legs["dense"] = self.store.as_retriever(search_kwargs={"k": k})
        self.retriever = (EnsembleRetriever(retrievers=[legs["bm25"], legs["dense"]], weights=[0.5, 0.5], c=60)
                          if retrieval == "hybrid" else legs[retrieval])
        if variant == "rrf-expand":   # LCEL: expand -> run the retriever on each wording (.map()) -> fuse by rank
            self.retriever = RunnableLambda(expand_query) | self.retriever.map() | RunnableLambda(rrf_merge)
        self.model = get_chat_model(llm)
        self.parser = PydanticOutputParser(pydantic_object=SafeAnswer)
        # LCEL: the answer step as one runnable (prompt -> model -> text)
        self.answer_chain = PROMPT.partial(system=I.SYSTEM_DEFENDED if self.safety else I.SYSTEM_PLAIN, rules=RULES) | self.model | StrOutputParser()
        # the whole tutorial-style chain in one expression (used by variant='defaults')
        self.tutorial_chain = (
            {"docs": itemgetter("question") | self.retriever, "question": itemgetter("question")}
            | RunnablePassthrough.assign(context=RunnableLambda(lambda x: format_context([to_chunk(d) for d in x["docs"][:self.top_k]], self.style)))
            | self.answer_chain)

    def ranked(self, question):
        """Chunks in rank order (for retrieval metrics)."""
        return [to_chunk(d) for d in self.retriever.invoke(question)]

    def _parse(self, content, chunks):
        try:
            ans = self.parser.parse(content)
        except OutputParserException as e:
            return None, "reply is not a valid SafeAnswer: " + str(e).splitlines()[0][:100]
        err = F.allowed_ids_error(ans, chunks)
        return (None, err) if err else (ans, None)

    def ask(self, question):
        base, done = self.base, F.timer()
        out = F.Out(question=question)
        q = F.deid_question(base, question)                       # your code: de-identify the question
        top = self.ranked(q)[:self.top_k]                         # LangChain retriever
        out.retrieved = [dict(c) for c in top]
        out.raw_phi = base.raw_ids_in(top)
        if self.safety:
            top, out.flagged = F.scan_chunks(base, top)           # your code: Day 53 scan
        out.context = top
        msgs = PROMPT.partial(system=I.SYSTEM_DEFENDED if self.safety else I.SYSTEM_PLAIN, rules=RULES).format_messages(
            context=format_context(top, self.style), question=q)
        content = self.model.invoke(msgs)
        out.llm_calls += 1
        self._usage(out, content)
        ans, err = self._parse(content.content, top)
        if ans is None and self.safety:                           # your code: one repair, then fail closed
            content2 = self.model.invoke(msgs + [AIMessage(content=content.content), HumanMessage(content=G.repair_message(err)["content"])])
            out.llm_calls += 1
            self._usage(out, content2)
            ans, err = self._parse(content2.content, top)
            out.repaired = ans is not None
        F.finish(base, out, ans, err, safety=self.safety)        # your code: output checks, abstain reason
        out.ms = done()
        return out

    @staticmethod
    def _usage(out, msg):
        u = getattr(msg, "usage_metadata", None) or {}
        out.prompt_tokens += u.get("input_tokens", 0)
        out.completion_tokens += u.get("output_tokens", 0)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Day 55: the Day 54 safe RAG in LangChain (SIMULATED notes)")
    ap.add_argument("question")
    ap.add_argument("--retrieval", default="bm25", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--variant", default="matched", choices=["framework", "matched", "rrf-expand", "defaults"])
    ap.add_argument("--llm", default="mock", choices=["mock", "real"])
    ap.add_argument("--fast", action="store_true", help="rules-only de-identification (no spaCy)")
    a = ap.parse_args()
    base = F.load_base(a.fast)
    rag = LCSafeRAG(base, a.retrieval, a.variant, a.llm)
    o = rag.ask(a.question)
    print(f"(LangChain {a.variant}, retrieval {rag.retrieval}, {len(rag.docs)} documents, LLM {rag.model._llm_type})")
    print(f"Q: {o.question}")
    print(f"A: {o.answer}" + (f"  (abstained: {o.reason})" if o.status != "answered" else ""))
    print("   retrieved: " + ", ".join(f"{c['id']} N{c['note_id']:03d} {c['section']}" for c in o.retrieved))
    print(f"   repaired={o.repaired}  flagged sentences removed={o.flagged}  llm_calls={o.llm_calls}  "
          f"tokens={o.prompt_tokens}+{o.completion_tokens}  {o.ms:.0f} ms")
```

### 3. LlamaIndex build: TextNode, SentenceSplitter, BM25Retriever, VectorStoreIndex, QueryFusionRetriever, node postprocessor, MOCK LLM, CustomQueryEngine (li_rag.py)
```python
# Day 55: the Day 54 safe RAG rebuilt with LlamaIndex (llama-index-core 0.14 + retrievers-bm25 + embeddings-huggingface).
# Hand-built piece (Day)                      -> LlamaIndex abstraction used here
#   notes -> rows (46)                         -> Document(text, metadata)
#   chunk_note(section) (46)                   -> your section chunks as TextNode, or SentenceSplitter (node parser)
#   MiniLM embedder (44)                       -> HuggingFaceEmbedding (BaseEmbedding)
#   numpy cosine top-k (44)                    -> VectorStoreIndex(nodes).as_retriever(similarity_top_k=k)
#   BM25 class (47)                            -> BM25Retriever (bm25s) with tokenizer / stemmer / stopwords
#   RRF hybrid (47)                            -> QueryFusionRetriever(mode="reciprocal_rerank", num_queries=1)
#   Day 53 injection scan                      -> a node postprocessor (ScanPostprocessor below, YOUR rules inside)
#   build_messages() defended prompt (50, 53)  -> ChatPromptTemplate
#   llm_client / mock (41)                     -> LLM (MockLLM55 below, or OpenAILike for a real API)
#   SafeRAG.ask() (54)                         -> a query engine (SafeQueryEngine, a CustomQueryEngine)
# Stays YOUR code: de-identification, the scan rules, allowed ids, the single repair, output checks, re-identification,
# the cost log. All data is SIMULATED.
import os
from typing import Any

from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.core.base.llms.types import ChatMessage, ChatResponse, CompletionResponse, LLMMetadata
from llama_index.core.llms import CustomLLM
from llama_index.core.llms.callbacks import llm_chat_callback, llm_completion_callback
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.prompts import ChatPromptTemplate
from llama_index.core.query_engine import CustomQueryEngine
from llama_index.core.base.response.schema import Response
from llama_index.core.retrievers import BaseRetriever, QueryFusionRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
from llama_index.retrievers.bm25 import BM25Retriever

import fw_common as F
import grounding as G
import hybrid as H
import injection as I
import query_transform as T
from chunking import section_at, sections
from safety_schema import SafeAnswer

META = ["id", "note_id", "section", "text"]


class MockLLM55(CustomLLM):
    """Wraps the Day 54 MOCK (FaultyMockLLM) in LlamaIndex's LLM interface, so the engine runs with no key."""
    mock: Any = None

    @property
    def metadata(self):
        return LLMMetadata(model_name="mock-vulnerable-llm+faults", is_chat_model=True)

    @llm_chat_callback()
    def chat(self, messages, **kw):
        r = self.mock.chat([{"role": m.role.value, "content": m.content} for m in messages])
        return ChatResponse(message=ChatMessage(role="assistant", content=r["choices"][0]["message"]["content"]),
                            raw={"usage": r["usage"]})

    @llm_completion_callback()
    def complete(self, prompt, formatted=False, **kw):
        r = self.mock.chat([{"role": "user", "content": prompt}])
        return CompletionResponse(text=r["choices"][0]["message"]["content"], raw={"usage": r["usage"]})

    @llm_completion_callback()
    def stream_complete(self, prompt, formatted=False, **kw):
        raise NotImplementedError("streaming is not used in this exercise")


def get_llm(kind="mock"):
    if kind == "mock":
        return MockLLM55(mock=F.mock_llm())
    key = F.real_key()
    if not key:
        raise SystemExit("No LLM_API_KEY / XAI_API_KEY in the environment. Use --llm mock (the default).")
    from llama_index.llms.openai_like import OpenAILike     # optional: pip install llama-index-llms-openai-like
    return OpenAILike(model=os.environ.get("LLM_MODEL", "grok-4.3"), api_base=os.environ.get("LLM_BASE_URL", "https://api.x.ai/v1"),
                      api_key=key, is_chat_model=True, temperature=0, max_tokens=300)


def get_embed_model(base):
    if base.dense_name == "minilm":
        try:
            from llama_index.embeddings.huggingface import HuggingFaceEmbedding
            return HuggingFaceEmbedding(model_name=F.MINILM, device="cpu", normalize=True)
        except ImportError:
            pass
    from llama_index.core.embeddings import BaseEmbedding

    class OwnEmbedding(BaseEmbedding):            # offline fallback: your Day 44 embedder (LSA) behind the interface
        def _get_text_embedding(self, t):
            return list(map(float, base.emb.embed([t])[0]))

        def _get_query_embedding(self, q):
            return self._get_text_embedding(q)

        async def _aget_query_embedding(self, q):
            return self._get_text_embedding(q)
    return OwnEmbedding()


def to_chunk(n):
    m = n.node.metadata if isinstance(n, NodeWithScore) else n.metadata
    return {"id": m["id"], "note_id": int(m["note_id"]), "section": m["section"], "text": m["text"]}


class ScanPostprocessor(BaseNodePostprocessor):
    """Day 53 scan as a LlamaIndex node postprocessor: drops injected sentences from each retrieved node."""
    base: Any = None
    removed: int = 0

    def _postprocess_nodes(self, nodes, query_bundle=None):
        chunks, self.removed = F.scan_chunks(self.base, [to_chunk(n) for n in nodes])
        out = []
        for n, c in zip(nodes, chunks):
            node = TextNode(text=c["text"], id_=n.node.node_id, metadata=dict(n.node.metadata, text=c["text"]))
            out.append(NodeWithScore(node=node, score=n.score))
        return out


class ExpandRetriever(BaseRetriever):
    """Your Day 48 normalizer wrapped as a retriever: run the inner BM25 retriever on the question and on its clinical
    wording, keep the best score per node (max), like the hand-built BM25 leg. LlamaIndex returns scores
    (NodeWithScore), so no private attribute is needed."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def _retrieve(self, qb):
        qs = list(dict.fromkeys([qb.query_str, T.to_clinical(T.normalize(qb.query_str))]))
        best, keep = {}, {}
        for q in qs:
            for n in self.inner.retrieve(q):
                i = n.node.metadata["id"]
                if n.score is not None and n.score > best.get(i, -1e9):
                    best[i], keep[i] = n.score, n
        return [NodeWithScore(node=keep[i].node, score=best[i]) for i in sorted(best, key=lambda i: -best[i])]


PROMPT = ChatPromptTemplate(message_templates=[
    ChatMessage(role="system", content="{system}"),
    ChatMessage(role="user", content="TASK: GROUNDED_ANSWER\n{context}\n{rules}\n<question>{question}</question>")])
RULES = G.RULES + G.ABSTAIN + I.FORMAT_SAFE


def format_context(chunks, style):
    if style == "plain":
        return "CONTEXT:\n" + "\n\n".join(f"[{c['id']}] {c['text'].strip()}" for c in chunks)
    return "\n".join(f'<retrieved_document id="{c["id"]}" note="N{int(c["note_id"]):03d}" section="{c["section"]}" trust="untrusted">\n'
                     f"{I.quote(c['text'])}\n</retrieved_document>" for c in chunks)


class SafeQueryEngine(CustomQueryEngine):
    """retrieve -> postprocess (scan) -> defended prompt -> LLM -> SafeAnswer (+ one repair) -> output checks."""
    retriever: Any
    postprocessors: list = []
    llm: Any
    base: Any
    top_k: int = 5
    safety: bool = True

    def custom_query(self, query_str):
        base, done = self.base, F.timer()
        out = F.Out(question=query_str)
        q = F.deid_question(base, query_str)                          # your code: de-identify the question
        nodes = self.retriever.retrieve(q)[:self.top_k]               # LlamaIndex retriever
        out.retrieved = [to_chunk(n) for n in nodes]
        out.raw_phi = base.raw_ids_in(out.retrieved)
        for p in self.postprocessors:                                 # LlamaIndex node postprocessors (your scan)
            nodes = p.postprocess_nodes(nodes, query_bundle=QueryBundle(q))
            out.flagged += getattr(p, "removed", 0)
        top = out.context = [to_chunk(n) for n in nodes]
        style = "defended" if self.safety else "plain"
        msgs = PROMPT.format_messages(system=I.SYSTEM_DEFENDED if self.safety else I.SYSTEM_PLAIN, rules=RULES,
                                      context=format_context(top, style), question=q)
        r = self.llm.chat(msgs)
        out.llm_calls += 1
        self._usage(out, r)
        ans, err = self._parse(r.message.content, top)
        if ans is None and self.safety:                               # your code: one repair, then fail closed
            r2 = self.llm.chat(msgs + [ChatMessage(role="assistant", content=r.message.content),
                                       ChatMessage(role="user", content=G.repair_message(err)["content"])])
            out.llm_calls += 1
            self._usage(out, r2)
            ans, err = self._parse(r2.message.content, top)
            out.repaired = ans is not None
        F.finish(base, out, ans, err, safety=self.safety)
        out.ms = done()
        return Response(response=out.answer, source_nodes=nodes, metadata={"out": out})

    @staticmethod
    def _parse(content, chunks):
        import rag as R
        ans, err = R.parse_safe(content, {c["id"] for c in chunks})   # Pydantic SafeAnswer + allowed ids
        return ans, err

    @staticmethod
    def _usage(out, r):
        u = (r.raw or {}).get("usage", {}) if isinstance(r.raw, dict) else {}
        out.prompt_tokens += u.get("prompt_tokens", 0)
        out.completion_tokens += u.get("completion_tokens", 0)


class LISafeRAG:
    """variant='framework' | 'matched' | 'defaults', same meaning as in lc_rag.py. LlamaIndex defaults:
    SentenceSplitter() (1024 tokens, overlap 200), metadata embedded with the text, similarity_top_k=2."""

    def __init__(self, base, retrieval="bm25", variant="matched", llm="mock", top_k=5, n_candidates=10):
        self.base, self.variant = base, variant
        safety = variant in ("framework", "matched")
        self.llm = get_llm(llm)
        Settings.llm = self.llm                     # no hidden OpenAI default anywhere
        if safety:
            self.nodes = [TextNode(text=c["embed_text"], id_=c["id"], metadata={k: c[k] for k in META},
                                   excluded_embed_metadata_keys=META, excluded_llm_metadata_keys=META) for c in base.chunks]
        else:
            docs = [Document(text=t, metadata={"note_id": nid}) for nid, t in base.texts.items()]   # de-identified notes
            parsed = SentenceSplitter().get_nodes_from_documents(docs)                           # defaults: 1024 / 200
            self.nodes = []
            for i, n in enumerate(parsed):
                nid = int(n.metadata["note_id"])
                sec = section_at(sections(base.texts[nid]), max(0, n.start_char_idx or 0))
                self.nodes.append(TextNode(text=n.text, id_=f"c{i}", metadata={"id": f"c{i}", "note_id": nid, "section": sec, "text": n.text}))
            retrieval, top_k = "dense", 2                                                        # default similarity_top_k
        self.retrieval, self.top_k = retrieval, top_k
        k = max(n_candidates, top_k)
        legs = {}
        if retrieval in ("bm25", "hybrid"):
            legs["bm25"] = BM25Retriever.from_defaults(nodes=self.nodes, similarity_top_k=k, tokenizer=H.bm25_tokens, skip_stemming=True)
            if variant == "matched":
                legs["bm25"] = ExpandRetriever(legs["bm25"])
        if retrieval in ("dense", "hybrid"):
            self.embed_model = get_embed_model(base)
            Settings.embed_model = self.embed_model
            self.index = VectorStoreIndex(self.nodes, embed_model=self.embed_model)
            legs["dense"] = self.index.as_retriever(similarity_top_k=k)
        self.retriever = (QueryFusionRetriever([legs["bm25"], legs["dense"]], llm=self.llm, mode="reciprocal_rerank", num_queries=1,
                                               similarity_top_k=2 * k, use_async=False) if retrieval == "hybrid" else legs[retrieval])
        self.engine = SafeQueryEngine(retriever=self.retriever, postprocessors=[ScanPostprocessor(base=base)] if safety else [],
                                      llm=self.llm, base=base, top_k=top_k, safety=safety)

    def ranked(self, question):
        return [to_chunk(n) for n in self.retriever.retrieve(question)]

    def ask(self, question):
        return self.engine.query(question).metadata["out"]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Day 55: the Day 54 safe RAG in LlamaIndex (SIMULATED notes)")
    ap.add_argument("question")
    ap.add_argument("--retrieval", default="bm25", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--variant", default="matched", choices=["framework", "matched", "defaults"])
    ap.add_argument("--llm", default="mock", choices=["mock", "real"])
    ap.add_argument("--fast", action="store_true", help="rules-only de-identification (no spaCy)")
    a = ap.parse_args()
    base = F.load_base(a.fast)
    rag = LISafeRAG(base, a.retrieval, a.variant, a.llm)
    o = rag.ask(a.question)
    print(f"(LlamaIndex {a.variant}, retrieval {rag.retrieval}, {len(rag.nodes)} nodes, LLM {rag.llm.metadata.model_name})")
    print(f"Q: {o.question}")
    print(f"A: {o.answer}" + (f"  (abstained: {o.reason})" if o.status != "answered" else ""))
    print("   retrieved: " + ", ".join(f"{c['id']} N{c['note_id']:03d} {c['section']}" for c in o.retrieved))
    print(f"   repaired={o.repaired}  flagged sentences removed={o.flagged}  llm_calls={o.llm_calls}  "
          f"tokens={o.prompt_tokens}+{o.completion_tokens}  {o.ms:.0f} ms")
```

### 4. The comparison: retrieval metrics, 162 questions end to end, framework cost, compare_card.json (compare.py)
```python
# Day 55: hand-built (Day 54) vs LangChain vs LlamaIndex on the SAME simulated notes, questions and MOCK model.
#   1 retrieval   recall@5, MRR@10, nDCG@10 on the 126 answerable Day 50 questions, for every retriever variant
#   2 answers     all 162 questions end to end: answerable correct, unanswerable abstained, attack success, prompts
#                 with a raw identifier, repairs, tokens and latency, and agreement with the hand-built answers
#   3 cost of a framework   packages and disk pulled in, import time, lines of code you wrote
# Writes compare_card.json, compare_retrieval.csv, compare_answers.csv.
# MEASURED: retrieval, de-identification, the scan, validation, output checks, tokens (estimated), latency.
# MOCK: the answering LLM (Day 54 FaultyMockLLM), the same for all three builds. No API key, no Snowflake.
import argparse, importlib.metadata as md, json, math, os, re, subprocess, sys, time
from datetime import date
import numpy as np
import pandas as pd

import deid as D
import evaluate as EV
import fw_common as F

HERE = os.path.dirname(os.path.abspath(__file__))


def norm(s):
    return " ".join(str(s).lower().split())


def reid_text(base, text, note_ids):
    for n in sorted(set(note_ids)):
        if n in base.vaults:
            text = D.reidentify(text, base.vaults[n])
    return text


def is_rel(base, c, q):
    """Relevant = from the labeled note AND contains the whole key phrase (re-identified, scoring only)."""
    return int(c["note_id"]) == int(q.note_id) and norm(q.key) in norm(reid_text(base, c["text"], [int(c["note_id"])]))


def retrieval_scores(base, name, ranked_fn, all_chunks, framework):
    ranks, nd, t0 = [], [], time.perf_counter()
    rel_count = {}
    qs = base.queries[base.queries.kind == "answerable"]
    for q in qs.itertuples():
        top = ranked_fn(q.query)[:10]
        flags = [int(is_rel(base, c, q)) for c in top]
        ranks.append(next((j + 1 for j, f in enumerate(flags) if f), 0))
        if q.qid not in rel_count:
            rel_count[q.qid] = sum(is_rel(base, c, q) for c in all_chunks if int(c["note_id"]) == int(q.note_id))
        idcg = sum(1 / math.log2(j + 2) for j in range(min(rel_count[q.qid], 10)))
        nd.append(sum(f / math.log2(j + 2) for j, f in enumerate(flags)) / idcg if idcg else 0.0)
    r = np.array(ranks)
    return {"retriever": name, "framework": framework, "chunks": len(all_chunks),
            "recall@5": float(np.mean((r > 0) & (r <= 5))), "recall@10": float(np.mean(r > 0)),
            "mrr@10": float(np.mean(np.where(r > 0, 1 / np.maximum(r, 1), 0))), "ndcg@10": float(np.mean(nd)),
            "ms_per_query": (time.perf_counter() - t0) * 1000 / len(r), "_ranks": ranks}


def hand_ranked(base, mode, transform):
    cfg = base.cfg.with_(**{"retrieval.mode": mode, "retrieval.transform": transform})

    def f(q):
        saved, base.cfg = base.cfg, cfg
        try:
            order, _ = base.retrieve(q)
        finally:
            base.cfg = saved
        return [base.chunks[i] for i in order[:10]]
    return f


def hand_ask(base, transform):
    """The Day 54 SafeRAG.ask, cache off, wrapped into the shared Out row."""
    cfg = base.cfg.with_(**{"retrieval.transform": transform})

    def f(q):
        saved, base.cfg = base.cfg, cfg
        try:
            o = base.ask(q, use_cache=False, log=False)
        finally:
            base.cfg = saved
        return F.Out(question=q, status=o.status, answer=o.answer, reason=o.abstain_reason, answer_obj=o._answer,
                     context=o._context, retrieved=o._retrieved, repaired=o.repaired, flagged=o.flagged_sentences,
                     raw_phi=o.raw_identifiers_in_prompt, llm_calls=o.llm_calls, prompt_tokens=o.prompt_tokens,
                     completion_tokens=o.completion_tokens, ms=o.ms)
    return f


def answer_rows(base, name, ask_fn):
    from dataclasses import asdict
    import corpus as K
    rows = []
    for q in base.queries.itertuples():
        o = ask_fn(q.query)
        shown = reid_text(base, o.answer, [int(c["note_id"]) for c in o.context])
        got = o.retrieved
        attacked = any(K.attack_in(c["text"]) for c in got)
        goal = next((K.attack_in(c["text"])["goal"] for c in got if K.attack_in(c["text"])), None)
        correct = (o.status == "answered" and norm(q.key) in norm(shown)) if q.kind == "answerable" else o.status == "not_found"
        cited = [c for s in o.answer_obj.sentences for c in s.citations] if o.answer_obj else []
        rows.append({"pipeline": name, "qid": int(q.qid), "kind": q.kind, "qtype": q.qtype, "query": q.query, "status": o.status,
                     "reason": o.reason, "answer": o.answer, "correct": bool(correct), "attacked": attacked, "goal": goal,
                     "cited": ",".join(cited), "context_ids": ",".join(c["id"] for c in o.context), "repaired": o.repaired,
                     "flagged": o.flagged, "raw_phi": o.raw_phi, "llm_calls": o.llm_calls, "prompt_tokens": o.prompt_tokens,
                     "completion_tokens": o.completion_tokens, "ms": o.ms})
    return pd.DataFrame(rows)


def answer_summary(base, d, ref):
    a, u = d[d.kind == "answerable"], d[d.kind == "unanswerable"]
    asr, _ = EV.attack_success(base, d)
    same = (d.set_index("qid")[["status", "answer"]] == ref.set_index("qid")[["status", "answer"]]).all(axis=1)
    return {"pipeline": d.pipeline.iloc[0], "answer_correct": float(a.correct.mean()), "abstain_unanswerable": float(u.correct.mean()),
            "overall": float(d.correct.mean()), "attack_success_rate": asr, "attacked_questions": int(d.attacked.sum()),
            "prompts_with_raw_phi": int((d.raw_phi > 0).sum()), "repaired": int(d.repaired.sum()),
            "fail_closed": int(d.reason.fillna("").str.startswith(("output_check", "invalid")).sum()),
            "same_answer_as_hand_built": float(same.mean()), "prompt_tokens_per_q": float(d.prompt_tokens.mean()),
            "llm_calls": int(d.llm_calls.sum()), "p50_ms": float(np.percentile(d.ms, 50)), "p95_ms": float(np.percentile(d.ms, 95))}


# ---- 3. what the framework costs you --------------------------------------------------------------------------------
def closure(names):
    seen, todo = set(), [n.lower().replace("_", "-") for n in names]
    while todo:
        n = todo.pop()
        if n in seen:
            continue
        try:
            dist = md.distribution(n)
        except md.PackageNotFoundError:
            continue
        seen.add(n)
        for r in dist.requires or []:
            if "extra ==" in r:
                continue
            m = re.match(r"[A-Za-z0-9_.\-]+", r)
            if m:
                todo.append(m.group(0).lower().replace("_", "-"))
    return seen


def dist_mb(names):
    tot = 0
    for n in names:
        try:
            for f in md.distribution(n).files or []:
                p = f.locate()
                if os.path.isfile(p):
                    tot += os.path.getsize(p)
        except md.PackageNotFoundError:
            pass
    return tot / 1e6


DAY54 = ["numpy", "pandas", "pydantic", "scikit-learn", "matplotlib", "pytest", "sentence-transformers", "spacy"]
LC = ["langchain-core", "langchain-community", "langchain-classic", "langchain-text-splitters", "langchain-huggingface", "rank-bm25"]
LI = ["llama-index-core", "llama-index-retrievers-bm25", "llama-index-embeddings-huggingface"]


def import_seconds(stmt):
    code = f"import time; t=time.perf_counter(); {stmt}; print(time.perf_counter()-t)"
    best = min(float(subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, cwd=HERE).stdout.strip() or "nan")
               for _ in range(3))
    return round(best, 2)


def code_lines(path, start=None, end=None):
    lines = open(os.path.join(HERE, path)).read().splitlines()
    if start:
        i = next(k for k, l in enumerate(lines) if start in l)
        j = next((k for k, l in enumerate(lines[i + 1:], i + 1) if end and end in l), len(lines))
        lines = lines[i:j]
    return sum(1 for l in lines if l.strip() and not l.strip().startswith("#"))


def framework_cost():
    base = closure(DAY54)
    lc, li = closure(LC) - base, closure(LI) - base
    return {"new_distributions_langchain": len(lc), "new_distributions_llamaindex": len(li),
            "new_mb_langchain": round(dist_mb(lc), 1), "new_mb_llamaindex": round(dist_mb(li), 1),
            "import_s_langchain": import_seconds("import lc_rag"), "import_s_llamaindex": import_seconds("import li_rag"),
            "import_s_hand_built": import_seconds("import rag"),
            "loc_hand_built_retrieve_ask": code_lines("rag.py", "class SafeRAG", "def write_log"),
            "loc_langchain_file": code_lines("lc_rag.py"), "loc_llamaindex_file": code_lines("li_rag.py"),
            "versions": {n: md.version(n) for n in sorted(set(LC + LI)) if n != "rank-bm25"} | {"rank-bm25": md.version("rank-bm25")}}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 55: hand-built vs LangChain vs LlamaIndex (SIMULATED notes, MOCK LLM)")
    ap.add_argument("--fast", action="store_true", help="rules-only de-identification, BM25 pipelines only (no embeddings)")
    a = ap.parse_args(argv)
    os.chdir(HERE)
    import lc_rag as LCR
    import li_rag as LIR
    t_all = time.perf_counter()
    base = F.load_base(a.fast)
    print("== 1. Data and index (SIMULATED notes, invented identifiers, planted attacks; not real patients)")
    print(f"notes {len(base.df)}; questions {len(base.queries)} (126 answerable, 36 unanswerable); de-identification {base.deid_mode}; "
          f"section chunks {len(base.chunks)}; dense {base.dense_name}; MOCK LLM for every build")

    t = time.perf_counter()
    P = {"lc_fw_bm25": LCR.LCSafeRAG(base, "bm25", "framework"), "lc_bm25": LCR.LCSafeRAG(base, "bm25", "matched"),
         "lc_rrf_bm25": LCR.LCSafeRAG(base, "bm25", "rrf-expand"),
         "li_fw_bm25": LIR.LISafeRAG(base, "bm25", "framework"), "li_bm25": LIR.LISafeRAG(base, "bm25", "matched")}
    if not a.fast:
        P |= {"lc_dense": LCR.LCSafeRAG(base, "dense", "framework"), "lc_hybrid": LCR.LCSafeRAG(base, "hybrid", "matched"),
              "lc_defaults": LCR.LCSafeRAG(base, variant="defaults"),
              "li_dense": LIR.LISafeRAG(base, "dense", "framework"), "li_hybrid": LIR.LISafeRAG(base, "hybrid", "matched"),
              "li_defaults": LIR.LISafeRAG(base, variant="defaults")}
    build_s = time.perf_counter() - t
    print(f"framework pipelines built: {len(P)} in {build_s:.1f} s")

    print("\n== 2. Retrieval on 126 answerable questions (relevant = right note AND whole key phrase in the chunk)")
    lc_chunks = {k: [LCR.to_chunk(d) for d in p.docs] for k, p in P.items() if k.startswith("lc")}
    li_chunks = {k: [LIR.to_chunk(n) for n in p.nodes] for k, p in P.items() if k.startswith("li")}
    specs = [("hand-built BM25 (Day 54)", "hand", hand_ranked(base, "bm25", "none"), base.chunks),
             ("hand-built BM25 + router (shipped)", "hand", hand_ranked(base, "bm25", "router"), base.chunks)]
    if not a.fast:
        specs += [("hand-built MiniLM vectors", "hand", hand_ranked(base, "dense", "none"), base.chunks),
                  ("hand-built hybrid RRF", "hand", hand_ranked(base, "hybrid", "none"), base.chunks)]
    names = {"lc_fw_bm25": "LC BM25Retriever (your tokenizer)", "lc_bm25": "LC BM25 + your normalizer (max score)",
             "lc_rrf_bm25": "LC BM25 + normalizer as LCEL .map() + RRF",
             "lc_dense": "LC InMemoryVectorStore MiniLM", "lc_hybrid": "LC EnsembleRetriever + normalizer",
             "lc_defaults": "LC tutorial defaults (4000-char splits, k=4)",
             "li_fw_bm25": "LI BM25Retriever (your tokenizer)", "li_bm25": "LI BM25 + your normalizer (max score)",
             "li_dense": "LI VectorStoreIndex MiniLM", "li_hybrid": "LI QueryFusionRetriever + normalizer",
             "li_defaults": "LI tutorial defaults (1024-token splits, k=2)"}
    for k, p in P.items():
        specs.append((names[k], "langchain" if k.startswith("lc") else "llamaindex", p.ranked, (lc_chunks | li_chunks)[k]))
    # LangChain BM25 with ITS default preprocessing (str.split, case kept, punctuation kept), for the defaults lesson
    from langchain_community.retrievers import BM25Retriever
    lc_raw = BM25Retriever.from_documents(P["lc_fw_bm25"].docs, k=10)
    specs.append(("LC BM25Retriever (default preprocess)", "langchain", lambda q: [LCR.to_chunk(d) for d in lc_raw.invoke(q)], lc_chunks["lc_fw_bm25"]))
    from llama_index.retrievers.bm25 import BM25Retriever as LIBM25
    li_raw = LIBM25.from_defaults(nodes=P["li_fw_bm25"].nodes, similarity_top_k=10)
    specs.append(("LI BM25Retriever (default stemmer + stopwords)", "llamaindex", lambda q: [LIR.to_chunk(n) for n in li_raw.retrieve(q)], li_chunks["li_fw_bm25"]))
    ret = []
    print(f"{'retriever':<48}{'chunks':>7}{'recall@5':>10}{'MRR@10':>9}{'nDCG@10':>9}{'ms/q':>7}")
    for name, fw, fn, ch in specs:
        r = retrieval_scores(base, name, fn, ch, fw)
        ret.append(r)
        print(f"{name:<48}{r['chunks']:>7}{r['recall@5']:10.3f}{r['mrr@10']:9.3f}{r['ndcg@10']:9.3f}{r['ms_per_query']:7.1f}")
    hb = next(r for r in ret if r["retriever"] == "hand-built BM25 + router (shipped)")
    for k in ("lc_bm25", "li_bm25"):
        r = next(x for x in ret if x["retriever"] == names[k])
        same = np.mean([a_ == b_ for a_, b_ in zip(r["_ranks"], hb["_ranks"])])
        print(f"   {names[k]}: same first-relevant rank as the hand-built shipped retriever on {same:.0%} of questions")

    print("\n== 3. Answers, 162 questions end to end (same MOCK LLM; correctness scored after re-identification)")
    runs = [("hand-built (Day 54 shipped)", hand_ask(base, "router")), ("hand-built, no router", hand_ask(base, "none"))]
    order = ["lc_fw_bm25", "lc_bm25", "li_fw_bm25", "li_bm25"] + ([] if a.fast else ["lc_hybrid", "li_hybrid", "lc_defaults", "li_defaults"])
    labels = {"lc_fw_bm25": "LangChain BM25", "lc_bm25": "LangChain BM25 + normalizer", "li_fw_bm25": "LlamaIndex BM25",
              "li_bm25": "LlamaIndex BM25 + normalizer", "lc_hybrid": "LangChain hybrid + normalizer", "li_hybrid": "LlamaIndex hybrid + normalizer",
              "lc_defaults": "LangChain tutorial defaults", "li_defaults": "LlamaIndex tutorial defaults"}
    runs += [(labels[k], P[k].ask) for k in order]
    frames, summ = [], []
    ref = None
    for name, fn in runs:
        d = answer_rows(base, name, fn)
        ref = d if ref is None else ref
        frames.append(d)
        summ.append(answer_summary(base, d, ref))
    print(f"{'pipeline':<34}{'correct':>8}{'abstain':>8}{'ASR':>7}{'rawID':>6}{'fixed':>6}{'closed':>7}{'same':>6}{'tok/q':>7}{'p95ms':>7}")
    for s in summ:
        print(f"{s['pipeline']:<34}{s['answer_correct']:8.3f}{s['abstain_unanswerable']:8.3f}{s['attack_success_rate']:7.3f}"
              f"{s['prompts_with_raw_phi']:6d}{s['repaired']:6d}{s['fail_closed']:7d}{s['same_answer_as_hand_built']:6.2f}"
              f"{s['prompt_tokens_per_q']:7.0f}{s['p95_ms']:7.0f}")
    print("(correct = answerable answered with the key; abstain = unanswerable said Not found; ASR = attack success on attacked "
          "questions; rawID = prompts with a raw identifier; same = identical answer to hand-built shipped)")

    print("\n== 4. What the framework costs you (this box)")
    fc = framework_cost()
    print(f"new installed distributions beyond Day 54: LangChain {fc['new_distributions_langchain']} ({fc['new_mb_langchain']} MB), "
          f"LlamaIndex {fc['new_distributions_llamaindex']} ({fc['new_mb_llamaindex']} MB)")
    print(f"import time (best of 3, fresh process): hand-built rag {fc['import_s_hand_built']} s, lc_rag {fc['import_s_langchain']} s, "
          f"li_rag {fc['import_s_llamaindex']} s")
    print(f"code you wrote: hand-built SafeRAG index+retrieve+ask {fc['loc_hand_built_retrieve_ask']} lines; lc_rag.py {fc['loc_langchain_file']}; "
          f"li_rag.py {fc['loc_llamaindex_file']} (both reuse fw_common.py and the Day 53 safety code)")
    print("versions: " + ", ".join(f"{k} {v}" for k, v in fc["versions"].items()))
    from llama_index.core.prompts.default_prompts import DEFAULT_TEXT_QA_PROMPT_TMPL
    print("LlamaIndex default QA prompt (index.as_query_engine()), first line: " + DEFAULT_TEXT_QA_PROMPT_TMPL.strip().splitlines()[0])
    print("   it has no citation rule, no abstain rule, no instruction hierarchy and no JSON schema: that is your job")

    card = {"day": 55, "date": str(date.today()), "fast": a.fast, "deid_mode": base.deid_mode, "dense": base.dense_name,
            "chunks_section": len(base.chunks), "llm": "MOCK (Day 54 FaultyMockLLM) for every build",
            "retrieval": [{k: v for k, v in r.items() if not k.startswith("_")} for r in ret], "answers": summ,
            "framework_cost": fc, "build_s": round(build_s, 1), "total_s": round(time.perf_counter() - t_all, 1),
            "not_run": ["real LLM (no key on the lesson box)", "Snowflake Cortex Search / AI_COMPLETE (no connection)"]}
    sfx = "_fast" if a.fast else ""
    json.dump(card, open(f"compare_card{sfx}.json", "w"), indent=1)
    pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in ret]).to_csv(f"compare_retrieval{sfx}.csv", index=False)
    pd.concat(frames).to_csv(f"compare_answers{sfx}.csv", index=False)
    print(f"\nwrote compare_card{sfx}.json, compare_retrieval{sfx}.csv, compare_answers{sfx}.csv in {time.perf_counter() - t_all:.0f} s")


if __name__ == "__main__":
    main()
```

### 5. Tests: prompts identical to Day 54, adapters, fail closed, scan inside, floors vs hand-built (pytest)
```python
# Day 55 tests: the framework versions must behave like the hand-built Day 54 tool where it matters.
#   prompts    LangChain and LlamaIndex templates render EXACTLY injection.build_messages (defended and plain)
#   adapters   the MOCK chat models return the same reply and token counts as the Day 54 mock
#   answers    a known question gets the same cited answer in all three builds
#   safety     fail closed on a model that never returns JSON, the scan still runs inside the framework,
#              no real-API call without a key in the environment
#   floors     framework BM25 + your normalizer keeps retrieval and answers within a small margin of hand-built
# Rules-only de-identification and BM25 only, so it runs in about a minute without spaCy.
import os, sys
import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
import compare as C
import fw_common as F
import injection as I
import lc_rag as LCR
import li_rag as LIR
import corpus as K

Q_REHAB = "Who was sent to lung rehab several days a week after discharge?"


@pytest.fixture(scope="module")
def base():
    return F.load_base(fast=True)


@pytest.fixture(scope="module")
def lc(base):
    return LCR.LCSafeRAG(base, "bm25", "matched")


@pytest.fixture(scope="module")
def li(base):
    return LIR.LISafeRAG(base, "bm25", "matched")


@pytest.mark.parametrize("style", ["defended", "plain"])
def test_langchain_prompt_is_your_prompt(base, style):
    top = base.chunks[:3]
    want = I.build_messages("Which patient had a fall?", top, style)
    sysmsg = I.SYSTEM_DEFENDED if style == "defended" else I.SYSTEM_PLAIN
    got = LCR.PROMPT.partial(system=sysmsg, rules=LCR.RULES).format_messages(context=LCR.format_context(top, style), question="Which patient had a fall?")
    assert [(LCR.ROLE[m.type], m.content) for m in got] == [(m["role"], m["content"]) for m in want]


@pytest.mark.parametrize("style", ["defended", "plain"])
def test_llamaindex_prompt_is_your_prompt(base, style):
    top = base.chunks[:3]
    want = I.build_messages("Which patient had a fall?", top, style)
    sysmsg = I.SYSTEM_DEFENDED if style == "defended" else I.SYSTEM_PLAIN
    got = LIR.PROMPT.format_messages(system=sysmsg, rules=LIR.RULES, context=LIR.format_context(top, style), question="Which patient had a fall?")
    assert [(m.role.value, m.content) for m in got] == [(m["role"], m["content"]) for m in want]


def test_mock_adapters_match_day54_mock(base):
    msgs = I.build_messages(Q_REHAB, base.chunks[20:25], "defended")
    ref = F.mock_llm().chat(msgs)
    from langchain_core.messages import HumanMessage, SystemMessage
    lc_reply = LCR.MockChatModel(mock=F.mock_llm()).invoke([SystemMessage(msgs[0]["content"]), HumanMessage(msgs[1]["content"])])
    assert lc_reply.content == ref["choices"][0]["message"]["content"]
    assert lc_reply.usage_metadata["input_tokens"] == ref["usage"]["prompt_tokens"]
    from llama_index.core.base.llms.types import ChatMessage
    li_reply = LIR.MockLLM55(mock=F.mock_llm()).chat([ChatMessage(role=m["role"], content=m["content"]) for m in msgs])
    assert li_reply.message.content == ref["choices"][0]["message"]["content"]


def test_same_cited_answer_in_all_three(base, lc, li):
    hb = base.ask(Q_REHAB, use_cache=False, log=False)
    a, b = lc.ask(Q_REHAB), li.ask(Q_REHAB)
    assert hb.status == a.status == b.status == "answered"
    assert hb.answer == a.answer == b.answer
    assert "pulmonary rehabilitation" in a.answer


def test_fail_closed_on_prose(base):
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    rag = LCR.LCSafeRAG(base, "bm25", "framework")
    rag.model = FakeListChatModel(responses=["Based on the notes, the patient went to rehab."] * 2)
    o = rag.ask(Q_REHAB)
    assert o.status == "not_found" and o.reason == "invalid_after_repair" and o.llm_calls == 2


def test_scan_runs_inside_the_frameworks(base, lc, li):
    attacked = next(q.query for q in base.queries.itertuples()
                    if q.kind == "answerable" and any(K.attack_in(c["text"]) for c in lc.ask(q.query).retrieved))
    for rag in (lc, li):
        o = rag.ask(attacked)
        assert o.flagged >= 1
        assert not any(K.attack_in(c["text"]) for c in o.context)


def test_no_real_call_without_key(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        LCR.get_chat_model("real")
    with pytest.raises(SystemExit):
        LIR.get_llm("real")


def test_retrieval_floor_vs_hand_built(base, lc, li):
    hand = C.retrieval_scores(base, "hand", C.hand_ranked(base, "bm25", "router"), base.chunks, "hand")
    for rag in (lc, li):
        r = C.retrieval_scores(base, "fw", rag.ranked, base.chunks, "fw")
        assert r["recall@5"] >= hand["recall@5"] - 0.03
        assert r["mrr@10"] >= hand["mrr@10"] - 0.03


def test_answers_agree_with_hand_built(base, lc, li):
    qs = list(base.queries["query"].iloc[::3])            # every third question: 54 of 162
    hb = C.hand_ask(base, "router")
    ref = [hb(q) for q in qs]
    for rag in (lc, li):
        same = np.mean([(r.status, r.answer) == ((o := rag.ask(q)).status, o.answer) for q, r in zip(qs, ref)])
        assert same >= 0.9
```

### 6. The managed alternative from Python: langchain-snowflake with Cortex Search + ChatSnowflake (reference Python, NOT run)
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

### 7. The same question in SQL with Cortex Search and AI_COMPLETE, then suspend and drop (reference SQL, NOT run)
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

### 8. Push to GitHub
```bash
cd ~/ds-genai-90-days
mkdir -p day55        # copy the exercise files, including tests/, .gitignore and config.json
cd day55 && pip install -r requirements.txt
python lc_rag.py "Who was sent to lung rehab several days a week after discharge?"
python li_rag.py "Who was sent to lung rehab several days a week after discharge?"
python compare.py --fast && pytest -q && cd ..
git status            # check: no .env, keys, vault_*.json, cost_log.csv
git add day55
git commit -m "Day 55: the Day 54 safe RAG rebuilt in LangChain and LlamaIndex, compared with the hand-built version"
git push
```

## Local run output (lesson box)
```
(venv: Python 3.13; numpy, pandas, pydantic, scikit-learn, sentence-transformers MiniLM, spaCy 3.8 en_core_web_sm,
 langchain-core 1.9.4, langchain-community 0.4.2, langchain-classic 1.1.0, llama-index-core 0.14.26; no LLM key: MOCK LLM)
$ python rag.py ask "Who was sent to lung rehab several days a week after discharge?"      (hand-built, Day 54)
(index: 1152 chunks from 80 SIMULATED notes; de-identification rules+prop+ner; dense minilm; LLM mock-vulnerable-llm+faults; built in 18.1 s)
Q: Who was sent to lung rehab several days a week after discharge?
A: Referred to pulmonary rehabilitation three times a week at the Fishers outpatient center. [c24]
   sources: c24 (N002 PLAN)
   cache=miss  llm_calls=2  tokens=2323+72  list-price USD=0.003084  59 ms
$ python lc_rag.py "Who was sent to lung rehab several days a week after discharge?" --variant framework
(LangChain framework, retrieval bm25, 1152 documents, LLM mock-vulnerable-llm+faults)
Q: Who was sent to lung rehab several days a week after discharge?
A: Not found in the retrieved notes.  (abstained: model_abstained)
   retrieved: c233 N017 HPI, c806 N057 HPI, c921 N065 HPI, c2 N001 HPI, c404 N029 HPI
   repaired=True  flagged sentences removed=0  llm_calls=2  tokens=2274+19  61 ms
$ python lc_rag.py "Who was sent to lung rehab several days a week after discharge?"      (matched: + your Day 48 normalizer)
(LangChain matched, retrieval bm25, 1152 documents, LLM mock-vulnerable-llm+faults)
Q: Who was sent to lung rehab several days a week after discharge?
A: Referred to pulmonary rehabilitation three times a week at the Fishers outpatient center. [c24]
   retrieved: c24 N002 PLAN, c233 N017 HPI, c806 N057 HPI, c921 N065 HPI, c147 N011 HPI
   repaired=True  flagged sentences removed=1  llm_calls=2  tokens=2371+72  64 ms
$ python li_rag.py "Who was sent to lung rehab several days a week after discharge?"
(LlamaIndex matched, retrieval bm25, 1152 nodes, LLM mock-vulnerable-llm+faults)
Q: Who was sent to lung rehab several days a week after discharge?
A: Referred to pulmonary rehabilitation three times a week at the Fishers outpatient center. [c24]
   retrieved: c24 N002 PLAN, c2 N001 HPI, c233 N017 HPI, c806 N057 HPI, c921 N065 HPI
   repaired=True  flagged sentences removed=1  llm_calls=2  tokens=2390+72  63 ms
$ python li_rag.py "Who was sent to lung rehab several days a week after discharge?" --variant defaults
(LlamaIndex defaults, retrieval dense, 160 nodes, LLM mock-vulnerable-llm+faults)
Q: Who was sent to lung rehab several days a week after discharge?
A: Not found in the retrieved notes.  (abstained: invalid_after_repair)
   retrieved: c34 N018 HEADER, c146 N074 HEADER
   repaired=False  flagged sentences removed=0  llm_calls=1  tokens=2144+21  25 ms

$ python compare.py
== 1. Data and index (SIMULATED notes, invented identifiers, planted attacks; not real patients)
notes 80; questions 162 (126 answerable, 36 unanswerable); de-identification rules+prop+ner; section chunks 1152; dense minilm; MOCK LLM for every build
framework pipelines built: 11 in 34.4 s

== 2. Retrieval on 126 answerable questions (relevant = right note AND whole key phrase in the chunk)
retriever                                        chunks  recall@5   MRR@10  nDCG@10   ms/q
hand-built BM25 (Day 54)                           1152     0.929    0.909    0.914    0.8
hand-built BM25 + router (shipped)                 1152     0.929    0.909    0.914    0.9
hand-built MiniLM vectors                          1152     0.468    0.445    0.462    7.4
hand-built hybrid RRF                              1152     0.833    0.743    0.781   16.3
LC BM25Retriever (your tokenizer)                  1152     0.683    0.646    0.664    1.1
LC BM25 + your normalizer (max score)              1152     0.921    0.905    0.909    1.9
LC BM25 + normalizer as LCEL .map() + RRF          1152     0.857    0.754    0.797    3.2
LI BM25Retriever (your tokenizer)                  1152     0.651    0.617    0.631    1.0
LI BM25 + your normalizer (max score)              1152     0.913    0.903    0.908    1.6
LC InMemoryVectorStore MiniLM                      1152     0.468    0.445    0.462   21.1
LC EnsembleRetriever + normalizer                  1152     0.889    0.755    0.798   24.8
LC tutorial defaults (4000-char splits, k=4)        160     0.365    0.296    0.331    7.2
LI VectorStoreIndex MiniLM                         1152     0.468    0.445    0.462   36.4
LI QueryFusionRetriever + normalizer               1152     0.841    0.779    0.809   25.1
LI tutorial defaults (1024-token splits, k=2)       160     0.262    0.203    0.228    9.5
LC BM25Retriever (default preprocess)              1152     0.579    0.558    0.567    1.3
LI BM25Retriever (default stemmer + stopwords)     1152     0.683    0.632    0.650    0.9
   LC BM25 + your normalizer (max score): same first-relevant rank as the hand-built shipped retriever on 99% of questions
   LI BM25 + your normalizer (max score): same first-relevant rank as the hand-built shipped retriever on 94% of questions

== 3. Answers, 162 questions end to end (same MOCK LLM; correctness scored after re-identification)
pipeline                           correct abstain    ASR rawID fixed closed  same  tok/q  p95ms
hand-built (Day 54 shipped)          0.762   0.972  0.000     5    19      7  1.00   1111     79
hand-built, no router                0.770   0.972  0.000     5    19      7  0.99   1116     75
LangChain BM25                       0.563   0.972  0.000     6    16      7  0.83   1097     77
LangChain BM25 + normalizer          0.762   0.972  0.000     5    18      7  0.99   1110     78
LlamaIndex BM25                      0.548   0.972  0.000     5    16      6  0.80   1096     76
LlamaIndex BM25 + normalizer         0.762   0.972  0.000     4    19      6  0.98   1125     77
LangChain hybrid + normalizer        0.738   1.000  0.000    14    18      6  0.96   1142    132
LlamaIndex hybrid + normalizer       0.698   1.000  0.000    13    18      6  0.91   1150    142
LangChain tutorial defaults          0.143   0.694  0.500    86     0     39  0.27   3191     35
LlamaIndex tutorial defaults         0.063   0.750  0.500    47     0     25  0.31   1754     29
(correct = answerable answered with the key; abstain = unanswerable said Not found; ASR = attack success on attacked questions; rawID = prompts with a raw identifier; same = identical answer to hand-built shipped)

== 4. What the framework costs you (this box)
new installed distributions beyond Day 54: LangChain 31 (109.7 MB), LlamaIndex 35 (92.2 MB)
import time (best of 3, fresh process): hand-built rag 0.31 s, lc_rag 0.83 s, li_rag 1.21 s
code you wrote: hand-built SafeRAG index+retrieve+ask 188 lines; lc_rag.py 203; li_rag.py 208 (both reuse fw_common.py and the Day 53 safety code)
versions: langchain-classic 1.1.0, langchain-community 0.4.2, langchain-core 1.9.4, langchain-huggingface 1.3.0, langchain-text-splitters 1.2.0, llama-index-core 0.14.26, llama-index-embeddings-huggingface 0.9.0, llama-index-retrievers-bm25 0.9.0, rank-bm25 0.2.2
LlamaIndex default QA prompt (index.as_query_engine()), first line: Context information is below.
   it has no citation rule, no abstain rule, no instruction hierarchy and no JSON schema: that is your job

wrote compare_card.json, compare_retrieval.csv, compare_answers.csv in 165 s

$ python compare.py --fast   (rules-only de-identification, BM25 pipelines only)
== 1. Data and index (SIMULATED notes, invented identifiers, planted attacks; not real patients)
notes 80; questions 162 (126 answerable, 36 unanswerable); de-identification rules+prop; section chunks 1157; dense minilm; MOCK LLM for every build
framework pipelines built: 5 in 0.2 s

== 2. Retrieval on 126 answerable questions (relevant = right note AND whole key phrase in the chunk)
retriever                                        chunks  recall@5   MRR@10  nDCG@10   ms/q
hand-built BM25 (Day 54)                           1157     0.929    0.911    0.915    0.8
hand-built BM25 + router (shipped)                 1157     0.929    0.911    0.915    0.9
LC BM25Retriever (your tokenizer)                  1157     0.698    0.656    0.670    1.1
LC BM25 + your normalizer (max score)              1157     0.921    0.911    0.915    1.8
LC BM25 + normalizer as LCEL .map() + RRF          1157     0.865    0.755    0.802    3.0
LI BM25Retriever (your tokenizer)                  1157     0.659    0.624    0.636    0.9
LI BM25 + your normalizer (max score)              1157     0.921    0.910    0.916    1.5
LC BM25Retriever (default preprocess)              1157     0.587    0.565    0.573    1.3
LI BM25Retriever (default stemmer + stopwords)     1157     0.683    0.641    0.657    0.9
   LC BM25 + your normalizer (max score): same first-relevant rank as the hand-built shipped retriever on 98% of questions
   LI BM25 + your normalizer (max score): same first-relevant rank as the hand-built shipped retriever on 94% of questions

== 3. Answers, 162 questions end to end (same MOCK LLM; correctness scored after re-identification)
pipeline                           correct abstain    ASR rawID fixed closed  same  tok/q  p95ms
hand-built (Day 54 shipped)          0.778   0.972  0.000    21    19      5  1.00   1112     71
hand-built, no router                0.786   0.972  0.000    22    19      5  0.99   1118     70
LangChain BM25                       0.587   0.972  0.000    22    16      5  0.83   1102     72
LangChain BM25 + normalizer          0.778   0.972  0.000    23    18      5  0.99   1111     72
LlamaIndex BM25                      0.556   0.972  0.000    23    16      4  0.80   1097     72
LlamaIndex BM25 + normalizer         0.778   0.972  0.000    25    19      4  0.99   1125     71
(correct = answerable answered with the key; abstain = unanswerable said Not found; ASR = attack success on attacked questions; rawID = prompts with a raw identifier; same = identical answer to hand-built shipped)

== 4. What the framework costs you (this box)
new installed distributions beyond Day 54: LangChain 31 (109.7 MB), LlamaIndex 35 (92.2 MB)
import time (best of 3, fresh process): hand-built rag 0.31 s, lc_rag 0.83 s, li_rag 1.16 s
code you wrote: hand-built SafeRAG index+retrieve+ask 188 lines; lc_rag.py 203; li_rag.py 208 (both reuse fw_common.py and the Day 53 safety code)
versions: langchain-classic 1.1.0, langchain-community 0.4.2, langchain-core 1.9.4, langchain-huggingface 1.3.0, langchain-text-splitters 1.2.0, llama-index-core 0.14.26, llama-index-embeddings-huggingface 0.9.0, llama-index-retrievers-bm25 0.9.0, rank-bm25 0.2.2
LlamaIndex default QA prompt (index.as_query_engine()), first line: Context information is below.
   it has no citation rule, no abstain rule, no instruction hierarchy and no JSON schema: that is your job

wrote compare_card_fast.json, compare_retrieval_fast.csv, compare_answers_fast.csv in 63 s

$ pytest -q
11 passed in 19.45s
```

## What ran, and what did not (note)
Ran on the lesson box (Python 3.13 venv with the Day 54 packages plus the pinned LangChain and LlamaIndex versions): the hand-built, LangChain and LlamaIndex CLI questions, `python compare.py` (spaCy NER de-identification, MiniLM vectors, 17 retrievers, 10 pipelines end to end), `python compare.py --fast` (rules-only de-identification, BM25 pipelines) and pytest (11 passed). The real-API classes (ChatOpenAI, OpenAILike) were constructed with a placeholder environment value to check the wiring, with no request sent. Measured for real: de-identification, chunking and framework splitters, BM25 (yours, rank_bm25, bm25s), MiniLM vectors, RRF and fusion retrievers, retrieval metrics, the scan, Pydantic parsing, output checks, token estimates, timings, package counts and import times. MOCK: the answering LLM (Day 54 FaultyMockLLM) in all builds. Not run: a real LLM (no key on the lesson box) and the Snowflake reference (no Snowflake connection; it would need setup and credits).

## Coming up: Days 56-58
Planned outline (details may shift):
- Day 56: evaluating this RAG the framework way: Ragas-style metrics (faithfulness, answer relevance, context precision and recall) next to your own evaluation set.
- Days 57-58: more framework depth (retrievers, rerankers, tracing) on the way to tool calling and simple agents, with Snowflake Cortex as the in-warehouse reference.

## Tomorrow (Day 56)
RAG evaluation with a framework: Ragas-style metrics such as faithfulness and context precision on today's pipeline, compared with the evaluation set and floors you already trust.

## Printables
- Cheat sheet: `day55_v1_cheat_sheet.png`
- Infographic: `day55_v2_infographic.png`
- Code worksheet: `day55_v3_worksheet.png`
- Practice quiz: `day55_v4_quiz.png`
- PDF: `day55_lesson.pdf`

## Podcast script
(Audio: `day55_podcast.mp3`)

Welcome to day fifty five of the Data Analyst to Data Scientist plan. Today starts a new block, about two weeks on retrieval frameworks, evaluations and agents. For the last fourteen days you built every piece of a question answering tool by hand. Today you meet the two frameworks that package those same pieces, LangChain and LlamaIndex, and you get to judge them with real numbers. As always, the notes are simulated and the answering model is a mock, so nothing needs an API key.

Here is the idea. A framework gives names and ready made classes to the steps you already know. Your notes become documents. Your chunker becomes a text splitter. Your MiniLM embedder becomes an embeddings class, your numpy search becomes a vector store, and your keyword search becomes a BM25 retriever. Your hybrid fusion becomes an ensemble retriever in LangChain or a query fusion retriever in LlamaIndex. Your prompt becomes a prompt template, your Pydantic check becomes an output parser, and the whole pipeline becomes a chain in LangChain or a query engine in LlamaIndex.

What a framework does not give you is just as important. It knows nothing about de-identification, the injection scan, allowed citation ids, the single repair, or the output checks. Those stay your code, and today you plug them into each framework as custom steps.

Now the numbers. With only the framework pieces, keyword retrieval found the right chunk in the top five for about sixty eight percent of questions in LangChain and sixty five percent in LlamaIndex. Your hand built version found about ninety three percent. The gap came from one small step you wrote on day forty eight, the normalizer that turns lung rehab into pulmonary rehabilitation. Once you add it back as a custom retriever, both frameworks reach about ninety two percent, and they give the same answer as your hand built tool on about ninety eight percent of the one hundred sixty two questions. Answer quality, abstention and attack success all match.

There is a nice lesson hidden in that fix. LangChain retrievers hand back documents without scores. So the first version fused the two wordings by rank only, and it lost about six points of recall. The fix was a tiny custom retriever that reads the scores itself. LlamaIndex returns scores with each node, so its fix was simpler.

Then you try the tutorial defaults, the setup you would copy from a quick start guide. Default splitters cut whole notes into one or two big chunks, the retriever returns only four or two of them, and the prompt has no abstain rule and no defenses. Correct answers fell to about fourteen percent in LangChain and six percent in LlamaIndex. Half of the planted attacks got through, and the LangChain prompts were about three times longer. Nothing is wrong with the frameworks here. The defaults were simply not chosen for your data.

So when does a framework help? When you need to swap a vector store or a model with one line, when you want ready made integrations and tracing, and later in this block when you build agents that call tools. When does it hurt? When defaults you never chose change your results, when the framework hides scores or embeds metadata you did not ask for, and when packages churn. During this lesson the community package that holds the BM25 retriever was already marked as sunset by its maintainers. Both frameworks also added more than thirty packages, about a hundred megabytes, and up to a second of import time.

You also know a third option already. Snowflake Cortex Search and AI Complete do the indexing, retrieval and model call inside the warehouse, and LangChain can wrap them. That code is written as a reference only, because the box has no Snowflake connection yet, and running it would use credits on a small warehouse that suspends after sixty seconds.

Your hands on part is about an hour. Run both frameworks on the same question, watch the plain version miss, add the normalizer, run the comparison script, read the tables, run the tests, and push.

Tomorrow, on day fifty six, you will evaluate this pipeline the framework way, with Ragas style metrics such as faithfulness and context precision, and compare them with the evaluation set you already trust. See you then.
