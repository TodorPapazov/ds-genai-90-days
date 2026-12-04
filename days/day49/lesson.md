# Day 49: End-to-end retrieval pipeline and eval harness: one Pydantic-validated config for chunking, metadata filter, hybrid BM25 + dense with RRF, query transformation and reranking; recall@k, MRR, nDCG@10, latency and LLM cost; ablations, failure analysis, a pipeline card and pytest regression thresholds on simulated discharge summaries

## Concept
Week 7 built retrieval one part at a time: structured output with Pydantic (Day 43), embeddings (44), vector search with a metadata filter (45), section-aware chunking (46), hybrid BM25 + dense with Reciprocal Rank Fusion and reranking (47) and query transformation (48). Today they become one pipeline driven by one config: a Pydantic model with every switch (chunking, dx filter, BM25 and dense legs, rewrite / multi-query / HyDE / router, reranker). extra='forbid' and validators make a bad config (a typo, a rerank pool smaller than top_k, no retrieval leg) fail at load time. The metadata filter is itself a structured LLM answer, {"dx": ..., "section": ...}, validated by Pydantic; invalid output fails open (no filter) and is counted. One eval harness scores any config: recall@k, MRR@10, nDCG@10 (credit for every relevant chunk near the top, discounted by 1 / log2(rank + 1)), p50 / p95 latency measured one query at a time, LLM calls, tokens and USD per 1,000 queries. Then: a build-up ladder (add one Day at a time), ablations (turn ONE part off from the full pipeline), a failure table of the worst queries with a reason each, a written selection rule, a pipeline card (JSON validated by Pydantic) and frozen regression floors that pytest enforces. Lesson-box run (80 simulated notes, 1144 chunks, 126 labeled queries; local MiniLM + cross-encoder; a deterministic MOCK LLM): nDCG@10 rose from 0.44 (dense only, fixed chunks) to 0.65 (hybrid), 0.76 (+ rerank) and 0.80 (+ multi-query). In the full pipeline, removing BM25 or section chunks cost 0.06, while removing the filter, the reranker or the dense leg changed nDCG by under 0.01: the parts overlap. The reranker read the user's raw words and pushed 15 of the 28 worst queries down; letting it read the LLM rewrite gave the best run (0.84) but needs 3 calls and p95 369 ms. The rule (p95 <= 250 ms, <= 2 calls, then the cheapest within 0.01 nDCG of the best) shipped full-router: recall@5 0.79, MRR 0.78, nDCG@10 0.79, p95 218 ms, 1.64 LLM calls. pytest: 15 passed. Caveats: the mock's glossary was written while looking at these queries (transform gains are optimistic), and the floors were set on the same queries (no held-out set). No real LLM and no Snowflake query was run. Next: Day 50, grounded answers with citations over the retrieved chunks.

## The pipeline, part by part
| Part (Day) | Config switch | What it does | nDCG@10 change when turned off | LLM calls |
| --- | --- | --- | --- | --- |
| Structured dx filter (43, 45) | `filter.enabled`, `filter.fields` | LLM returns JSON `{dx, section}`, Pydantic validates it, chunks of other diagnoses are pre-filtered | +0.00 | 1 |
| Section-aware chunks (46) | `chunking.strategy` | chunks never cross a clinical header; `[SECTION]` prefix | -0.06 (fixed 500 chars instead) | 0 |
| BM25 keyword leg (47) | `retrieval.bm25` | exact words, numbers and rare terms | -0.06 | 0 |
| Dense MiniLM leg (44, 47) | `retrieval.dense` | meaning, paraphrases | +0.00 | 0 |
| Query transform (48) | `transform.mode` | multi-query (3 variants, RRF over 8 lists), or rewrite, HyDE, router | -0.02 | 1 |
| Cross-encoder rerank (47) | `rerank.mode`, `rerank.query` | rereads the top 20 with the query | +0.01 | 0 (1 if it reads the rewrite) |

## Metrics in the harness
- **recall@k**: share of queries with at least one relevant chunk in the top k.
- **MRR@10**: mean of 1 / rank of the first relevant chunk (0 if none in the top 10).
- **nDCG@10**: DCG = sum of rel_i / log2(i + 1) over the top 10, divided by the best possible DCG for that query. Unlike MRR it counts every relevant chunk, and unlike recall it cares about position.
- **p50 / p95 ms**: local retrieval time per query, measured one query at a time (embed, BM25, fusion, filter, rerank). The LLM step is reported separately as calls, tokens and USD.
- A chunk is relevant when it comes from the labeled note AND contains the whole key phrase (Day 46 rule).

## Key numbers
- **Data:** 80 SIMULATED discharge summaries (Day 46 generator): 1144 section-aware chunks or 757 fixed 500-char chunks; 126 labeled queries (Day 48 set): 42 paraphrases, 42 keyword, 42 shorthand
- **Build-up ladder, recall@5 / nDCG@10:** 1 dense only, fixed 500 chars (Days 44-45): 0.48 / 0.44; 2 + section-aware chunks (Day 46): 0.52 / 0.50; 3 + BM25 hybrid, RRF (Day 47): 0.67 / 0.65; 4 + rerank the top 20 (Day 47): 0.77 / 0.76; 5 + multi-query (Day 48): 0.79 / 0.80; 6 + dx filter, structured output (Days 43, 45): 0.78 / 0.79
- **Ablations from the full pipeline (nDCG@10 change):** - dx filter +0.00; - rerank +0.01; - query transform -0.02; - BM25 (dense only) -0.06; - dense (BM25 only) +0.00; - section chunks (fixed 500) -0.06; swap: router instead of multi -0.00; swap: HyDE instead of multi -0.01; swap: rewrite instead of multi -0.00; add: section filter too +0.01; swap: reranker reads the rewrite +0.05; CI config: numpy LSA + lexical rerank -0.05
- **Shipped config:** full-router (filter + router + hybrid + cross-encoder): recall@1 0.76, recall@5 0.79, recall@10 0.83, MRR 0.78, nDCG@10 0.79, p50 122 ms, p95 218 ms, 1.64 LLM calls, $0.325 per 1,000 queries (MOCK token estimates, grok-4.3 list price)
- **Best quality, not shipped:** reranker reads the LLM rewrite: recall@5 0.84, MRR 0.84, nDCG@10 0.84, but 3 LLM calls and p95 369 ms (budget 250)
- **Latency:** p95 ms: hybrid without rerank 6, + cross-encoder on 20 candidates 198, full pipeline 358, shipped router 218, numpy CI config 2.6 (local CPU only; real LLM latency not measured)
- **Structured dx filter:** mock gave a dx for 55 of 126 queries (0.44), 0.98 correct; the one wrong dx (q34) removed the right note
- **Failure analysis (full pipeline):** 28 queries ranked worse than 5 or missed: reranker pushed it down 15; other patients' chunks ranked higher 10; right note, wrong chunk ranked first 2; filter picked afib, note is stroke 1
- **Regression floors (pytest):** full-router: recall@5 >= 0.76, MRR >= 0.74, nDCG@10 >= 0.75, calls <= 1.65, p95 <= 653 ms; ci-numpy: recall@5 >= 0.72, MRR >= 0.69, nDCG@10 >= 0.71; 15 tests passed
- **Snowflake estimate (not run):** embedding 1144 chunks (about 88,743 tokens) about 0.0027 AI credits; serving about 3.9 MB about 0.024 AI credits per month while resumed; LLM steps about 0.0040 AI credits; plus X-Small warehouse time (AUTO_SUSPEND = 60)

## Failure table (full pipeline, worst 12)

| qid | type | query | rank | rank before rerank | reason |
| --- | --- | --- | --- | --- | --- |
| 8 | semantic | long acting insulin dose at night for the patient admitted with ketoacidosis | 0 | 0 | right note, wrong chunk ranked first |
| 10 | semantic | stroke patient who had trouble getting words out | 0 | 2 | reranker pushed it down |
| 11 | semantic | When can the stroke patient move from thickened drinks to regular liquids? | 0 | 3 | reranker pushed it down |
| 12 | semantic | Which atrial fibrillation patient had aspirin discontinued when the blood thinner was started? | 0 | 3 | reranker pushed it down |
| 16 | semantic | steroid burst length for the emphysema exacerbation | 0 | 0 | right note, wrong chunk ranked first |
| 18 | semantic | pneumonia with fluid around the lung on imaging | 0 | 20 | other patients' chunks ranked higher |
| 25 | semantic | bone thinning treated with a bisphosphonate | 0 | 2 | reranker pushed it down |
| 26 | semantic | fall prevention changes to the house | 0 | 19 | other patients' chunks ranked higher |
| 28 | semantic | noninvasive ventilation for CO2 retention, how long | 0 | 1 | reranker pushed it down |
| 33 | semantic | dual antiplatelet therapy duration after the minor stroke | 0 | 0 | other patients' chunks ranked higher |
| 34 | semantic | wearable monitor to search for an irregular heartbeat as a stroke cause | 0 | 0 | filter picked afib, note is stroke |
| 37 | semantic | salt restriction target for the heart failure patient | 0 | 13 | other patients' chunks ranked higher |

## Why it matters for healthcare data science jobs
Teams that ship search or RAG over clinical text are judged on whether they can show the system works and keeps working. That means a config you can review, an evaluation you can rerun, ablations that justify every component and its cost, a failure analysis that explains misses, a model or pipeline card, and automated regression tests. Interviewers often ask 'how did you evaluate your retrieval?' and 'how would you know if a change made it worse?'. Today you built each piece and ran it. After you run it yourself, you can honestly say you built and evaluated an end-to-end retrieval pipeline with ablations, nDCG / MRR / recall@k, latency and LLM cost tracking, a Pydantic-validated config and pytest regression gates on clinical-style practice data. It is a learning project on simulated data with a mock LLM, not production experience.

## Docs checked
- Pydantic v2 models, `ConfigDict(extra='forbid')`, `field_validator`, `model_validator`, `model_validate_json` (pydantic 2.14.3 on the lesson box): https://docs.pydantic.dev/latest/concepts/models/
- nDCG: Jarvelin and Kekalainen, Cumulated gain-based evaluation of IR techniques, ACM TOIS 2002 (binary relevance here).
- Reciprocal Rank Fusion: Cormack, Clarke and Buettcher, SIGIR 2009 (k = 60).
- Snowflake Cortex Search query syntax and costs: checked for Day 47 (Dec 2, 2026): https://docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-search/query-cortex-search-service
- Snowflake Service Consumption Table, effective Nov 20, 2026 (AI_COMPLETE llama3.1-8b 0.132 AI credits per 1M tokens; arctic-embed-m-v1.5 0.03; Cortex Search serving 6.3 per GB-month): https://www.snowflake.com/legal-files/CreditConsumptionTable.pdf
- xAI price in llm_client.py (grok-4.3, $1.25 / $2.50 per 1M tokens) was checked Nov 24, 2026 on Day 41; override with LLM_PRICE_IN_PER_M / LLM_PRICE_OUT_PER_M.
- Versions on the lesson box: numpy 2.5.5, pandas 3.0.6, pydantic 2.14.3, matplotlib 3.11.2, sentence-transformers 6.3.0, torch 2.15.0 (CPU), pytest 9.2.0, Python 3.13.
- Uncertain: credit rates and model lists change, check the consumption table before running. Token counts are estimates (4 characters per token) from mock answers. CPU latency varies run to run on a shared machine.

## Hands-on (60-90 min)
- [ ] pip install -r requirements.txt in conda env ds90 (adds pydantic). Copy the Day 49 exercise files, including tests/, .gitignore and regression_thresholds.json, into day49/. Optional: pip install sentence-transformers.
- [ ] python queries_gen.py. Read pipeline_config.py (snippet 1). In Python, build a PipelineConfig with rerank={'mode': 'lexical', 'candidates': 5} and read the error.
- [ ] Read pipeline.py (snippet 2): plan() runs the LLM steps (filter, transform), search() is timed (BM25 + dense, RRF, pre-filter, rerank). Where is the dx filter applied?
- [ ] python day49_pipeline_eval.py --dense lsa --reranker lexical (numpy only, seconds). With a weak dense leg, which component matters most?
- [ ] Full run: python day49_pipeline_eval.py (about 6 minutes on CPU). Section 4: write down nDCG@10 for each ladder step.
- [ ] Section 5 ablations: which part, turned off, costs the most? Which costs nothing? Why can both be true at once?
- [ ] Section 6 by query type: where does the shipped config still fail most?
- [ ] Section 7: p95 with and without the cross-encoder, and USD per 1,000 queries for the full pipeline vs the router.
- [ ] Section 8: open failure_analysis.csv. What is the most common reason? Pick one query and write the fix you would try.
- [ ] Section 9: which config shipped, and which rule picked it? Open pipeline_card.json and read the caveats and known failures.
- [ ] pytest -q (15 passed). Then set rrf_k to 1 for ci-numpy in regression_thresholds.json, rerun pytest, watch what happens, and revert.
- [ ] Your turn: add an ABLATE row 'router + reranker reads the rewrite'. Does it beat the shipped config within the budget?
- [ ] Optional: put a key in LLM_API_KEY (shell only) and run --llm real. Optional, Snowsight: snowflake_cortex_search_eval_note.md on DS90_XS (X-Small, auto-suspend 60).
- [ ] Fill in 'My results' in day49/README.md, check git status (no results_*.csv, no llm_cache_*.json, no keys), then commit and push (snippet 8).

## Code
Exercise files: `exercise/pipeline_config.py`, `exercise/pipeline.py`, `exercise/eval_harness.py`, `exercise/day49_pipeline_eval.py`, `exercise/tests/test_pipeline.py`, `exercise/regression_thresholds.json`, `exercise/pipeline_card.json`, `exercise/failure_analysis.csv`, `exercise/eval_card.json`, `exercise/queries_gen.py`, `exercise/query_transform.py`, `exercise/llm_client.py`, `exercise/hybrid.py`, `exercise/notes_gen.py`, `exercise/chunking.py`, `exercise/retrieval_eval.py`, `exercise/embedders.py`, `exercise/discharge_notes.csv`, `exercise/day49_queries.csv`, `exercise/pytest.ini`, `exercise/requirements.txt`, `exercise/snowflake_cortex_search_eval_note.md`, `exercise/.gitignore`, `exercise/run_output.txt`, `exercise/README.md`. The Day 41-48 generator, chunker, relevance rule, embedders, BM25, RRF, rerankers, LLM client and query transforms are reused unchanged and included in the exercise folder and the zip.

### 1. The config, the structured filter, the thresholds and the pipeline card as Pydantic models (pipeline_config.py)
```python
# Day 49: the pipeline CONFIG and CARD as Pydantic models (the Day 43 idea: a schema you can validate, not a loose dict).
#   PipelineConfig   every switch of the retrieval pipeline: chunking, metadata filter, BM25 / dense legs, query transform, rerank
#   QueryFilter      the STRUCTURED OUTPUT the LLM returns for the metadata filter ({"dx": "stroke", "section": null})
#   Thresholds       regression floors that pytest enforces, so retrieval quality cannot silently drop
#   PipelineCard     config + data + metrics + thresholds + caveats in one JSON file, validated before it is written
# A bad config fails LOUDLY at load time (wrong name, rerank pool smaller than top_k, no retrieval leg) instead of
# quietly producing worse results three steps later.
from datetime import date
from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DX = Literal["heart_failure", "copd", "pneumonia", "sepsis_uti", "dka", "stroke", "afib", "hip_fracture"]
SECTION = Literal["CC", "HPI", "PMH", "COURSE", "EXAM", "RESULTS", "ASSESSMENT", "PLAN", "MEDICATIONS", "ALLERGIES", "FOLLOW_UP"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a typo like "rerank_k" is an error, not a silently ignored key


class Chunking(Strict):
    strategy: Literal["section", "fixed"] = "section"   # Day 46: section-aware vs fixed-size characters
    max_chars: int = Field(800, ge=100, le=4000)
    overlap: int = Field(0, ge=0)
    header_prefix: bool = True                          # "[MEDICATIONS] ..." in front of the embedded text

    @model_validator(mode="after")
    def overlap_smaller_than_size(self):
        if self.overlap >= self.max_chars:
            raise ValueError("overlap must be smaller than max_chars")
        return self


class Filter(Strict):
    enabled: bool = False
    fields: list[Literal["dx", "section"]] = ["dx"]     # which fields of the LLM's QueryFilter become a PRE-filter


class Retrieval(Strict):
    bm25: bool = True
    dense: bool = True
    dense_model: Literal["minilm", "lsa"] = "minilm"    # lsa = numpy fallback (TF-IDF + SVD), not a neural model
    rrf_k: int = Field(60, ge=1)

    @model_validator(mode="after")
    def at_least_one_leg(self):
        if not (self.bm25 or self.dense):
            raise ValueError("turn on at least one retrieval leg (bm25 or dense)")
        return self


class Transform(Strict):
    mode: Literal["none", "rewrite", "multi", "hyde", "router"] = "none"   # Day 48
    n_variants: int = Field(3, ge=1, le=3)


class Rerank(Strict):
    mode: Literal["none", "cross-encoder", "lexical"] = "none"             # Day 47; lexical = numpy MOCK reranker
    candidates: int = Field(20, ge=1, le=200)
    query: Literal["original", "rewritten"] = "original"                  # which text the reranker reads


class PipelineConfig(Strict):
    name: str = Field(pattern=r"^[a-z0-9_+\-]+$", max_length=40)
    chunking: Chunking = Chunking()
    filter: Filter = Filter()
    retrieval: Retrieval = Retrieval()
    transform: Transform = Transform()
    rerank: Rerank = Rerank()
    top_k: int = Field(10, ge=1, le=50)

    @model_validator(mode="after")
    def rerank_pool_covers_top_k(self):
        if self.rerank.mode != "none" and self.rerank.candidates < self.top_k:
            raise ValueError(f"rerank.candidates ({self.rerank.candidates}) must be >= top_k ({self.top_k})")
        return self

    def llm_tasks(self):
        """LLM tasks this config can call per query (the router decides per query between rewrite and hyde)."""
        t = {"none": [], "rewrite": ["rewrite"], "multi": ["multi"], "hyde": ["hyde"], "router": ["router"]}[self.transform.mode]
        return (["filter"] if self.filter.enabled else []) + t


class QueryFilter(Strict):
    """What the LLM must return for the metadata filter. null = do not filter on that field."""
    model_config = ConfigDict(extra="ignore")         # a chatty model may add keys; we keep only the two we know
    dx: Optional[DX] = None
    section: Optional[SECTION] = None

    @field_validator("dx", mode="before")
    @classmethod
    def tidy_dx(cls, v):  # "Heart Failure" -> "heart_failure"; "", "none", "null" -> None
        if v is None or (isinstance(v, str) and v.strip().lower() in ("", "none", "null", "unknown")):
            return None
        return v.strip().lower().replace(" ", "_").replace("-", "_") if isinstance(v, str) else v

    @field_validator("section", mode="before")
    @classmethod
    def tidy_section(cls, v):  # "follow up" -> "FOLLOW_UP"
        if v is None or (isinstance(v, str) and v.strip().lower() in ("", "none", "null", "unknown")):
            return None
        return v.strip().upper().replace(" ", "_").replace("-", "_") if isinstance(v, str) else v


class Thresholds(Strict):
    """Floors for one config. pytest fails if a rerun drops below any of them."""
    config: str
    min_recall_at_5: float = Field(ge=0, le=1)
    min_mrr_at_10: float = Field(ge=0, le=1)
    min_ndcg_at_10: float = Field(ge=0, le=1)
    max_llm_calls_per_query: float = Field(ge=0)
    max_p95_ms: float = Field(gt=0)
    frozen_on: date
    margin: float = Field(ge=0, le=0.2)               # how far below the measured value each floor sits


class Metrics(Strict):
    queries: int
    recall_at_1: float
    recall_at_5: float
    recall_at_10: float
    mrr_at_10: float
    ndcg_at_10: float
    p50_ms: float
    p95_ms: float
    llm_calls_per_query: float
    usd_per_1k_queries: float


class PipelineCard(Strict):
    card_version: Literal["1.0"] = "1.0"
    created: date
    purpose: str
    config: PipelineConfig
    data: dict
    models: dict
    metrics: Metrics
    metrics_by_type: dict[str, dict[str, float]]
    thresholds: Thresholds
    known_failures: list[str]
    caveats: list[str]
    not_run: list[str]
```

### 2. One configurable pipeline: structured dx filter, query transform, BM25 + dense, RRF, pre-filter, rerank (pipeline.py)
```python
# Day 49: ONE configurable retrieval pipeline built from the Day 43-48 parts. numpy + pandas + pydantic;
# MiniLM and the cross-encoder only if sentence-transformers is installed (numpy fallbacks otherwise).
#   query -> [LLM: structured filter (Day 43 + 45)] -> [LLM: rewrite / multi-query / HyDE / router (Day 48)]
#         -> BM25 + dense over section-aware chunks (Days 44, 46, 47) -> RRF -> metadata pre-filter
#         -> rerank the top N (Day 47) -> top_k chunks
# Every switch lives in a PipelineConfig (pipeline_config.py), so an ablation is just a different config.
import json, re, time
import numpy as np
import embedders as E
import hybrid as H
import query_transform as T
from chunking import chunk_note
from pipeline_config import PipelineConfig, QueryFilter
from pydantic import ValidationError

# ---- 1. the structured-output task for the metadata filter (same prompt goes to the mock and to a real LLM) ----------
T.PROMPTS["filter"] = (
    "TASK: FILTER\nReturn JSON {{\"dx\": <one of heart_failure, copd, pneumonia, sepsis_uti, dka, stroke, afib, hip_fracture, "
    "or null>, \"section\": <one of CC, HPI, PMH, COURSE, EXAM, RESULTS, ASSESSMENT, PLAN, MEDICATIONS, ALLERGIES, FOLLOW_UP, "
    "or null>}}. Use null unless the query clearly names the admission diagnosis or the section. JSON only.\n<query>{q}</query>")
DX_TERMS = {  # the MOCK's rules: diagnosis words and abbreviations only (no drug or symptom hints)
    "heart_failure": r"heart failure|\bchf\b|\bhfref\b|\bhf\b", "copd": r"\bcopd\b|\baecopd\b|emphysema",
    "pneumonia": r"pneumonia|\bpna\b|\bcap\b", "sepsis_uti": r"sepsis|septic|\buti\b|\bpyelo|kidney infection",
    "dka": r"\bdka\b|ketoacidosis", "stroke": r"stroke|\bcva\b", "afib": r"atrial fibrillation|\bafib\b|\baf\b|irregular heartbeat",
    "hip_fracture": r"\bhip\b|hemiarthroplasty"}
SEC_TERMS = [("ALLERGIES", r"allerg"), ("MEDICATIONS", r"discharge med|medication list"), ("FOLLOW_UP", r"follow[- ]?up|f/u\b")]


class MockPipelineLLM(T.MockQueryLLM):
    """Day 48 mock + one more task: FILTER returns a JSON object (structured output). Deterministic and offline.
    Rule: the diagnosis named EARLIEST in the query wins ('CVA ... r/o AF' -> stroke); no diagnosis word -> null."""

    def answer(self, task, q):
        if task != "filter":
            return super().answer(task, q)
        ql = q.lower()
        hits = [(m.start(), dx) for dx, pat in DX_TERMS.items() for m in [re.search(pat, ql)] if m]
        sec = next((s for s, pat in SEC_TERMS if re.search(pat, ql)), None)
        return json.dumps({"dx": min(hits)[1] if hits else None, "section": sec})


def parse_filter(content):
    """LLM text -> QueryFilter. Anything invalid FAILS OPEN (no filter) and is counted, never crashes the search."""
    m = re.search(r"\{.*\}", content or "", re.S)
    try:
        return QueryFilter.model_validate_json(m.group(0)), True
    except (ValidationError, AttributeError, ValueError):
        return QueryFilter(), False


class LSA:
    """numpy dense FALLBACK (Days 47-48): TF-IDF squeezed to 128 dimensions with an SVD."""

    def fit(self, docs, dim=128):
        self.t = E.TfidfEmbedder().fit(docs)
        _, _, Vt = np.linalg.svd(self.t.embed(docs), full_matrices=False)
        self.V = Vt[:dim].T
        return self

    def embed(self, texts):
        Z = self.t.embed(texts) @ self.V
        return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)


class Resources:
    """Everything expensive, built once and shared by all configs: indexes per (chunking, dense model), models, LLM cache."""

    def __init__(self, notes, llm, cache_path=None, ce_model="cross-encoder/ms-marco-MiniLM-L6-v2"):
        self.notes, self.llm = notes, llm
        self.dx_of = dict(zip(notes.note_id, notes.dx))
        self.tr = T.Transformer(llm, cache_path)
        self.indexes, self._st, self._ce, self.ce_model = {}, None, None, ce_model
        self.ce_error = None

    def minilm(self):
        if self._st is None:
            self._st = E.STEmbedder()
        return self._st

    def cross_encoder(self):
        if self._ce is None:
            from sentence_transformers import CrossEncoder
            self._ce = CrossEncoder(self.ce_model, device="cpu")
        return self._ce

    def index(self, cfg: PipelineConfig):
        ck = cfg.chunking
        key = (ck.model_dump_json(), cfg.retrieval.dense_model)
        if key not in self.indexes:
            chunks = []
            for r in self.notes.itertuples():
                kw = {"max_chars": ck.max_chars} if ck.strategy == "section" else {"size": ck.max_chars, "overlap": ck.overlap}
                chunks += chunk_note(r.note_id, r.text, ck.strategy, header_prefix=ck.header_prefix, **kw)
            texts = [c["embed_text"] for c in chunks]
            emb = self.minilm() if cfg.retrieval.dense_model == "minilm" else LSA().fit(texts)
            t0 = time.perf_counter()
            Cm = emb.embed(texts)
            self.indexes[key] = {"chunks": chunks, "texts": texts, "emb": emb, "C": Cm, "bm25": H.BM25().fit(texts),
                                 "dx": np.array([self.dx_of[c["note_id"]] for c in chunks]),
                                 "section": np.array([c["section"] for c in chunks]),
                                 "embed_s": time.perf_counter() - t0}
        return self.indexes[key]

    def llm_usage(self, task, q):
        """Tokens of one (task, query) call from the cache. Cache hits are free in money, but we price every query as if
        it were new, because in production most queries are."""
        key = f"{getattr(self.llm, 'model', self.llm.name)}|{task}|{q}"
        u = self.tr.cache.get(key, {}).get("usage", {})
        return u.get("prompt_tokens", 0), u.get("completion_tokens", 0)


class Pipeline:
    def __init__(self, cfg: PipelineConfig, res: Resources):
        self.cfg, self.res = cfg, res
        self.ix = res.index(cfg)

    def plan(self, q):
        """LLM steps for one query (run BEFORE the timer: a mock answers in microseconds, a real LLM in hundreds of ms).
        Returns the texts each leg searches, the filter, and the LLM tasks used (for cost)."""
        cfg, tr, tasks = self.cfg, self.res.tr, []
        f, f_ok = QueryFilter(), True
        if cfg.filter.enabled:
            raw = tr("filter", q)
            tasks.append("filter")
            f, f_ok = parse_filter(raw)
        mode = cfg.transform.mode
        route = T.route(q) if mode == "router" else None
        if route:
            mode = {"abbrev": "rewrite", "keyword": "bm25_only", "semantic": "hyde"}[route]
        dq, kq = [q], [q]
        if mode == "rewrite":
            rw = tr("rewrite", q); tasks.append("rewrite"); dq, kq = [rw], [rw]
        elif mode == "multi":
            mq = tr("multi", q)[:cfg.transform.n_variants]; tasks.append("multi"); dq = kq = [q] + mq
        elif mode == "hyde":
            hy = tr("hyde", q); tasks.append("hyde"); dq = [hy]          # BM25 stays on the user's own words
        if not cfg.retrieval.dense or mode == "bm25_only":
            dq = [] if cfg.retrieval.bm25 else dq
        if not cfg.retrieval.bm25:
            kq = []
        rq = q
        if cfg.rerank.query == "rewritten":
            rq = tr("rewrite", q)
            if "rewrite" not in tasks:
                tasks.append("rewrite")
        return {"dq": dq, "kq": kq, "filter": f, "filter_ok": f_ok, "tasks": tasks, "route": route, "rerank_q": rq}

    def mask(self, f):
        allowed = np.ones(len(self.ix["chunks"]), bool)
        if self.cfg.filter.enabled:
            if "dx" in self.cfg.filter.fields and f.dx:
                allowed &= self.ix["dx"] == f.dx
            if "section" in self.cfg.filter.fields and f.section:
                allowed &= self.ix["section"] == f.section
            if not allowed.any():   # a filter that removes everything is ignored (fail open), and you log it
                allowed[:] = True
        return allowed

    def search(self, q, plan=None):
        """Returns (top_k chunk indices, info). info has the timing, the pre-rerank order and the plan."""
        p = plan or self.plan(q)
        cfg, ix = self.cfg, self.ix
        t0 = time.perf_counter()
        lists = []
        if p["dq"]:
            lists.append(ix["emb"].embed(p["dq"]) @ ix["C"].T)
        if p["kq"]:
            lists.append(ix["bm25"].score_many(p["kq"]))
        S = np.vstack(lists)
        allowed = self.mask(p["filter"])
        S[:, ~allowed] = -np.inf                      # PRE-filter: excluded chunks rank last in every list
        fused = S[0] if len(S) == 1 else H.rrf(S, k=cfg.retrieval.rrf_k).sum(axis=0)
        fused = np.where(allowed, fused, -np.inf)
        pool = max(cfg.top_k, cfg.rerank.candidates if cfg.rerank.mode != "none" else 0)
        order = np.argsort(-fused, kind="stable")[:pool]
        order = order[np.isfinite(fused[order])]
        pre = order.copy()
        t_rr = 0.0
        if cfg.rerank.mode != "none" and len(order):
            t1 = time.perf_counter()
            cand = order[:cfg.rerank.candidates]
            if cfg.rerank.mode == "cross-encoder":
                sc = self.res.cross_encoder().predict([(p["rerank_q"], ix["texts"][j]) for j in cand], batch_size=32,
                                                      show_progress_bar=False)
            else:
                sc = H.lexical_rerank(p["rerank_q"], [ix["texts"][j] for j in cand])
            order = np.concatenate([H.rerank(cand, sc), order[cfg.rerank.candidates:]])
            t_rr = time.perf_counter() - t1
        ms = (time.perf_counter() - t0) * 1000
        return order[:cfg.top_k], {"ms": ms, "rerank_ms": t_rr * 1000, "pre": pre, "n_allowed": int(allowed.sum()), **p}
```

### 3. One eval harness: recall@k, MRR, nDCG@10, latency, LLM cost, failure buckets (eval_harness.py)
```python
# Day 49: ONE eval harness for every pipeline config. numpy + pandas.
#   recall@k  share of queries with a relevant chunk in the top k
#   MRR@10    mean of 1 / rank of the FIRST relevant chunk (0 if none in the top 10)
#   nDCG@10   rewards ALL relevant chunks near the top: DCG = sum rel_i / log2(i + 1), divided by the best possible DCG
#   latency   local retrieval ms per query (p50, p95), measured one query at a time; LLM time is reported separately
#   cost      LLM calls, tokens and USD per 1,000 queries (token counts from the LLM answers; mock = estimates)
# relevant chunk = right note AND the whole key phrase inside the chunk (Day 46 rule, unchanged)
import numpy as np
import pandas as pd
import llm_client
from pipeline import Pipeline
from retrieval_eval import is_relevant

TYPES = ["semantic", "keyword", "abbrev"]


def ndcg_at_k(rels, n_relevant, k=10):
    """rels: 0/1 list for the returned chunks in rank order. n_relevant: how many relevant chunks exist in the index."""
    rels = np.asarray(rels[:k], dtype=float)
    dcg = float(np.sum(rels / np.log2(np.arange(2, len(rels) + 2)))) if len(rels) else 0.0
    ideal = min(n_relevant, k)
    idcg = float(np.sum(1.0 / np.log2(np.arange(2, ideal + 2)))) if ideal else 0.0
    return dcg / idcg if idcg > 0 else 0.0


def evaluate(cfg, res, queries, price=(llm_client.PRICE_IN, llm_client.PRICE_OUT)):
    """Run one config over every query. One row per query: rank, nDCG, ms, LLM calls, tokens, USD, filter, top-1 hit."""
    pipe = Pipeline(cfg, res)
    chunks = pipe.ix["chunks"]
    by_note = {}
    for j, c in enumerate(chunks):
        by_note.setdefault(c["note_id"], []).append(j)
    rows = []
    pipe.search(queries[0]["query"])  # warm-up (first call loads models and allocates); not timed in the results
    for q in queries:
        plan = pipe.plan(q["query"])
        top, info = pipe.search(q["query"], plan)
        rel = [is_relevant(chunks[j], q) for j in top]
        n_rel = sum(is_relevant(chunks[j], q) for j in by_note[q["note_id"]])
        rank = next((i + 1 for i, r in enumerate(rel) if r), 0)
        pre = next((i + 1 for i, j in enumerate(info["pre"]) if is_relevant(chunks[j], q)), 0)
        pt = ct = 0
        for t in info["tasks"]:
            a, b = res.llm_usage(t, q["query"])
            pt, ct = pt + a, ct + b
        f = info["filter"]
        rows.append({"qid": q["qid"], "qtype": q["qtype"], "query": q["query"], "note_id": q["note_id"], "true_dx": res.dx_of[q["note_id"]],
                     "rank": rank, "pre_rerank_rank": pre, "n_relevant": n_rel, "ndcg@10": ndcg_at_k(rel, n_rel, 10),
                     "ms": info["ms"], "rerank_ms": info["rerank_ms"], "llm_calls": len(info["tasks"]), "tasks": "+".join(info["tasks"]),
                     "prompt_tokens": pt, "completion_tokens": ct, "usd": (pt * price[0] + ct * price[1]) / 1e6,
                     "filter_dx": f.dx if cfg.filter.enabled else None, "filter_section": f.section if cfg.filter.enabled else None,
                     "filter_ok": info["filter_ok"], "n_allowed": info["n_allowed"], "route": info["route"],
                     "top1_note": chunks[top[0]]["note_id"] if len(top) else None,
                     "top1_section": chunks[top[0]]["section"] if len(top) else None})
    return pd.DataFrame(rows)


def summarize(df):
    r = df["rank"].values
    return {"queries": int(len(df)),
            "recall@1": float(np.mean((r > 0) & (r <= 1))), "recall@5": float(np.mean((r > 0) & (r <= 5))),
            "recall@10": float(np.mean((r > 0) & (r <= 10))),
            "mrr@10": float(np.mean(np.where(r > 0, 1.0 / np.maximum(r, 1), 0.0))),
            "ndcg@10": float(df["ndcg@10"].mean()),
            "p50_ms": float(np.percentile(df.ms, 50)), "p95_ms": float(np.percentile(df.ms, 95)),
            "llm_calls": float(df.llm_calls.mean()), "usd_per_1k": float(df.usd.mean() * 1000)}


def by_type(df):
    return {t: summarize(df[df.qtype == t]) for t in TYPES} | {"all": summarize(df)}


def failure_reason(row, filter_on):
    """Sort a miss into one bucket you can act on."""
    if row["n_relevant"] == 0:
        return "no chunk holds the whole fact (chunking split it)"
    if filter_on and isinstance(row["filter_dx"], str) and row["filter_dx"] != row["true_dx"]:
        return f"filter picked {row['filter_dx']}, note is {row['true_dx']}"
    if 0 < row["pre_rerank_rank"] <= 10 and (row["rank"] == 0 or row["rank"] > row["pre_rerank_rank"]):
        return "reranker pushed it down"
    if row["top1_note"] == row["note_id"]:
        return "right note, wrong chunk ranked first"
    return "other patients' chunks ranked higher"


def failures(df, filter_on, worst=12):
    """The worst queries: misses first (rank 0), then the lowest-ranked hits beyond 5. One row each, with a reason."""
    d = df.copy()
    d["sort"] = np.where(d["rank"] == 0, 99, d["rank"])
    d = d[d["sort"] > 5].sort_values(["sort", "qid"], ascending=[False, True])
    d["reason"] = [failure_reason(r, filter_on) for r in d.to_dict("records")]
    return d.head(worst)[["qid", "qtype", "query", "rank", "pre_rerank_rank", "true_dx", "filter_dx", "top1_note", "note_id",
                          "top1_section", "reason"]], d
```

### 4. The experiment: config validation, filter, ladder, ablations, by type, latency and cost, failures, ship + freeze (Python)
```python
# Day 49: Week 7 capstone. One configurable retrieval pipeline (Days 43-48) + one eval harness + ablations + failure table
# + a Pydantic-validated pipeline card + frozen regression thresholds for pytest. All data is SIMULATED.
#   python day49_pipeline_eval.py                       # MiniLM + cross-encoder if installed (numpy fallbacks otherwise), MOCK LLM
#   python day49_pipeline_eval.py --dense lsa --reranker lexical   # numpy only, under a minute
#   python day49_pipeline_eval.py --freeze-thresholds   # ALSO rewrite regression_thresholds.json (only from a run you trust)
#   python day49_pipeline_eval.py --llm real            # optional: real OpenAI-compatible LLM, key in LLM_API_KEY / XAI_API_KEY
# Sections: 1 data, 2 config validation, 3 structured filter, 4 build-up ladder, 5 leave-one-out ablations and swaps,
#           6 by query type, 7 latency and cost, 8 failure analysis, 9 ship a config: card + thresholds, 10 Snowflake estimate
import argparse, json, math, time
from datetime import date
import numpy as np
import pandas as pd
import llm_client
import pipeline as P
import query_transform as T
from eval_harness import TYPES, by_type, evaluate, failures, summarize
from pipeline_config import Metrics, PipelineCard, PipelineConfig, Thresholds
from pydantic import ValidationError
from queries_gen import build

SF_COMPLETE = 0.132   # AI_COMPLETE llama3.1-8b, AI credits per 1M tokens (consumption table, Nov 20, 2026)
SF_EMBED = 0.03       # snowflake-arctic-embed-m-v1.5, AI credits per 1M tokens
SF_SERVE = 6.3        # Cortex Search serving, AI credits per GB-month while the service is resumed
MARGIN = 0.03         # regression floors sit this far below the frozen run (about 4 of 126 queries)

FULL = {"name": "full", "chunking": {"strategy": "section", "max_chars": 800, "header_prefix": True},
        "filter": {"enabled": True, "fields": ["dx"]}, "retrieval": {"bm25": True, "dense": True, "dense_model": "minilm"},
        "transform": {"mode": "multi", "n_variants": 3}, "rerank": {"mode": "cross-encoder", "candidates": 20}, "top_k": 10}
FIXED = {"strategy": "fixed", "max_chars": 500, "overlap": 0, "header_prefix": False}
OFF = {"filter": {"enabled": False}, "transform": {"mode": "none"}, "rerank": {"mode": "none"}}


def merge(base, upd):
    out = json.loads(json.dumps(base))
    for k, v in upd.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def cfg(**upd):
    return PipelineConfig.model_validate(merge(FULL, upd))


LADDER = [  # add one Day at a time
    ("1 dense only, fixed 500 chars (Days 44-45)", cfg(name="ladder1-dense-fixed", chunking=FIXED, retrieval={"bm25": False}, **OFF)),
    ("2 + section-aware chunks (Day 46)", cfg(name="ladder2-section", retrieval={"bm25": False}, **OFF)),
    ("3 + BM25 hybrid, RRF (Day 47)", cfg(name="ladder3-hybrid", **OFF)),
    ("4 + rerank the top 20 (Day 47)", cfg(name="ladder4-rerank", filter={"enabled": False}, transform={"mode": "none"})),
    ("5 + multi-query (Day 48)", cfg(name="ladder5-multi", filter={"enabled": False})),
    ("6 + dx filter, structured output (Days 43, 45)", cfg(name="full")),
]
ABLATE = [  # turn ONE component off, or swap it, starting from the full pipeline
    ("full pipeline", cfg(name="full")),
    ("- dx filter", cfg(name="full-no-filter", filter={"enabled": False})),
    ("- rerank", cfg(name="full-no-rerank", rerank={"mode": "none"})),
    ("- query transform", cfg(name="full-no-transform", transform={"mode": "none"})),
    ("- BM25 (dense only)", cfg(name="full-no-bm25", retrieval={"bm25": False})),
    ("- dense (BM25 only)", cfg(name="full-no-dense", retrieval={"dense": False})),
    ("- section chunks (fixed 500)", cfg(name="full-fixed-chunks", chunking=FIXED)),
    ("swap: router instead of multi", cfg(name="full-router", transform={"mode": "router"})),
    ("swap: HyDE instead of multi", cfg(name="full-hyde", transform={"mode": "hyde"})),
    ("swap: rewrite instead of multi", cfg(name="full-rewrite", transform={"mode": "rewrite"})),
    ("add: section filter too", cfg(name="full-dx-section-filter", filter={"fields": ["dx", "section"]})),
    ("swap: reranker reads the rewrite", cfg(name="full-rerank-rewritten", rerank={"query": "rewritten"})),
    ("CI config: numpy LSA + lexical rerank", cfg(name="ci-numpy", retrieval={"dense_model": "lsa"}, rerank={"mode": "lexical"})),
]


def floor2(x):
    return math.floor(x * 100 + 1e-9) / 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", default="auto", help="auto (MiniLM if installed) or lsa (numpy fallback everywhere)")
    ap.add_argument("--reranker", default="auto", help="auto (cross-encoder if installed) or lexical (numpy MOCK)")
    ap.add_argument("--llm", default="mock", help="mock (default, offline) or real (needs LLM_API_KEY / XAI_API_KEY)")
    ap.add_argument("--freeze-thresholds", action="store_true", help="rewrite regression_thresholds.json from this run")
    a = ap.parse_args()
    notes, qdf = build()
    queries = qdf.to_dict("records")
    n = len(queries)
    llm = P.MockPipelineLLM() if a.llm == "mock" else T.get_llm("real")
    res = P.Resources(notes, llm, f"llm_cache_{llm.name}.json" if llm.name != "mock" else None)
    card = {"notes": len(notes), "queries": n, **{f"n_{t}": int((qdf.qtype == t).sum()) for t in TYPES}, "llm": llm.name}

    # which local models are really available? (fall back instead of crashing)
    dense_ok = a.dense != "lsa"
    if dense_ok:
        try:
            res.minilm()
        except Exception as e:
            print(f"(sentence-transformers not available: {type(e).__name__}; dense = numpy LSA fallback)")
            dense_ok = False
    ce_ok = a.reranker != "lexical" and dense_ok
    if ce_ok:
        try:
            res.cross_encoder()
        except Exception as e:
            print(f"(cross-encoder not available: {type(e).__name__}; reranker = lexical MOCK)")
            ce_ok = False

    def local(c):
        d = c.model_dump()
        if not dense_ok:
            d["retrieval"]["dense_model"] = "lsa"
        if not ce_ok and d["rerank"]["mode"] == "cross-encoder":
            d["rerank"]["mode"] = "lexical"
        return PipelineConfig.model_validate(d)

    dl = "MiniLM" if dense_ok else "LSA (numpy fallback)"
    rl = "cross-encoder" if ce_ok else "lexical MOCK"
    card["dense_label"], card["rerank_label"] = dl, rl

    # 1. data
    full_ix = res.index(local(cfg(name="full")))
    fixed_ix = res.index(local(LADDER[0][1]))
    print(f"== 1. Data: {len(notes)} SIMULATED discharge summaries; {n} labeled queries (" +
          ", ".join(f"{card['n_' + t]} {t}" for t in TYPES) + ") ==")
    print(f"  section-aware chunks (<= 800 chars, [SECTION] prefix): {len(full_ix['chunks'])};  fixed 500-char chunks: {len(fixed_ix['chunks'])}")
    print(f"  dense = {dl}; reranker = {rl} (top 20); LLM = {'MOCK, offline, deterministic' if llm.name == 'mock' else 'real ' + llm_client.MODEL}")
    print(f"  index build: embedding {len(full_ix['chunks'])} chunks took {full_ix['embed_s']:.1f} s (once, shared by every config)\n")
    card["chunks"], card["chunks_fixed"] = len(full_ix["chunks"]), len(fixed_ix["chunks"])

    # 2. the config is a schema: bad configs fail at load time
    print("== 2. Pipeline config = a Pydantic model: a bad config fails LOUDLY when it is loaded ==")
    print("  full pipeline config: " + cfg(name="full").model_dump_json(exclude_defaults=False)[:150] + " ...")
    bad = [("typo in a key", merge(FULL, {"rerank": {"mode": "cross-encoder", "candiates": 20}})),
           ("rerank pool smaller than top_k", merge(FULL, {"rerank": {"candidates": 5}})),
           ("no retrieval leg", merge(FULL, {"retrieval": {"bm25": False, "dense": False}})),
           ("unknown transform", merge(FULL, {"transform": {"mode": "hyde2"}}))]
    vals = []
    for label, d in bad:
        try:
            PipelineConfig.model_validate(d)
            msg = "accepted (unexpected)"
        except ValidationError as e:
            er = e.errors()[0]
            msg = f"{'.'.join(map(str, er['loc'])) or 'config'}: {er['msg']}"
        vals.append({"case": label, "error": msg})
        print(f"  {label:32s} -> ValidationError  {msg[:95]}")
    card["validation_demo"] = vals
    print()

    # 3. the structured filter (Day 43 structured output feeding the Day 45 metadata pre-filter)
    print("== 3. Metadata filter from a STRUCTURED LLM answer: {\"dx\": ..., \"section\": ...} validated by QueryFilter ==")
    for raw in ['{"dx": "Heart Failure", "section": null}', '{"dx": "cardiac", "section": null}', "Sure! The diagnosis is stroke."]:
        f, ok = P.parse_filter(raw)
        print(f"  LLM said {raw!r:45s} -> {f.model_dump()} {'valid' if ok else 'INVALID -> fail open (no filter)'}")
    fx = [P.parse_filter(res.tr("filter", q["query"]))[0] for q in queries]
    dxp = np.array([f.dx or "" for f in fx])
    true = np.array([res.dx_of[q["note_id"]] for q in queries])
    used = dxp != ""
    fs = {"used": float(used.mean()), "correct_when_used": float((dxp[used] == true[used]).mean()),
          "wrong": int((used & (dxp != true)).sum()), "n_used": int(used.sum()),
          "by_type": {t: float(used[qdf.qtype.values == t].mean()) for t in TYPES},
          "sections_used": int(sum(f.section is not None for f in fx))}
    print(f"  mock filter on {n} queries: dx given for {fs['n_used']} ({fs['used']:.2f}); correct when given {fs['correct_when_used']:.2f} "
          f"({fs['wrong']} wrong); section given for {fs['sections_used']}")
    print("  share of queries with a dx filter by type: " + ", ".join(f"{t} {v:.2f}" for t, v in fs["by_type"].items()))
    for i in np.where(used & (dxp != true))[0]:
        print(f"    wrong filter: q{queries[i]['qid']} {queries[i]['query']!r} -> {dxp[i]} (note is {true[i]})")
    card["filter"] = fs
    print()

    runs = {}

    def run(label, c):
        c = local(c)
        if c.name not in runs:
            runs[c.name] = evaluate(c, res, queries)
        return c, runs[c.name]

    def row(label, c, df):
        s = summarize(df)
        return {"label": label, "config": c.name, **s}

    # 4. ladder
    print("== 4. Build-up ladder: add one component at a time (all 126 queries) ==")
    lad = []
    for label, c in LADDER:
        c2, df = run(label, c)
        lad.append(row(label, c2, df))
    ld = pd.DataFrame(lad)
    show = ["label", "recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10", "p50_ms", "p95_ms", "llm_calls", "usd_per_1k"]
    fmt = {"usd_per_1k": "{:.3f}".format, "p50_ms": "{:.1f}".format, "p95_ms": "{:.1f}".format}
    print(ld[show].to_string(index=False, float_format="{:.2f}".format, formatters=fmt))
    print("  ms = local retrieval per query (embed + BM25 + fusion + filter + rerank), one query at a time; the LLM step is extra\n")
    card["ladder"] = lad

    # 5. ablations
    print("== 5. Ablations: from the full pipeline, turn ONE thing off (or swap it) ==")
    ab = []
    for label, c in ABLATE:
        c2, df = run(label, c)
        ab.append(row(label, c2, df))
    abd = pd.DataFrame(ab)
    base = abd.iloc[0]
    for m in ["recall@5", "mrr@10", "ndcg@10"]:
        abd["d_" + m] = abd[m] - base[m]
    print(abd[["label", "recall@5", "mrr@10", "ndcg@10", "d_ndcg@10", "p50_ms", "p95_ms", "llm_calls", "usd_per_1k"]].to_string(
        index=False, float_format="{:.2f}".format, formatters={**fmt, "d_ndcg@10": "{:+.2f}".format}))
    print("  d_ndcg@10 = change vs the full pipeline (negative = that component was helping). One query = 0.008 of recall.")
    card["ablations"] = abd.to_dict("records")
    abd.to_csv("results_ablation.csv", index=False)
    print()

    # 6. by type
    print("== 6. By query type: ladder step 3 (Day 47 hybrid) vs the full pipeline ==")
    bt = []
    for name in ["ladder1-dense-fixed", "ladder3-hybrid", "full", "full-router", "ci-numpy"]:
        for t, v in by_type(runs[name]).items():
            bt.append({"config": name, "qtype": t, **v})
    btd = pd.DataFrame(bt)
    piv = btd.pivot(index="config", columns="qtype", values="recall@5")[TYPES + ["all"]]
    piv.columns = [f"R@5 {c}" for c in piv.columns]
    piv2 = btd.pivot(index="config", columns="qtype", values="ndcg@10")[TYPES]
    piv2.columns = [f"nDCG {c}" for c in piv2.columns]
    print(piv.join(piv2).loc[["ladder1-dense-fixed", "ladder3-hybrid", "full", "full-router", "ci-numpy"]].to_string(float_format="{:.2f}".format))
    card["by_type"] = bt
    print()

    # 7. latency and cost
    print("== 7. Latency and LLM cost (MOCK token counts are estimates; real LLM latency NOT measured) ==")
    lc = []
    for name in ["ladder3-hybrid", "ladder4-rerank", "full-no-rerank", "full", "full-router", "full-hyde", "ci-numpy"]:
        df = runs[name]
        lc.append({"config": name, "p50_ms": float(np.percentile(df.ms, 50)), "p95_ms": float(np.percentile(df.ms, 95)),
                   "rerank_ms_mean": float(df.rerank_ms.mean()), "llm_calls": float(df.llm_calls.mean()),
                   "tokens_per_query": float((df.prompt_tokens + df.completion_tokens).mean()),
                   "usd_per_1k": float(df.usd.mean() * 1000),
                   "sf_credits_per_1k": float((df.prompt_tokens + df.completion_tokens).mean() / 1e6 * SF_COMPLETE * 1000)})
    lcd = pd.DataFrame(lc)
    print(lcd.to_string(index=False, float_format="{:.2f}".format, formatters={"usd_per_1k": "{:.3f}".format, "sf_credits_per_1k": "{:.4f}".format}))
    print(f"  USD at ${llm_client.PRICE_IN}/${llm_client.PRICE_OUT} per 1M in/out tokens ({llm_client.MODEL} list price in llm_client.py); "
          "every query priced as a cache miss")
    print("  a real LLM adds one network round trip per call on top of these ms: run --llm real to measure it\n")
    card["latency_cost"] = lc

    # 8. failure analysis
    print("== 8. Failure analysis: the worst queries of the full pipeline (rank 0 = not in the top 10) ==")
    full_df = runs["full"]
    ft, fall = failures(full_df, True, worst=12)
    with pd.option_context("display.max_colwidth", 42, "display.width", 250):
        print(ft.to_string(index=False))
    rc = fall.reason.value_counts()
    print(f"  {len(fall)} queries ranked worse than 5 (or missed); reasons: " + "; ".join(f"{k}: {v}" for k, v in rc.items()))
    ft.to_csv("failure_analysis.csv", index=False)
    card["failures"] = ft.to_dict("records")
    card["failure_reasons"] = rc.to_dict()
    card["n_failures"] = int(len(fall))
    trace = []
    for qid in list(dict.fromkeys([int(x) for x in ft.qid.head(2)] + [85, 97])):
        i = qid - 1
        trace.append({"qid": qid, "qtype": queries[i]["qtype"], "query": queries[i]["query"],
                      **{c.name: int(runs[local(c).name].iloc[i]["rank"]) for _, c in LADDER}})
    card["trace"] = trace
    print("  one query through the ladder (rank per step):")
    for t in trace:
        print(f"    q{t['qid']} ({t['qtype']}) {t['query'][:60]!r}: " + " ".join(str(t[c.name]) for _, c in LADDER))
    print()

    # 9. ship a config: selection rule, card, thresholds
    print("== 9. Ship one config: eligible = p95 <= 250 ms and <= 2 LLM calls; then the CHEAPEST within 0.01 nDCG of the best ==")
    ok = abd[(abd.p95_ms <= 250) & (abd.llm_calls <= 2) & (abd.config != "ci-numpy")]
    best = ok["ndcg@10"].max()
    near = ok[ok["ndcg@10"] >= best - 0.01]
    print(f"  best eligible nDCG@10 {best:.3f}; within 0.01 (about one query): " +
          ", ".join(f"{r['config']} {r['ndcg@10']:.3f} ({r['llm_calls']:.2f} calls, p95 {r['p95_ms']:.0f} ms)" for _, r in near.iterrows()))
    pick = near.sort_values(["llm_calls", "p95_ms"]).iloc[0]
    ship = local(dict(ABLATE)[pick.label] if pick.label in dict(ABLATE) else cfg(name=pick.config))
    sdf = runs[ship.name]
    s = summarize(sdf)
    print(f"  picked: {ship.name} ({pick.label}): R@5 {s['recall@5']:.2f}, MRR {s['mrr@10']:.2f}, nDCG@10 {s['ndcg@10']:.2f}, "
          f"p95 {s['p95_ms']:.0f} ms, {s['llm_calls']:.2f} LLM calls, ${s['usd_per_1k']:.3f} per 1,000 queries")

    def thresholds(c, sm):
        return Thresholds(config=c.name, min_recall_at_5=floor2(sm["recall@5"] - MARGIN), min_mrr_at_10=floor2(sm["mrr@10"] - MARGIN),
                          min_ndcg_at_10=floor2(sm["ndcg@10"] - MARGIN), max_llm_calls_per_query=math.ceil(sm["llm_calls"] * 100) / 100,
                          max_p95_ms=float(math.ceil(max(3 * sm["p95_ms"], sm["p95_ms"] + 50))), frozen_on=date.today(), margin=MARGIN)

    ci = local(dict(ABLATE)["CI config: numpy LSA + lexical rerank"])
    th_ship, th_ci = thresholds(ship, s), thresholds(ci, summarize(runs[ci.name]))
    bt_ship = {t: {k: round(v, 4) for k, v in d.items()} for t, d in by_type(sdf).items()}
    pc = PipelineCard(
        created=date.today(), purpose="Find the discharge-summary chunk that answers a clinician question (SIMULATED notes, learning project)",
        config=ship, data={"notes": len(notes), "chunks": len(res.index(ship)["chunks"]), "queries": n,
                           "query_types": {t: card["n_" + t] for t in TYPES}, "relevance": "right note AND whole key phrase in the chunk",
                           "simulated": True},
        models={"dense": "sentence-transformers/all-MiniLM-L6-v2" if ship.retrieval.dense_model == "minilm" else "numpy LSA (TF-IDF + SVD 128)",
                "reranker": res.ce_model if ship.rerank.mode == "cross-encoder" else ship.rerank.mode,
                "llm": "mock-query-llm (deterministic)" if llm.name == "mock" else llm_client.MODEL},
        metrics=Metrics(queries=n, recall_at_1=s["recall@1"], recall_at_5=s["recall@5"], recall_at_10=s["recall@10"], mrr_at_10=s["mrr@10"],
                        ndcg_at_10=s["ndcg@10"], p50_ms=s["p50_ms"], p95_ms=s["p95_ms"], llm_calls_per_query=s["llm_calls"],
                        usd_per_1k_queries=s["usd_per_1k"]),
        metrics_by_type=bt_ship, thresholds=th_ship,
        known_failures=[f"q{r['qid']} {r['query']!r}: {r['reason']}" for r in failures(sdf, ship.filter.enabled, 5)[0].to_dict("records")],
        caveats=["Simulated notes and queries; one query = 0.008 of recall over 126.",
                 "MOCK LLM: its glossary was written while looking at these queries, so transform gains are optimistic.",
                 "Thresholds were tuned and checked on the same 126 queries (no held-out set): a guard against drops, not proof of quality.",
                 "Latency is local CPU retrieval only; a real LLM adds a network round trip per call."],
        not_run=["real LLM calls", "Snowflake Cortex Search (reference SQL only)"])
    json.dump(json.loads(pc.model_dump_json()), open("pipeline_card.json", "w"), indent=1)
    PipelineCard.model_validate_json(open("pipeline_card.json").read())   # round trip: the file on disk is valid too
    print(f"  wrote pipeline_card.json (validated by PipelineCard on write and on read back)")
    print(f"  regression floors (measured - {MARGIN}): {ship.name}: R@5 >= {th_ship.min_recall_at_5}, MRR >= {th_ship.min_mrr_at_10}, "
          f"nDCG >= {th_ship.min_ndcg_at_10}, calls <= {th_ship.max_llm_calls_per_query}, p95 <= {th_ship.max_p95_ms:.0f} ms")
    print(f"                                  {ci.name}: R@5 >= {th_ci.min_recall_at_5}, MRR >= {th_ci.min_mrr_at_10}, "
          f"nDCG >= {th_ci.min_ndcg_at_10}, calls <= {th_ci.max_llm_calls_per_query}, p95 <= {th_ci.max_p95_ms:.0f} ms")
    if a.freeze_thresholds:
        json.dump({"configs": {c.name: c.model_dump() for c in (ship, ci)},
                   "thresholds": [json.loads(t.model_dump_json()) for t in (th_ship, th_ci)]}, open("regression_thresholds.json", "w"), indent=1)
        print("  FROZE regression_thresholds.json (commit it; pytest reads it). Do not refreeze just to make a red test green.")
    else:
        print("  regression_thresholds.json NOT changed (use --freeze-thresholds only after a run you trust)")
    card["ship"] = {"config": ship.name, "label": pick.label, **s}
    card["thresholds"] = [json.loads(t.model_dump_json()) for t in (th_ship, th_ci)]
    print()

    # 10. Snowflake estimate
    ch = res.index(ship)["chunks"]
    tok = sum(c["est_tokens"] for c in ch)
    gb = sum(len(c["text"]) + 768 * 4 for c in ch) / 1e9
    llm_tok = float((sdf.prompt_tokens + sdf.completion_tokens).mean())
    print("== 10. Snowflake Cortex Search estimate (NOT run; SQL in snowflake_cortex_search_eval_note.md) ==")
    print(f"  index {len(ch)} chunks, about {tok:,} tokens: embedding about {tok / 1e6 * SF_EMBED:.4f} AI credits (arctic-embed-m-v1.5, {SF_EMBED} per 1M)")
    print(f"  serving about {gb * 1000:.1f} MB (text + 768-dim vectors): about {gb * SF_SERVE:.3f} AI credits per month while RESUMED ({SF_SERVE} per GB-month)")
    print(f"  LLM steps with COMPLETE('llama3.1-8b') for {n} queries: about {llm_tok * n:,.0f} tokens -> about {llm_tok * n / 1e6 * SF_COMPLETE:.4f} AI credits")
    print("  plus X-Small warehouse time (AUTO_SUSPEND = 60, billed per second, 60 s minimum per resume). Suspend, then drop the service.")
    card["snowflake"] = {"chunks": len(ch), "tokens": tok, "embed_credits": tok / 1e6 * SF_EMBED, "mb": gb * 1000,
                         "serve_credits_month": gb * SF_SERVE, "llm_tokens": llm_tok * n, "llm_credits": llm_tok * n / 1e6 * SF_COMPLETE}
    pd.concat([df.assign(config=k) for k, df in runs.items()]).to_csv("results_per_query.csv", index=False)
    json.dump(card, open("eval_card.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("\nwrote eval_card.json, pipeline_card.json, failure_analysis.csv, results_ablation.csv, results_per_query.csv")


if __name__ == "__main__":
    main()
```

### 5. Unit tests and regression floors that rerun the frozen configs (pytest)
```python
# Day 49: unit tests for the config schema, the structured filter, the metrics, plus REGRESSION tests that rerun the
# frozen configs and fail if recall@5, MRR, nDCG, LLM calls or p95 latency cross the floors in regression_thresholds.json.
# No network, no key.   pytest -q   (the MiniLM regression test is skipped if sentence-transformers is not installed)
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
from pydantic import ValidationError
import pipeline as P
from eval_harness import evaluate, failure_reason, ndcg_at_k, summarize
from pipeline_config import PipelineCard, PipelineConfig, QueryFilter, Thresholds
from queries_gen import build

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FROZEN = json.load(open(os.path.join(HERE, "regression_thresholds.json")))


# ---- config schema ---------------------------------------------------------------------------------------------
def test_config_defaults_and_llm_tasks():
    c = PipelineConfig(name="x", filter={"enabled": True}, transform={"mode": "multi"})
    assert c.chunking.strategy == "section" and c.retrieval.rrf_k == 60 and c.top_k == 10
    assert c.llm_tasks() == ["filter", "multi"]


@pytest.mark.parametrize("bad", [
    {"name": "x", "rerank": {"mode": "lexical", "candiates": 20}},          # typo -> extra key forbidden
    {"name": "x", "rerank": {"mode": "lexical", "candidates": 5}},          # pool smaller than top_k
    {"name": "x", "retrieval": {"bm25": False, "dense": False}},           # no retrieval leg
    {"name": "x", "transform": {"mode": "hyde2"}},                          # unknown option
    {"name": "Full Pipeline"},                                              # name pattern
    {"name": "x", "chunking": {"strategy": "fixed", "max_chars": 300, "overlap": 300}},
])
def test_bad_configs_fail_loudly(bad):
    with pytest.raises(ValidationError):
        PipelineConfig.model_validate(bad)


# ---- structured filter -----------------------------------------------------------------------------------------
def test_query_filter_tidies_and_fails_open():
    assert P.parse_filter('{"dx": "Heart Failure", "section": "follow up"}')[0] == QueryFilter(dx="heart_failure", section="FOLLOW_UP")
    assert P.parse_filter('{"dx": "cardiac"}') == (QueryFilter(), False)          # not an allowed value -> no filter
    assert P.parse_filter("Sure! It is a stroke.") == (QueryFilter(), False)       # no JSON at all -> no filter
    assert P.parse_filter('{"dx": null, "extra": 1}') == (QueryFilter(), True)     # null is a valid "do not filter"


def test_mock_filter_earliest_diagnosis_wins():
    m = P.MockPipelineLLM()
    assert json.loads(m.answer("filter", "CVA 30d event monitor r/o AF"))["dx"] == "stroke"
    assert json.loads(m.answer("filter", "lactate 4.8"))["dx"] is None
    assert json.loads(m.answer("filter", "PNA f/u CXR 6 wk")) == {"dx": "pneumonia", "section": "FOLLOW_UP"}


# ---- metrics ---------------------------------------------------------------------------------------------------
def test_ndcg():
    assert ndcg_at_k([1, 0, 0], 1) == pytest.approx(1.0)
    assert ndcg_at_k([0, 1, 0], 1) == pytest.approx(1 / np.log2(3))
    assert ndcg_at_k([0, 1, 1], 2) == pytest.approx((1 / np.log2(3) + 1 / np.log2(4)) / (1 + 1 / np.log2(3)))
    assert ndcg_at_k([0, 0], 0) == 0.0                                            # fact split by chunking: nothing to find


def test_failure_buckets():
    base = {"n_relevant": 1, "filter_dx": None, "true_dx": "copd", "pre_rerank_rank": 0, "rank": 0, "top1_note": 3, "note_id": 3}
    assert failure_reason({**base, "n_relevant": 0}, True).startswith("no chunk")
    assert failure_reason({**base, "filter_dx": "afib"}, True).startswith("filter picked afib")
    assert failure_reason({**base, "pre_rerank_rank": 2}, True) == "reranker pushed it down"
    assert failure_reason(base, True) == "right note, wrong chunk ranked first"
    assert failure_reason({**base, "top1_note": 9}, True) == "other patients' chunks ranked higher"


def test_pipeline_card_on_disk_is_valid():
    card = PipelineCard.model_validate_json(open(os.path.join(HERE, "pipeline_card.json")).read())
    assert card.data["simulated"] is True and card.thresholds.config == card.config.name


# ---- regression: rerun the frozen configs, compare with the floors ---------------------------------------------
@pytest.fixture(scope="module")
def data():
    notes, q = build()
    return notes, q.to_dict("records")


def run_frozen(name, data, **override):
    notes, queries = data
    d = json.loads(json.dumps(FROZEN["configs"][name]))
    for k, v in override.items():
        d[k].update(v)
    cfg = PipelineConfig.model_validate(d)
    res = P.Resources(notes, P.MockPipelineLLM())
    return summarize(evaluate(cfg, res, queries))


def check(s, th):
    assert s["recall@5"] >= th.min_recall_at_5, f"recall@5 {s['recall@5']:.3f} < {th.min_recall_at_5}"
    assert s["mrr@10"] >= th.min_mrr_at_10, f"MRR {s['mrr@10']:.3f} < {th.min_mrr_at_10}"
    assert s["ndcg@10"] >= th.min_ndcg_at_10, f"nDCG@10 {s['ndcg@10']:.3f} < {th.min_ndcg_at_10}"
    assert s["llm_calls"] <= th.max_llm_calls_per_query, f"LLM calls {s['llm_calls']:.2f} > {th.max_llm_calls_per_query}"
    assert s["p95_ms"] <= th.max_p95_ms, f"p95 {s['p95_ms']:.0f} ms > {th.max_p95_ms}"


THS = {t["config"]: Thresholds.model_validate(t) for t in FROZEN["thresholds"]}
CI = "ci-numpy"
SHIP = next(n for n in FROZEN["configs"] if n != CI)


def test_regression_ci_numpy(data):
    check(run_frozen(CI, data), THS[CI])


def test_guard_catches_a_drop(data):
    """Turn BM25 off in the CI config: the floors must FAIL. A guard that never fails guards nothing."""
    s = run_frozen(CI, data, retrieval={"bm25": False})
    with pytest.raises(AssertionError):
        check(s, THS[CI])


def test_regression_shipped_config(data):
    pytest.importorskip("sentence_transformers")
    check(run_frozen(SHIP, data), THS[SHIP])
```

### 6. The same in Snowflake: Cortex Search with DX and SECTION attributes and a dx filter (reference SQL, run in Snowsight)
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

### 7. The same harness on Cortex Search: ablations, latency and a regression floor (reference Python, Snowpark + snowflake.core)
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

### 8. Push to GitHub
```bash
cd ~/ds-genai-90-days
mkdir -p day49        # copy the exercise files, including tests/, .gitignore and regression_thresholds.json, into day49/
cd day49 && pip install -r requirements.txt
python queries_gen.py && python day49_pipeline_eval.py && pytest -q && cd ..
git status            # check: no results_*.csv, llm_cache_*.json, .env or keys
git add day49
git commit -m "Day 49: end-to-end retrieval pipeline with Pydantic config, eval harness (recall@k, MRR, nDCG, latency, LLM cost), ablations, failure table, regression tests"
git push
```

## Local run output (lesson box)
```
(system Python 3.13: numpy, pandas, pydantic; no sentence-transformers; no LLM key: MOCK LLM)
$ python3 queries_gen.py
80 notes; 126 queries 42 semantic, 42 keyword, 42 abbrev

$ python3 day49_pipeline_eval.py --dense lsa --reranker lexical
== 4. Build-up ladder: add one component at a time (all 126 queries) ==
                                         label  recall@1  recall@5  recall@10  mrr@10  ndcg@10 p50_ms p95_ms  llm_calls usd_per_1k
    1 dense only, fixed 500 chars (Days 44-45)      0.33      0.39       0.45    0.35     0.38    0.1    0.2       0.00      0.000
             2 + section-aware chunks (Day 46)      0.35      0.40       0.41    0.37     0.38    0.2    0.2       0.00      0.000
                 3 + BM25 hybrid, RRF (Day 47)      0.40      0.46       0.61    0.44     0.48    0.3    0.5       0.00      0.000
                4 + rerank the top 20 (Day 47)      0.56      0.59       0.63    0.57     0.59    0.8    1.1       0.00      0.000
                      5 + multi-query (Day 48)      0.69      0.75       0.81    0.72     0.74    1.2    1.9       1.00      0.251
6 + dx filter, structured output (Days 43, 45)      0.70      0.75       0.81    0.73     0.75    1.1    1.8       2.00      0.463
  ms = local retrieval per query (embed + BM25 + fusion + filter + rerank), one query at a time; the LLM step is extra

== 5. Ablations: from the full pipeline, turn ONE thing off (or swap it) ==
                                label  recall@5  mrr@10  ndcg@10 d_ndcg@10 p50_ms p95_ms  llm_calls usd_per_1k
                        full pipeline      0.75    0.73     0.75     +0.00    1.1    1.8       2.00      0.463
                          - dx filter      0.75    0.72     0.74     -0.01    1.2    1.9       1.00      0.251
                             - rerank      0.63    0.57     0.62     -0.13    0.7    1.4       2.00      0.463
                    - query transform      0.64    0.64     0.66     -0.09    0.8    1.1       1.00      0.213
                  - BM25 (dense only)      0.60    0.59     0.60     -0.15    0.8    1.1       2.00      0.463
                  - dense (BM25 only)      0.81    0.79     0.81     +0.06    0.7    1.4       2.00      0.463
         - section chunks (fixed 500)      0.68    0.65     0.67     -0.07    1.1    1.9       2.00      0.463
        swap: router instead of multi      0.75    0.72     0.74     -0.01    0.7    1.0       1.64      0.325
          swap: HyDE instead of multi      0.75    0.73     0.75     +0.00    0.8    1.0       2.00      0.399
       swap: rewrite instead of multi      0.70    0.67     0.68     -0.06    0.7    1.0       2.00      0.356
              add: section filter too      0.75    0.73     0.75     +0.00    1.1    1.7       2.00      0.463
     swap: reranker reads the rewrite      0.76    0.76     0.77     +0.03    1.1    1.7       3.00      0.607
CI config: numpy LSA + lexical rerank      0.75    0.73     0.75     +0.00    1.1    1.8       2.00      0.463
  d_ndcg@10 = change vs the full pipeline (negative = that component was helping). One query = 0.008 of recall.

(separate venv: + sentence-transformers 6.3.0, torch 2.15.0 CPU, all-MiniLM-L6-v2 + cross-encoder/ms-marco-MiniLM-L6-v2; MOCK LLM)
$ python day49_pipeline_eval.py --freeze-thresholds
== 1. Data: 80 SIMULATED discharge summaries; 126 labeled queries (42 semantic, 42 keyword, 42 abbrev) ==
  section-aware chunks (<= 800 chars, [SECTION] prefix): 1144;  fixed 500-char chunks: 757
  dense = MiniLM; reranker = cross-encoder (top 20); LLM = MOCK, offline, deterministic
  index build: embedding 1144 chunks took 5.8 s (once, shared by every config)

== 2. Pipeline config = a Pydantic model: a bad config fails LOUDLY when it is loaded ==
  full pipeline config: {"name":"full","chunking":{"strategy":"section","max_chars":800,"overlap":0,"header_prefix":true},"filter":{"enabled":true,"fields":["dx"]},"retrieval ...
  typo in a key                    -> ValidationError  rerank.candiates: Extra inputs are not permitted
  rerank pool smaller than top_k   -> ValidationError  config: Value error, rerank.candidates (5) must be >= top_k (10)
  no retrieval leg                 -> ValidationError  retrieval: Value error, turn on at least one retrieval leg (bm25 or dense)
  unknown transform                -> ValidationError  transform.mode: Input should be 'none', 'rewrite', 'multi', 'hyde' or 'router'

== 3. Metadata filter from a STRUCTURED LLM answer: {"dx": ..., "section": ...} validated by QueryFilter ==
  LLM said '{"dx": "Heart Failure", "section": null}'    -> {'dx': 'heart_failure', 'section': None} valid
  LLM said '{"dx": "cardiac", "section": null}'          -> {'dx': None, 'section': None} INVALID -> fail open (no filter)
  LLM said 'Sure! The diagnosis is stroke.'              -> {'dx': None, 'section': None} INVALID -> fail open (no filter)
  mock filter on 126 queries: dx given for 55 (0.44); correct when given 0.98 (1 wrong); section given for 5
  share of queries with a dx filter by type: semantic 0.52, keyword 0.07, abbrev 0.71
    wrong filter: q34 'wearable monitor to search for an irregular heartbeat as a stroke cause' -> afib (note is stroke)

== 4. Build-up ladder: add one component at a time (all 126 queries) ==
                                         label  recall@1  recall@5  recall@10  mrr@10  ndcg@10 p50_ms p95_ms  llm_calls usd_per_1k
    1 dense only, fixed 500 chars (Days 44-45)      0.36      0.48       0.53    0.41     0.44    4.0    8.4       0.00      0.000
             2 + section-aware chunks (Day 46)      0.47      0.52       0.54    0.49     0.50    3.8    8.0       0.00      0.000
                 3 + BM25 hybrid, RRF (Day 47)      0.57      0.67       0.77    0.62     0.65    3.9    6.2       0.00      0.000
                4 + rerank the top 20 (Day 47)      0.74      0.77       0.79    0.75     0.76  108.4  197.7       0.00      0.000
                      5 + multi-query (Day 48)      0.77      0.79       0.83    0.78     0.80  234.0  344.1       1.00      0.251
6 + dx filter, structured output (Days 43, 45)      0.77      0.78       0.83    0.78     0.79  227.8  358.0       2.00      0.463
  ms = local retrieval per query (embed + BM25 + fusion + filter + rerank), one query at a time; the LLM step is extra

== 5. Ablations: from the full pipeline, turn ONE thing off (or swap it) ==
                                label  recall@5  mrr@10  ndcg@10 d_ndcg@10 p50_ms p95_ms  llm_calls usd_per_1k
                        full pipeline      0.78    0.78     0.79     +0.00  227.8  358.0       2.00      0.463
                          - dx filter      0.79    0.78     0.80     +0.00  233.0  346.4       1.00      0.251
                             - rerank      0.83    0.77     0.80     +0.01  129.9  229.5       2.00      0.463
                    - query transform      0.78    0.77     0.78     -0.02  124.6  239.2       1.00      0.213
                  - BM25 (dense only)      0.73    0.73     0.74     -0.06  234.7  336.0       2.00      0.463
                  - dense (BM25 only)      0.81    0.79     0.80     +0.00  113.9  203.0       2.00      0.463
         - section chunks (fixed 500)      0.76    0.71     0.73     -0.06  223.0  311.3       2.00      0.463
        swap: router instead of multi      0.79    0.78     0.79     -0.00  122.1  217.6       1.64      0.325
          swap: HyDE instead of multi      0.78    0.77     0.78     -0.01  137.7  328.3       2.00      0.399
       swap: rewrite instead of multi      0.79    0.78     0.79     -0.00  116.2  206.0       2.00      0.356
              add: section filter too      0.79    0.79     0.80     +0.01  228.8  331.7       2.00      0.463
     swap: reranker reads the rewrite      0.84    0.84     0.84     +0.05  237.7  369.0       3.00      0.607
CI config: numpy LSA + lexical rerank      0.75    0.73     0.75     -0.05    1.4    2.6       2.00      0.463
  d_ndcg@10 = change vs the full pipeline (negative = that component was helping). One query = 0.008 of recall.

== 6. By query type: ladder step 3 (Day 47 hybrid) vs the full pipeline ==
                     R@5 semantic  R@5 keyword  R@5 abbrev  R@5 all  nDCG semantic  nDCG keyword  nDCG abbrev
config                                                                                                       
ladder1-dense-fixed          0.38         0.69        0.38     0.48           0.36          0.60         0.34
ladder3-hybrid               0.50         0.93        0.57     0.67           0.46          0.93         0.57
full                         0.60         0.98        0.76     0.78           0.60          0.98         0.79
full-router                  0.60         1.00        0.79     0.79           0.59          0.99         0.80
ci-numpy                     0.43         0.98        0.86     0.75           0.45          0.98         0.82

== 7. Latency and LLM cost (MOCK token counts are estimates; real LLM latency NOT measured) ==
        config  p50_ms  p95_ms  rerank_ms_mean  llm_calls  tokens_per_query usd_per_1k sf_credits_per_1k
ladder3-hybrid    3.89    6.17            0.00       0.00              0.00      0.000            0.0000
ladder4-rerank  108.41  197.69          106.88       0.00              0.00      0.000            0.0000
full-no-rerank  129.89  229.52            0.00       2.00            324.60      0.463            0.0428
          full  227.83  358.04          224.80       2.00            324.60      0.463            0.0428
   full-router  122.06  217.61          121.78       1.64            242.31      0.325            0.0320
     full-hyde  137.70  328.29          153.31       2.00            297.72      0.399            0.0393
      ci-numpy    1.39    2.59            0.55       2.00            324.60      0.463            0.0428
  USD at $1.25/$2.5 per 1M in/out tokens (grok-4.3 list price in llm_client.py); every query priced as a cache miss
  a real LLM adds one network round trip per call on top of these ms: run --llm real to measure it

== 8. Failure analysis: the worst queries of the full pipeline (rank 0 = not in the top 10) ==
 qid    qtype                                                                                          query  rank  pre_rerank_rank       true_dx     filter_dx  top1_note  note_id top1_section                               reason
   8 semantic                   long acting insulin dose at night for the patient admitted with ketoacidosis     0                0           dka           dka          5        5          HPI right note, wrong chunk ranked first
  10 semantic                                               stroke patient who had trouble getting words out     0                2        stroke        stroke         70        6          HPI              reranker pushed it down
  11 semantic                     When can the stroke patient move from thickened drinks to regular liquids?     0                3        stroke        stroke         54        6          HPI              reranker pushed it down
  12 semantic Which atrial fibrillation patient had aspirin discontinued when the blood thinner was started?     0                3          afib          afib         55        7          HPI              reranker pushed it down
  16 semantic                                            steroid burst length for the emphysema exacerbation     0                0          copd          copd         10       10   ASSESSMENT right note, wrong chunk ranked first
  18 semantic                                                pneumonia with fluid around the lung on imaging     0               20     pneumonia     pneumonia         51       11          HPI other patients' chunks ranked higher
  25 semantic                                                    bone thinning treated with a bisphosphonate     0                2  hip_fracture           NaN         18       16       COURSE              reranker pushed it down
  26 semantic                                                           fall prevention changes to the house     0               19  hip_fracture           NaN         33       16       COURSE other patients' chunks ranked higher
  28 semantic                                            noninvasive ventilation for CO2 retention, how long     0                1          copd           NaN          1       18    FOLLOW_UP              reranker pushed it down
  33 semantic                                      dual antiplatelet therapy duration after the minor stroke     0                0        stroke        stroke         14       22       COURSE other patients' chunks ranked higher
  34 semantic                        wearable monitor to search for an irregular heartbeat as a stroke cause     0                0        stroke          afib         15       22       COURSE   filter picked afib, note is stroke
  37 semantic                                          salt restriction target for the heart failure patient     0               13 heart_failure heart_failure          1       25          HPI other patients' chunks ranked higher
  28 queries ranked worse than 5 (or missed); reasons: reranker pushed it down: 15; other patients' chunks ranked higher: 10; right note, wrong chunk ranked first: 2; filter picked afib, note is stroke: 1
  one query through the ladder (rank per step):
    q8 (semantic) 'long acting insulin dose at night for the patient admitted w': 0 0 0 0 0 0
    q10 (semantic) 'stroke patient who had trouble getting words out': 0 0 4 0 0 0
    q85 (abbrev) 'CHF pt w/ SOB, lasix incr to 40 BID': 0 0 0 1 1 1
    q97 (abbrev) 'hip fx s/p hemiarthroplasty HD2': 1 0 1 1 1 1

== 9. Ship one config: eligible = p95 <= 250 ms and <= 2 LLM calls; then the CHEAPEST within 0.01 nDCG of the best ==
  best eligible nDCG@10 0.798; within 0.01 (about one query): full-no-rerank 0.798 (2.00 calls, p95 230 ms), full-no-dense 0.797 (2.00 calls, p95 203 ms), full-router 0.790 (1.64 calls, p95 218 ms), full-rewrite 0.791 (2.00 calls, p95 206 ms)
  picked: full-router (swap: router instead of multi): R@5 0.79, MRR 0.78, nDCG@10 0.79, p95 218 ms, 1.64 LLM calls, $0.325 per 1,000 queries
  wrote pipeline_card.json (validated by PipelineCard on write and on read back)
  regression floors (measured - 0.03): full-router: R@5 >= 0.76, MRR >= 0.74, nDCG >= 0.75, calls <= 1.65, p95 <= 653 ms
                                  ci-numpy: R@5 >= 0.72, MRR >= 0.69, nDCG >= 0.71, calls <= 2.0, p95 <= 53 ms
  FROZE regression_thresholds.json (commit it; pytest reads it). Do not refreeze just to make a red test green.

== 10. Snowflake Cortex Search estimate (NOT run; SQL in snowflake_cortex_search_eval_note.md) ==
  index 1144 chunks, about 88,743 tokens: embedding about 0.0027 AI credits (arctic-embed-m-v1.5, 0.03 per 1M)
  serving about 3.9 MB (text + 768-dim vectors): about 0.024 AI credits per month while RESUMED (6.3 per GB-month)
  LLM steps with COMPLETE('llama3.1-8b') for 126 queries: about 30,531 tokens -> about 0.0040 AI credits
  plus X-Small warehouse time (AUTO_SUSPEND = 60, billed per second, 60 s minimum per resume). Suspend, then drop the service.

wrote eval_card.json, pipeline_card.json, failure_analysis.csv, results_ablation.csv, results_per_query.csv

$ pytest -q
15 passed in 26.52s
```

## What ran, and what did not (note)
Ran on the lesson box: queries_gen.py, then day49_pipeline_eval.py twice, first with system Python (numpy, pandas and pydantic only: the numpy LSA dense fallback and the lexical mock reranker), then the full run with --freeze-thresholds in a separate venv with all-MiniLM-L6-v2 and cross-encoder/ms-marco-MiniLM-L6-v2 (sentence-transformers 6.3.0, torch 2.15.0 CPU), plus pytest (15 passed, including both regression tests). Both runs used the deterministic MOCK LLM. The notes and queries are simulated; the mock's glossary was written while looking at the queries, so transform gains are optimistic; the floors were set on the same 126 queries (no held-out set). One query moves recall by 0.008 over 126, so treat gaps under about 0.02 as noise. Latency is local CPU time on a shared machine and changes between runs. Did not run: any real LLM call (no key on the lesson box, by design), so real latency and real token counts were not measured; any Snowflake query (no Snowflake connection or config on the lesson box). The Snowflake SQL and Python are reference only.

## Coming up: Days 50-55
Planned outline for Days 50-55 (details may shift):
- Day 50: grounded answer generation: an LLM answers from the retrieved chunks only, with citations to chunk ids, and says 'not found' when the chunks do not support an answer.
- Days 51-53: answer quality checks (faithfulness, citation accuracy), cost and latency habits, safety basics (PHI redaction, prompt injection in retrieved text).
- Day 54: mini project, a small RAG over simulated clinical documents with an evaluation and a cost log.
- Day 55: RAG continues: frameworks and Snowflake Cortex.

## Tomorrow (Day 50)
Grounded answer generation: take the chunks this pipeline retrieves and have an LLM write an answer that uses only those chunks and cites them by chunk id, with a 'not found in the notes' answer when the evidence is missing, plus a first check that every cited sentence is really supported.

## Printables
- Cheat sheet: `day49_v1_cheat_sheet.png`
- Infographic: `day49_v2_infographic.png`
- Code worksheet: `day49_v3_worksheet.png`
- Practice quiz: `day49_v4_quiz.png`
- PDF: `day49_lesson.pdf`

## Podcast script
(Audio: `day49_podcast.mp3`)

Welcome to day forty nine of the Data Analyst to Data Scientist plan. This is the capstone of week seven. All week you built retrieval parts one at a time: structured output with Pydantic, embeddings, vector search with a metadata filter, section aware chunking, hybrid search with reranking, and yesterday, query transformation. Today you put every part into one pipeline, and you build one test bench that can judge any version of it.

The first idea is the config. Every switch in the pipeline lives in one Pydantic model: which chunking, whether to filter by diagnosis, keyword search on or off, vectors on or off, which query transform, and which reranker. Because the model forbids unknown keys, a typo fails the moment you load the config, instead of quietly running a different pipeline. Today a misspelled setting, a rerank pool smaller than the top ten, and a pipeline with no search leg all failed loudly, which is exactly what you want.

The second idea is the eval harness. One function runs any config over all one hundred twenty six labeled questions and reports recall at five, mean reciprocal rank, and a new one, n D C G at ten. Reciprocal rank only cares about the first good chunk. N D C G gives credit for every good chunk near the top, with less credit the lower it sits. The harness also times each question, one at a time, and counts language model calls, tokens, and dollars per thousand queries.

Then you climbed a ladder. Vectors alone on fixed size chunks scored an n D C G of about point four four. Section aware chunks lifted it to point five. Adding keyword search with rank fusion took it to about point six five. The cross encoder reranker jumped it to about point seven six, and multi query reached point eight.

Now the surprising part. Ablations turn off one part at a time from the full pipeline. Removing keyword search, or going back to fixed chunks, cost about six points. But removing the diagnosis filter, the reranker, or the vectors changed almost nothing. That does not mean those parts are useless. It means they overlap. Once five parts are on, the sixth finds chunks the others already found.

The failure table explains more. Of the twenty eight worst questions, fifteen were cases where the right chunk was in the top ten before reranking, and the reranker pushed it down. Ten of those fell out of the top ten completely. It reads the user's raw words, like water pill or trouble getting words out, and it does not know the clinical terms. When the reranker read the language model's rewrite instead, the pipeline hit its best scores of the day, about point eight four on all three metrics. But that version needed three model calls per question and was too slow for the budget.

So how do you choose? You write the rule down first. Here it was: ninety fifth percentile latency under two hundred fifty milliseconds, at most two model calls, and then the cheapest config within one hundredth of the best score. That picked the router version, with an n D C G of about point seven nine, about one and a half model calls per question, and about a third of a dollar per thousand questions with the mock's token counts.

Last, you froze it. A pipeline card in JSON records the config, the data, the metrics by question type, known failures, and honest caveats, and Pydantic validates it. Regression floors sit three points below today's scores, and pytest reruns the frozen configs. One test even turns keyword search off on purpose, to prove the guard really fails. All fifteen tests passed.

Two honest notes. The language model was a mock, and its glossary was written while looking at these questions, so the transform gains are optimistic. And the floors were set on the same questions, so they guard against drops, they do not prove quality. Snowflake Cortex Search reference code is included, with an extra small warehouse and a sixty second auto suspend, but it was not run today.

Tomorrow, on day fifty, retrieval finally meets generation. You will take the chunks this pipeline finds and have a model write a grounded answer that cites them, and you will learn how to check that every sentence is really supported by a source. See you tomorrow.
