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
