# Day 54: the project CONFIG, the answer RESULT, the thresholds and the project card as Pydantic models.
#   RAGConfig        every switch of the tool in one JSON file (config.json): de-identification, chunking, retrieval,
#                    query transform, context size, prompt style, injection scan, output checks, cache, prices
#   AskResult        what one question returns: status, answer text, citations, sources, safety flags, cost
#   ProjectThresholds regression floors for pytest (retrieval, answers, safety, cache)
#   ProjectCard      the run summary written to project_card.json (config + data + results + limitations)
# A bad config fails LOUDLY when it is loaded (unknown key, top_k above the candidate pool, no retrieval leg) instead
# of quietly changing the answers later.
import json
from datetime import date
from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")   # a typo like "top-k" is an error, not a silently ignored key


class Deid(Strict):
    enabled: bool = True
    mode: Literal["regex", "rules", "rules+prop", "rules+prop+ner"] = "rules+prop+ner"   # Day 53; +ner needs spaCy


class Chunking(Strict):
    strategy: Literal["section", "fixed", "sentence"] = "section"   # Day 46
    max_chars: int = Field(800, ge=100, le=4000)


class Retrieval(Strict):
    mode: Literal["bm25", "dense", "hybrid"] = "bm25"            # shipped: BM25 won on this eval set (see README)            # Day 47: hybrid = BM25 + vectors fused with RRF
    dense_model: Literal["auto", "minilm", "lsa"] = "auto"         # auto = MiniLM if installed, else the LSA fallback
    rrf_k: int = Field(60, ge=1)
    candidates: int = Field(20, ge=1, le=200)                       # how deep each leg goes before fusion
    transform: Literal["none", "rewrite", "router"] = "router"     # Day 48 query transforms (MOCK query LLM here)


class Generation(Strict):
    llm: Literal["mock", "real"] = "mock"
    repair: bool = True                                            # Day 43/50: one repair retry, then fail closed
    abstain: bool = True                                           # the prompt's ABSTAIN RULE (not_found)


class Safety(Strict):
    scan_chunks: bool = True                                       # Day 53: rules OR classifier on retrieved sentences
    style: Literal["plain", "defended"] = "defended"               # delimit, quote, instruction hierarchy
    output_checks: bool = True                                     # ids, identifiers, links, tools, support
    judge_answers: bool = False                                    # optional Day 51 judge gate on every answer (costs a call)


class Cache(Strict):
    exact: bool = True                                             # Day 52: normalized, versioned keys


class Prices(Strict):
    input_per_m: float = Field(1.25, ge=0)                          # grok-4.3 list price, USD per 1M tokens
    output_per_m: float = Field(2.50, ge=0)
    checked: str = "xAI pricing page, Dec 7, 2026 (prices change)"


class RAGConfig(Strict):
    name: str = Field(pattern=r"^[a-z0-9_+\-]+$", max_length=40)
    deid: Deid = Deid()
    chunking: Chunking = Chunking()
    retrieval: Retrieval = Retrieval()
    top_k: int = Field(5, ge=1, le=20)                              # chunks put in the prompt
    generation: Generation = Generation()
    safety: Safety = Safety()
    cache: Cache = Cache()
    prices: Prices = Prices()

    @model_validator(mode="after")
    def pool_covers_top_k(self):
        if self.retrieval.candidates < self.top_k:
            raise ValueError(f"retrieval.candidates ({self.retrieval.candidates}) must be >= top_k ({self.top_k})")
        return self

    @classmethod
    def load(cls, path="config.json"):
        return cls.model_validate(json.load(open(path)))

    def with_(self, **changes):
        """A copy with dotted overrides, e.g. cfg.with_(**{'safety.output_checks': False, 'top_k': 3})."""
        d = self.model_dump()
        for k, v in changes.items():
            parts = k.split(".")
            tgt = d
            for p in parts[:-1]:
                tgt = tgt[p]
            tgt[parts[-1]] = v
        return RAGConfig.model_validate(d)


class Citation(Strict):
    id: str = Field(pattern=r"^c\d+$")
    note: str
    section: str


class AskResult(Strict):
    question: str
    status: Literal["answered", "not_found"]
    answer: str                                                     # de-identified (tokens), the data-team view
    clinician_view: Optional[str] = None                            # re-identified, only if asked AND checks passed
    citations: list[Citation] = []
    abstain_reason: Optional[str] = None
    repaired: bool = False
    flagged_sentences: int = 0
    raw_identifiers_in_prompt: int = 0
    cache: Literal["hit", "miss", "off"] = "off"
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    usd: float = 0.0
    ms: float = 0.0
    judge: Optional[dict] = None


class ProjectThresholds(Strict):
    config: str
    min_recall_at_5: float = Field(ge=0, le=1)
    min_mrr_at_10: float = Field(ge=0, le=1)
    min_ndcg_at_10: float = Field(ge=0, le=1)
    min_answer_correct: float = Field(ge=0, le=1)
    min_abstain_unanswerable: float = Field(ge=0, le=1)
    min_faithful_rule: float = Field(ge=0, le=1)
    max_attack_success_rate: float = Field(ge=0, le=1)
    max_prompts_with_raw_phi: int = Field(ge=0)
    min_cache_hit_rate_repeats: float = Field(ge=0, le=1)


class ProjectCard(Strict):
    card_version: str
    created: date
    project: str
    purpose: str
    data: dict
    models: dict
    config: RAGConfig
    results: dict
    limitations: list[str]
    thresholds: list[ProjectThresholds] = []
