# Day 52: the cost and latency settings are Pydantic models, so a bad price card or serving config fails loudly.
#   ModelCard       list prices (USD per 1M input, cached input and output tokens) plus an ASSUMED latency model
#   ServingConfig   one way of serving the app: caches, semantic threshold + guard, context budget, output cap, routing
#   CostThresholds  the regression floors pytest checks; CostCard: the card you would show a reviewer
from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelCard(Strict):
    name: str
    role: Literal["small", "big", "judge"]
    usd_in_per_m: float = Field(gt=0)
    usd_cached_in_per_m: float = Field(ge=0)
    usd_out_per_m: float = Field(gt=0)
    base_s: float = Field(ge=0, description="ASSUMED time to first token, seconds")
    prefill_ms_per_tok: float = Field(ge=0)
    decode_ms_per_tok: float = Field(gt=0)

    @model_validator(mode="after")
    def cached_is_cheaper(self):
        if self.usd_cached_in_per_m > self.usd_in_per_m:
            raise ValueError("cached input price must not exceed the input price")
        return self

    def cost(self, prompt_tokens, completion_tokens, cached_tokens=0):
        """USD for one call. Cached prompt tokens are billed at the cached rate, the rest at the input rate."""
        cached = min(cached_tokens, prompt_tokens)
        return ((prompt_tokens - cached) * self.usd_in_per_m + cached * self.usd_cached_in_per_m
                + completion_tokens * self.usd_out_per_m) / 1e6


class ServingConfig(Strict):
    name: str
    exact_cache: bool = False
    versioned_keys: bool = True            # cache entries remember the note versions they were built from
    semantic_cache: bool = False
    sem_threshold: Optional[float] = Field(default=None, gt=0, le=1)
    entity_guard: bool = True              # numbers, negations and opposite words must match before a semantic hit
    context: Literal["k5", "k3", "trim"] = "k5"
    budget_tokens: Optional[int] = Field(default=None, ge=40, le=4000)
    max_output_tokens: int = Field(default=400, ge=16, le=4000)
    route: Literal["big", "small", "rules", "cascade", "cascade_judge"] = "big"
    accept_small_abstain: bool = False     # cascade: trust "not_found" from the small model (cheaper, riskier)
    static_prefix_first: bool = False      # put the static instructions before the variable context (provider prompt cache)

    @model_validator(mode="after")
    def consistent(self):
        if self.semantic_cache and self.sem_threshold is None:
            raise ValueError("semantic_cache needs sem_threshold")
        if self.context == "trim" and self.budget_tokens is None:
            raise ValueError("context='trim' needs budget_tokens")
        return self


class CostThresholds(Strict):
    config: str
    max_usd_per_1k: float = Field(gt=0)
    min_quality: float = Field(ge=0, le=1)
    max_wrong_hit_rate: float = Field(ge=0, le=1)
    min_hit_rate: float = Field(ge=0, le=1)
    max_p95_s: float = Field(gt=0)
    max_stale_hits: int = Field(ge=0)
    serving: Optional[ServingConfig] = None   # the config these floors were frozen for


class CostMetrics(Strict):
    config: str
    requests: int
    usd_per_1k: float
    llm_calls_per_request: float
    prompt_tokens_per_request: float
    mean_s: float
    p50_s: float
    p95_s: float
    hit_rate: float
    wrong_hit_rate: float
    stale_hits: int
    quality: float
    escalated_share: float


class CostCard(Strict):
    date: str
    data: str
    llm: str
    prices_checked: str
    models: list[ModelCard]
    ship: ServingConfig
    ladder: list[CostMetrics]
    thresholds: list[CostThresholds]
    caveats: list[str]
