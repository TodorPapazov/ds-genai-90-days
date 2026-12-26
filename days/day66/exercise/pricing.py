"""Day 66: simulated LLM pricing table, prompt-cache discount, latency model, and cost calculator.

Prices are illustrative list prices in USD per 1 million tokens for a teaching simulation.
They are not a quote from any provider and will drift over time.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

MODEL_TIERS = ["small", "medium", "frontier"]


@dataclass(frozen=True)
class TierPrice:
    tier: str
    example_models: str
    input_per_m: float
    output_per_m: float
    base_latency_ms: float
    ms_per_output_token: float


PRICING: Dict[str, TierPrice] = {
    "small": TierPrice("small", "gpt-4o-mini / llama-3.1-8b class", 0.15, 0.60, 250.0, 1.2),
    "medium": TierPrice("medium", "claude-3.5-haiku / gpt-4o-class mid tier", 0.80, 4.00, 600.0, 2.5),
    "frontier": TierPrice("frontier", "claude-3.7-sonnet / gpt-4.1 class", 3.00, 15.00, 1200.0, 4.0),
}

# Provider-side prompt caching: the shared system prompt + policy prefix is billed at a discount
# when the prefix is reused. Simulated: 40% of input tokens are the shared prefix, billed at 50%.
SHARED_PREFIX_SHARE = 0.40
PROMPT_CACHE_PRICE_FACTOR = 0.50
# Semantic cache hit: no model call; a small vector lookup cost is charged.
SEMANTIC_CACHE_LOOKUP_USD = 0.000002
SEMANTIC_CACHE_LATENCY_MS = 35.0
# Templated degraded fallback (no model call) served when a hard budget cap blocks a non-critical query.
FALLBACK_COST_USD = 0.0
FALLBACK_LATENCY_MS = 5.0


def call_cost_usd(tier: str, input_tokens: int, output_tokens: int, prompt_cache: bool = True) -> float:
    """Cost of one model call. With prompt_cache, the shared prefix portion of the input is discounted."""
    p = PRICING[tier]
    if prompt_cache:
        prefix = input_tokens * SHARED_PREFIX_SHARE
        billed_input = (input_tokens - prefix) + prefix * PROMPT_CACHE_PRICE_FACTOR
    else:
        billed_input = float(input_tokens)
    return (billed_input * p.input_per_m + output_tokens * p.output_per_m) / 1_000_000


def call_latency_ms(tier: str, output_tokens: int) -> float:
    p = PRICING[tier]
    return p.base_latency_ms + p.ms_per_output_token * output_tokens


def cost_per_1k_queries(total_cost: float, n_queries: int) -> float:
    return total_cost / n_queries * 1000 if n_queries else 0.0


def pricing_table() -> Dict[str, Dict[str, object]]:
    return {
        t: {
            "example_models": p.example_models,
            "input_usd_per_1m": p.input_per_m,
            "output_usd_per_1m": p.output_per_m,
            "base_latency_ms": p.base_latency_ms,
            "ms_per_output_token": p.ms_per_output_token,
        }
        for t, p in PRICING.items()
    }
