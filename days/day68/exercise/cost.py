"""Day 68: simulated model pricing, routing, semantic cache, and department budgets.

Prices are illustrative USD per 1 million tokens for teaching (same table as Day 66), not a provider quote.
"""
from __future__ import annotations

import re

PRICING = {  # tier: (input per 1M, output per 1M, base latency ms, ms per output token)
    "small": (0.15, 0.60, 250.0, 1.2),
    "medium": (0.80, 4.00, 600.0, 2.5),
    "frontier": (3.00, 15.00, 1200.0, 4.0),
}
CACHE_LOOKUP_USD = 0.000002
CACHE_LOOKUP_MS = 35.0
GUARD_MS = 4.0
RETRIEVAL_MS = 18.0
TOOL_MS = 45.0
TOOL_TIMEOUT_MS = 1400.0

COMPLEX_CATEGORIES = {"summary", "guideline", "risk"}


def call_cost(tier: str, input_tokens: int, output_tokens: int) -> float:
    pin, pout, _, _ = PRICING[tier]
    return (input_tokens * pin + output_tokens * pout) / 1_000_000


def call_latency(tier: str, output_tokens: int) -> float:
    _, _, base, per = PRICING[tier]
    return base + per * output_tokens


def route_tier(category: str) -> str:
    """Model routing: simple lookups go to the small tier, multi-fact answers to the medium tier."""
    return "medium" if category in COMPLEX_CATEGORIES else "small"


def normalize(query: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\- ]", " ", query.lower())).strip()


class SemanticCache:
    """Role- and department-scoped cache. A cached answer is only reused for the same role and
    department, so a clinician's answer can never be served to a billing analyst."""

    def __init__(self):
        self.store: dict[tuple, dict] = {}
        self.hits = 0
        self.lookups = 0

    @staticmethod
    def key(role: str, dept: str, query: str) -> tuple:
        return (role, dept, normalize(query))

    def get(self, role, dept, query):
        self.lookups += 1
        v = self.store.get(self.key(role, dept, query))
        if v is not None:
            self.hits += 1
        return v

    def put(self, role, dept, query, value):
        self.store[self.key(role, dept, query)] = value


class BudgetGovernor:
    """Per-department daily budget. Above the soft cap, complex queries are downgraded to the small
    tier; above the hard cap, non-critical queries get a templated answer with no model call."""

    def __init__(self, daily_budget_usd: float, soft: float = 0.80, hard: float = 1.00):
        self.daily_budget = daily_budget_usd
        self.soft, self.hard = soft, hard
        self.spend: dict[tuple, float] = {}
        self.downgrades = 0
        self.hard_blocks = 0

    def decide(self, day: int, dept: str, tier: str) -> tuple[str, str]:
        used = self.spend.get((day, dept), 0.0) / self.daily_budget
        if used >= self.hard:
            self.hard_blocks += 1
            return "template", "hard_cap"
        if used >= self.soft and tier != "small":
            self.downgrades += 1
            return "small", "soft_cap_downgrade"
        return tier, "within_budget"

    def charge(self, day: int, dept: str, usd: float):
        self.spend[(day, dept)] = self.spend.get((day, dept), 0.0) + usd
