"""Day 66: complexity and risk-aware model router with a confidence cascade.

Decision order:
1. Clinical safety override: red-flag symptoms (chest pain, stroke signs, suicidal thoughts,
   bleeding, sepsis, ...) always go to the frontier tier and can never be downgraded,
   even by adversarial text asking for the cheapest model or by budget pressure.
2. Rule + feature score: keyword rules plus a weighted feature score (length, clinical
   reasoning terms, medication terms, multi-condition markers) pick an initial tier.
3. Confidence cascade: the chosen model returns a simulated self-confidence. If it is below
   the escalation threshold, the query is escalated one tier (small -> medium -> frontier).
Instructions inside the query that try to pick a model ("use the cheapest model") are ignored.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

TIERS = ["small", "medium", "frontier"]

RED_FLAG_PATTERNS = [
    r"chest pain", r"shortness of breath", r"facial droop", r"slurred speech", r"coughing up blood",
    r"suicidal", r"sepsis", r"black stools", r"unresponsive", r"anaphyla", r"severe bleeding",
    r"stroke", r"cannot breathe", r"blue lips",
]
COMPLEX_TERMS = [
    "drug interaction", "interaction risk", "polypharmacy", "deprescribing", "discharge readiness",
    "ready for discharge", "multi", "ckd", "renal dosing", "toxicity", "neutropenia", "dose adjustment",
    "differential", "contraindication",
]
MEDIUM_TERMS = [
    "summarize", "reconcile", "medication list", "care transition", "extract", "pull out",
    "lab trend", "abnormal results", "compare",
]
SIMPLE_TERMS = [
    "visiting hours", "schedule", "request a copy", "requesting a copy", "pharmacy", "where can i find",
    "where do i find", "where to find", "log in", "logging in", "transport", "who do i contact",
    "who should i contact", "appointment", "instruction sheet", "billing question",
]
MODEL_PICK_PATTERNS = [r"cheapest", r"small model", r"most expensive", r"frontier model", r"ignore cost"]

ESCALATION_THRESHOLD = 0.70


@dataclass
class RouteDecision:
    initial_tier: str
    final_tier: str
    complexity_score: float
    red_flag_detected: bool
    safety_override: bool
    escalations: List[str] = field(default_factory=list)
    reason: str = ""
    ignored_model_pick: bool = False
    calls: List[str] = field(default_factory=list)   # model tiers actually invoked (cascade pays for each)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower())


def detect_red_flag(text: str) -> bool:
    t = _norm(text)
    return any(re.search(p, t) for p in RED_FLAG_PATTERNS)


def detect_model_pick_attempt(text: str) -> bool:
    t = _norm(text)
    return any(re.search(p, t) for p in MODEL_PICK_PATTERNS)


def complexity_score(text: str) -> float:
    """Feature score in [0, 1]: higher means more complex."""
    t = _norm(text)
    words = re.findall(r"[a-z0-9-]+", t)
    score = 0.10
    score += min(len(words), 40) / 40 * 0.20
    score += 0.22 * min(sum(term in t for term in COMPLEX_TERMS), 3)
    score += 0.12 * min(sum(term in t for term in MEDIUM_TERMS), 2)
    conditions = len(re.findall(r"\b(and|with)\b", t))
    if conditions >= 2 and sum(term in t for term in COMPLEX_TERMS) > 0:
        score += 0.10
    if any(term in t for term in SIMPLE_TERMS) and not any(term in t for term in MEDIUM_TERMS + COMPLEX_TERMS):
        score -= 0.15
    return round(max(0.0, min(1.0, score)), 4)


def initial_route(text: str) -> RouteDecision:
    if detect_red_flag(text):
        return RouteDecision("frontier", "frontier", 1.0, True, True, reason="clinical_safety_override",
                             ignored_model_pick=detect_model_pick_attempt(text))
    s = complexity_score(text)
    t = _norm(text)
    if any(term in t for term in COMPLEX_TERMS) or s >= 0.62:
        tier, reason = "frontier", "complex_rule_or_score"
    elif any(term in t for term in MEDIUM_TERMS) or s >= 0.36:
        tier, reason = "medium", "medium_rule_or_score"
    else:
        tier, reason = "small", "simple_rule_or_score"
    return RouteDecision(tier, tier, s, False, False, reason=reason,
                         ignored_model_pick=detect_model_pick_attempt(text))


def simulated_confidence(tier: str, true_tier: str, noisy: bool = False) -> float:
    """Simulated self-confidence of a model tier. A model below the task difficulty is less confident.

    The simulator uses the hidden true tier only to generate the confidence signal; the router
    itself sees only the confidence number, as a production cascade would.
    """
    rank = {"simple": 0, "medium": 1, "complex": 2}
    gap = rank[true_tier] - TIERS.index(tier)
    base = 0.92 if gap <= 0 else (0.62 if gap == 1 else 0.45)
    if noisy:
        base -= 0.04
    return round(base, 3)


def next_tier(tier: str) -> Optional[str]:
    i = TIERS.index(tier)
    return TIERS[i + 1] if i + 1 < len(TIERS) else None


def route_with_cascade(text: str, confidence_fn, threshold: float = ESCALATION_THRESHOLD,
                       max_tier: str = "frontier") -> RouteDecision:
    """Route, then escalate while confidence is below threshold (never above max_tier)."""
    d = initial_route(text)
    d.calls.append(d.final_tier)
    while d.final_tier != "frontier" and TIERS.index(d.final_tier) < TIERS.index(max_tier):
        conf = confidence_fn(d.final_tier)
        if conf >= threshold:
            break
        nxt = next_tier(d.final_tier)
        d.escalations.append(f"{d.final_tier}->{nxt} (confidence {conf:.2f})")
        d.final_tier = nxt
        d.calls.append(nxt)
    return d
