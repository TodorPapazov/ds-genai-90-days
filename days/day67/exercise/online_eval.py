"""Day 67 online evaluation: shadow evaluation, sampled mock LLM-as-judge, canary comparison.

- Shadow evaluation: the candidate answers a copy of sampled production requests; users never see
  the shadow answer. Compare candidate vs served groundedness on the same requests (paired).
- Sampled LLM-as-judge: a deterministic mock judge scores a sample of served answers. We check
  judge agreement with the simulation truth before trusting it.
- Canary comparison: from day 12, 20% of traffic is served by the candidate. Compare canary vs
  stable on groundedness (Welch t-test), tool errors, latency, and cost, then apply decision rules.
Simulated data only.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
from scipy import stats

from simulated_production import CANARY_DAY, Request

SHADOW_MIN_GAIN = 0.02
JUDGE_MIN_CORRELATION = 0.80
JUDGE_MAX_MAE = 0.05
CANARY_ALPHA = 0.05
CANARY_LATENCY_TOLERANCE = 1.20


def shadow_eval(reqs: List[Request], start_day: int = 1, end_day: int = 14) -> Dict:
    rows = [r for r in reqs if r.shadow_evaluated and start_day <= r.day <= end_day and r.variant == "stable"]
    if len(rows) < 2:
        return {"pairs": len(rows)}
    served = np.array([r.groundedness for r in rows])
    shadow = np.array([r.shadow_groundedness for r in rows])
    diff = shadow - served
    t = stats.ttest_rel(shadow, served)
    gain = float(diff.mean())
    return {
        "window_days": [start_day, end_day],
        "pairs": len(rows),
        "served_mean_groundedness": round(float(served.mean()), 4),
        "shadow_candidate_mean_groundedness": round(float(shadow.mean()), 4),
        "mean_gain": round(gain, 4),
        "candidate_better_share": round(float((diff > 0).mean()), 4),
        "paired_t_p_value": float(t.pvalue),
        "recommendation": "promote_candidate_to_canary" if gain >= SHADOW_MIN_GAIN and t.pvalue < CANARY_ALPHA
        else "keep_current",
    }


def judge_eval(reqs: List[Request]) -> Dict:
    rows = [r for r in reqs if r.judge_sampled]
    truth = np.array([r.groundedness for r in rows])
    judge = np.array([r.judge_groundedness for r in rows])
    corr = float(np.corrcoef(truth, judge)[0, 1]) if len(rows) > 2 else 0.0
    mae = float(np.mean(np.abs(truth - judge))) if len(rows) else 0.0
    daily = []
    for d in sorted({r.day for r in reqs}):
        ds = [r.judge_groundedness for r in rows if r.day == d]
        daily.append({"day": d, "judged": len(ds),
                      "judge_mean_groundedness": round(float(np.mean(ds)), 4) if ds else None})
    base = [x["judge_mean_groundedness"] for x in daily if x["day"] <= 7 and x["judge_mean_groundedness"] is not None]
    base_mean = float(np.mean(base))
    first_drop = next((x["day"] for x in daily if x["day"] > 7 and x["judge_mean_groundedness"] is not None
                       and x["judge_mean_groundedness"] < base_mean - 0.05), None)
    return {
        "sampled": len(rows),
        "sample_share": round(len(rows) / len(reqs), 4) if reqs else 0.0,
        "judge_truth_correlation": round(corr, 4),
        "judge_mae": round(mae, 4),
        "judge_trusted": bool(corr >= JUDGE_MIN_CORRELATION and mae <= JUDGE_MAX_MAE),
        "baseline_judge_mean": round(base_mean, 4),
        "first_day_judge_drop_over_0_05": first_drop,
        "daily": daily,
    }


def _welch(a: List[float], b: List[float]):
    return stats.ttest_ind(a, b, equal_var=False)


def canary_comparison(reqs: List[Request]) -> Dict:
    win = [r for r in reqs if r.day >= CANARY_DAY]
    can = [r for r in win if r.variant == "canary"]
    stb = [r for r in win if r.variant == "stable"]
    cg = [r.groundedness for r in can]
    sg = [r.groundedness for r in stb]
    t = _welch(cg, sg)
    c_err = sum(r.tool_errors for r in can) / max(1, sum(r.tool_calls for r in can))
    s_err = sum(r.tool_errors for r in stb) / max(1, sum(r.tool_calls for r in stb))
    c_p95 = float(np.percentile([r.latency_ms for r in can], 95))
    s_p95 = float(np.percentile([r.latency_ms for r in stb], 95))
    c_ref = float(np.mean([r.refused for r in can]))
    s_ref = float(np.mean([r.refused for r in stb]))
    gain = float(np.mean(cg) - np.mean(sg))
    checks = {
        "groundedness_gain_significant": bool(gain > 0 and t.pvalue < CANARY_ALPHA),
        "tool_error_rate_not_worse": bool(c_err <= s_err + 0.02),
        "latency_p95_within_tolerance": bool(c_p95 <= s_p95 * CANARY_LATENCY_TOLERANCE),
        "refusal_rate_not_worse": bool(c_ref <= s_ref + 0.03),
    }
    if all(checks.values()):
        decision = "promote_canary"
    elif not checks["tool_error_rate_not_worse"] or not checks["latency_p95_within_tolerance"] or gain < 0:
        decision = "rollback_canary"
    else:
        decision = "extend_canary"
    return {
        "window_days": [CANARY_DAY, max(r.day for r in reqs)],
        "canary_requests": len(can),
        "stable_requests": len(stb),
        "canary_share": round(len(can) / len(win), 4) if win else 0.0,
        "canary_mean_groundedness": round(float(np.mean(cg)), 4),
        "stable_mean_groundedness": round(float(np.mean(sg)), 4),
        "groundedness_gain": round(gain, 4),
        "welch_p_value": float(t.pvalue),
        "canary_tool_error_rate": round(c_err, 4),
        "stable_tool_error_rate": round(s_err, 4),
        "canary_latency_p95_ms": round(c_p95, 1),
        "stable_latency_p95_ms": round(s_p95, 1),
        "canary_refusal_rate": round(c_ref, 4),
        "stable_refusal_rate": round(s_ref, 4),
        "canary_cost_per_request_usd": round(float(np.mean([r.cost_usd for r in can])), 6),
        "stable_cost_per_request_usd": round(float(np.mean([r.cost_usd for r in stb])), 6),
        "checks": checks,
        "decision": decision,
    }
