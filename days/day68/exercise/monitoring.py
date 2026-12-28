"""Day 68: monitoring of the simulated production stream (daily metrics, alerts, input drift via PSI)."""
from __future__ import annotations

import numpy as np
import pandas as pd

ALERTS = {"tool_error_rate": 0.05, "groundedness": 0.85, "retrieval_support": 0.75, "latency_p95_factor": 1.30,
          "psi_floor": 0.25}


def psi(ref: pd.Series, cur: pd.Series) -> float:
    cats = sorted(set(ref) | set(cur))
    r = np.array([(ref == c).mean() for c in cats]) + 1e-4
    c_ = np.array([(cur == c).mean() for c in cats]) + 1e-4
    r, c_ = r / r.sum(), c_ / c_.sum()
    return float(np.sum((c_ - r) * np.log(c_ / r)))


def daily_metrics(log: pd.DataFrame, baseline_days=(1, 2, 3, 4)) -> tuple[pd.DataFrame, dict]:
    base = log[log["day"].isin(baseline_days)]
    base_p95 = float(np.percentile(base["latency_ms"], 95))
    base_cost = float(base["cost_usd"].mean())
    ref_intents = base["intent"].fillna(base["category"])
    base_psi = [psi(ref_intents, g["intent"].fillna(g["category"])) for _, g in base.groupby("day")]
    # PSI alert: calibrated from baseline noise (small daily samples make PSI jumpy), never below 0.25.
    psi_alert = max(ALERTS["psi_floor"], 2.0 * max(base_psi))
    th = {"latency_p95_alert_ms": round(ALERTS["latency_p95_factor"] * base_p95, 1),
          "tool_error_rate_alert": ALERTS["tool_error_rate"], "groundedness_floor": ALERTS["groundedness"],
          "retrieval_support_floor": ALERTS["retrieval_support"],
          "cost_per_request_alert_usd": round(1.25 * base_cost, 8), "intent_psi_alert": round(psi_alert, 4),
          "baseline_daily_intent_psi": [round(v, 4) for v in base_psi]}
    rows = []
    for day, g in log.groupby("day"):
        answered = g[g["status"].isin(["answered", "degraded"])]
        tool_calls = int(g["tool_called"].sum())
        row = {
            "day": int(day), "requests": int(len(g)),
            "latency_p50_ms": round(float(np.percentile(g["latency_ms"], 50)), 1),
            "latency_p95_ms": round(float(np.percentile(g["latency_ms"], 95)), 1),
            "tool_calls": tool_calls,
            "tool_error_rate": round(float(g["tool_error"].sum()) / tool_calls, 4) if tool_calls else 0.0,
            "mean_groundedness": round(float(answered["groundedness"].mean()), 4) if len(answered) else None,
            "refusal_rate": round(float(g["status"].isin(["blocked_injection", "denied_rbac", "denied_scope",
                                                           "blocked_write", "abstained"]).mean()), 4),
            "cost_per_request_usd": round(float(g["cost_usd"].mean()), 8),
            "cache_hit_rate": round(float(g["cache_hit"].mean()), 4),
            "mean_retrieval_support": round(float(answered["retrieval_support"].astype(float).mean()), 4)
            if len(answered) else None,
            "intent_psi_vs_baseline": round(psi(ref_intents, g["intent"].fillna(g["category"])), 4),
        }
        alerts = []
        if row["latency_p95_ms"] > th["latency_p95_alert_ms"]:
            alerts.append("latency_p95")
        if row["tool_error_rate"] > th["tool_error_rate_alert"]:
            alerts.append("tool_errors")
        if row["mean_groundedness"] is not None and row["mean_groundedness"] < th["groundedness_floor"]:
            alerts.append("groundedness")
        if row["mean_retrieval_support"] is not None and row["mean_retrieval_support"] < th["retrieval_support_floor"]:            alerts.append("retrieval_support")
        if row["cost_per_request_usd"] > th["cost_per_request_alert_usd"]:
            alerts.append("cost")
        if row["intent_psi_vs_baseline"] >= th["intent_psi_alert"]:
            alerts.append("input_drift")
        row["alerts"] = ";".join(alerts)
        rows.append(row)
    return pd.DataFrame(rows), th
