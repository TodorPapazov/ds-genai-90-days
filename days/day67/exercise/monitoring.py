"""Day 67 production monitoring metrics for the clinical discharge assistant.

Daily metrics: request volume, latency p50 / p95, tool-call error rate, mean groundedness,
refusal rate, cost per request, thumbs-down rate, clinician correction rate.
Alert thresholds are set relative to the baseline window (days 1-7) plus absolute safety floors.
Simulated data only.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from simulated_production import BASELINE_DAYS, Request

ABSOLUTE = {
    "tool_error_rate_max": 0.05,
    "groundedness_min": 0.85,
    "refusal_rate_max": 0.08,
    "thumbs_down_rate_max": 0.18,
    "clinician_correction_rate_max": 0.15,
}
RELATIVE = {
    "latency_p95_factor": 1.30,
    "cost_per_request_factor": 1.25,
}


def _rate(num: int, den: int) -> float:
    return float(num) / den if den else 0.0


def window_metrics(reqs: List[Request]) -> Dict[str, float]:
    lat = [r.latency_ms for r in reqs]
    thumbs = [r for r in reqs if r.thumbs != "none"]
    reviewed = [r for r in reqs if r.clinician_reviewed]
    return {
        "requests": len(reqs),
        "latency_p50_ms": round(float(np.percentile(lat, 50)), 1) if lat else 0.0,
        "latency_p95_ms": round(float(np.percentile(lat, 95)), 1) if lat else 0.0,
        "tool_error_rate": round(_rate(sum(r.tool_errors for r in reqs), sum(r.tool_calls for r in reqs)), 4),
        "mean_groundedness": round(float(np.mean([r.groundedness for r in reqs])), 4) if reqs else 0.0,
        "refusal_rate": round(_rate(sum(r.refused for r in reqs), len(reqs)), 4),
        "cost_per_request_usd": round(float(np.mean([r.cost_usd for r in reqs])), 6) if reqs else 0.0,
        "total_cost_usd": round(float(sum(r.cost_usd for r in reqs)), 6),
        "thumbs_given": len(thumbs),
        "thumbs_down_rate": round(_rate(sum(r.thumbs == "down" for r in thumbs), len(thumbs)), 4),
        "clinician_reviewed": len(reviewed),
        "clinician_correction_rate": round(_rate(sum(r.clinician_corrected for r in reviewed), len(reviewed)), 4),
    }


def daily_metrics(reqs: List[Request]) -> List[Dict]:
    days = sorted({r.day for r in reqs})
    rows = []
    for d in days:
        m = window_metrics([r for r in reqs if r.day == d])
        m = {"day": d, **m}
        rows.append(m)
    return rows


def baseline_thresholds(reqs: List[Request]) -> Dict[str, float]:
    base = window_metrics([r for r in reqs if BASELINE_DAYS[0] <= r.day <= BASELINE_DAYS[1]])
    return {
        "baseline_latency_p95_ms": base["latency_p95_ms"],
        "latency_p95_alert_ms": round(base["latency_p95_ms"] * RELATIVE["latency_p95_factor"], 1),
        "baseline_cost_per_request_usd": base["cost_per_request_usd"],
        "cost_per_request_alert_usd": round(base["cost_per_request_usd"] * RELATIVE["cost_per_request_factor"], 6),
        **ABSOLUTE,
    }


def evaluate_alerts(day_row: Dict, th: Dict[str, float]) -> List[str]:
    alerts = []
    if day_row["latency_p95_ms"] > th["latency_p95_alert_ms"]:
        alerts.append("latency_p95")
    if day_row["tool_error_rate"] > th["tool_error_rate_max"]:
        alerts.append("tool_error_rate")
    if day_row["mean_groundedness"] < th["groundedness_min"]:
        alerts.append("groundedness")
    if day_row["refusal_rate"] > th["refusal_rate_max"]:
        alerts.append("refusal_rate")
    if day_row["cost_per_request_usd"] > th["cost_per_request_alert_usd"]:
        alerts.append("cost_per_request")
    if day_row["thumbs_down_rate"] > th["thumbs_down_rate_max"]:
        alerts.append("thumbs_down_rate")
    if day_row["clinician_correction_rate"] > th["clinician_correction_rate_max"]:
        alerts.append("clinician_correction_rate")
    return alerts
