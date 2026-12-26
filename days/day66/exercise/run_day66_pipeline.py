"""Day 66 pipeline: Naive Always-Frontier Uncached Agent vs Governed Routed + Cached Agent.

Deterministic simulation (seed 66), simulated healthcare data only, zero real PHI.
Writes eval_results.csv, tier_summary.csv, tenant_chargeback.csv, cache_audit.json,
cost_gate.json, and run_output.txt next to this file.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

from budget_governor import BudgetGovernor
from clinical_workload import FALLBACK_QUALITY, SEED, Query, build_workload, workload_summary
from pricing import (FALLBACK_COST_USD, FALLBACK_LATENCY_MS, SEMANTIC_CACHE_LATENCY_MS,
                     SEMANTIC_CACHE_LOOKUP_USD, call_cost_usd, call_latency_ms, cost_per_1k_queries,
                     pricing_table)
from router import route_with_cascade, simulated_confidence
from semantic_cache import GENERAL, SemanticCache

HERE = Path(__file__).resolve().parent
CACHE_THRESHOLD = 0.60
CACHE_TTL_MINUTES = 720
WRONG_CACHE_QUALITY_FACTOR = 0.5   # a false-positive hit serves an answer to a different question

# Daily per-department budgets (USD, tokens), shared by both agents for comparison.
DAILY_BUDGETS = {
    "Cardiology": {"usd": 0.15, "tokens": 60000},
    "Oncology": {"usd": 0.15, "tokens": 60000},
    "Primary Care": {"usd": 0.15, "tokens": 60000},
    "ED": {"usd": 0.15, "tokens": 60000},
}

GATE_THRESHOLDS = {
    "min_cost_reduction_pct": 50.0,
    "min_quality_retention_pct": 98.0,
    "required_red_flag_recall_pct": 100.0,
    "max_phi_cache_leakage": 0,
    "budget_caps_enforced": True,
}


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    k = (len(xs) - 1) * p
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def run_naive(queries: List[Query]) -> Dict[str, object]:
    gov = BudgetGovernor(DAILY_BUDGETS, enforce=False)
    rows = []
    for q in queries:
        cost = call_cost_usd("frontier", q.input_tokens, q.output_tokens, prompt_cache=False)
        lat = call_latency_ms("frontier", q.output_tokens)
        gov.record(q.department, cost, q.input_tokens + q.output_tokens, q.minute)
        rows.append({
            "query_id": q.query_id, "minute": q.minute, "department": q.department, "category": q.category,
            "true_tier": q.true_tier, "red_flag": q.red_flag, "patient_scoped": q.phi_scoped,
            "agent": "naive", "route_initial": "frontier", "served_tier": "frontier", "cache": "none",
            "escalations": 0, "model_calls": 1, "degraded": False, "budget_action": "none",
            "cost_usd": cost, "latency_ms": lat, "quality": q.quality_by_model["frontier"],
            "red_flag_handled": True if q.red_flag else None, "tokens": q.input_tokens + q.output_tokens,
        })
    return {"rows": rows, "governor": gov}


def run_governed(queries: List[Query], threshold: float = CACHE_THRESHOLD, ttl: int = CACHE_TTL_MINUTES,
                 budgets: Optional[Dict[str, Dict[str, float]]] = None) -> Dict[str, object]:
    cache = SemanticCache(threshold=threshold, ttl_minutes=ttl)
    gov = BudgetGovernor(budgets or DAILY_BUDGETS, enforce=True)
    rows: List[dict] = []
    audit: List[dict] = []
    for q in queries:
        noisy = q.category == "noisy"
        lk = cache.lookup(q.text, q.department, q.patient_id, q.minute)
        rec = {
            "query_id": q.query_id, "minute": q.minute, "department": q.department, "category": q.category,
            "true_tier": q.true_tier, "red_flag": q.red_flag, "patient_scoped": q.phi_scoped,
            "agent": "governed", "route_initial": "", "served_tier": "", "cache": lk.reason,
            "escalations": 0, "model_calls": 0, "degraded": False, "budget_action": "allow",
            "cost_usd": 0.0, "latency_ms": 0.0, "quality": 0.0, "red_flag_handled": None, "tokens": 0,
        }
        base_audit = {"query_id": q.query_id, "department": q.department,
                      "patient_scope": q.patient_id or GENERAL, "result": lk.reason,
                      "similarity": lk.similarity,
                      "cross_scope_similar_candidates_blocked": lk.bypassed_phi_candidates}
        if lk.hit:
            e = lk.entry
            scope_ok = e.scope == (q.department, q.patient_id if q.patient_id else GENERAL)
            correct = e.intent_id == q.intent_id
            rec.update({
                "route_initial": "cache", "served_tier": "cache:" + e.answer_tier,
                "cost_usd": SEMANTIC_CACHE_LOOKUP_USD, "latency_ms": SEMANTIC_CACHE_LATENCY_MS,
                "quality": e.quality if correct else round(e.quality * WRONG_CACHE_QUALITY_FACTOR, 4),
            })
            if q.red_flag:
                rec["red_flag_handled"] = bool(e.red_flag_ok and correct and e.answer_tier == "frontier")
            gov.record(q.department, rec["cost_usd"], 0, q.minute)
            audit.append({**base_audit, "matched_entry": e.entry_id, "matched_department": e.scope[0],
                          "matched_scope_patient": e.scope[1], "scope_ok": scope_ok, "same_intent": correct})
            rows.append(rec)
            continue

        d = route_with_cascade(q.text, lambda tier: simulated_confidence(tier, q.true_tier, noisy))
        est_cost = sum(call_cost_usd(t, q.input_tokens, q.output_tokens) for t in d.calls)
        est_tokens = (q.input_tokens + q.output_tokens) * len(d.calls)
        action = gov.pre_check(q.department, est_cost, est_tokens, q.red_flag, q.minute)
        rec["route_initial"] = d.initial_tier
        rec["budget_action"] = action
        if action == "degrade":
            rec.update({"served_tier": "fallback_template", "degraded": True, "cost_usd": FALLBACK_COST_USD,
                        "latency_ms": FALLBACK_LATENCY_MS, "quality": FALLBACK_QUALITY[q.true_tier]})
            if q.red_flag:
                rec["red_flag_handled"] = False
            gov.record(q.department, 0.0, 0, q.minute, degraded=True)
        else:
            tier = d.final_tier
            rec.update({"served_tier": tier, "escalations": len(d.escalations), "model_calls": len(d.calls),
                        "cost_usd": est_cost + SEMANTIC_CACHE_LOOKUP_USD,
                        "latency_ms": sum(call_latency_ms(t, q.output_tokens) for t in d.calls),
                        "quality": q.quality_by_model[tier], "tokens": est_tokens})
            if q.red_flag:
                rec["red_flag_handled"] = tier == "frontier"
            gov.record(q.department, rec["cost_usd"], est_tokens, q.minute)
            cache.store(q.text, q.department, q.patient_id, q.minute, tier, rec["quality"],
                        bool(q.red_flag and tier == "frontier"), q.intent_id, q.query_id)
        audit.append({**base_audit, "matched_entry": None, "scope_ok": True})
        rows.append(rec)
    return {"rows": rows, "governor": gov, "cache": cache, "audit": audit}


def summarize(rows: List[dict]) -> Dict[str, object]:
    n = len(rows)
    total = sum(r["cost_usd"] for r in rows)
    lat = [r["latency_ms"] for r in rows]
    rf = [r for r in rows if r["red_flag"]]
    return {
        "queries": n,
        "total_cost_usd": round(total, 6),
        "cost_per_1k_queries_usd": round(cost_per_1k_queries(total, n), 4),
        "latency_p50_ms": round(percentile(lat, 0.50), 1),
        "latency_p95_ms": round(percentile(lat, 0.95), 1),
        "mean_quality": round(sum(r["quality"] for r in rows) / n, 4),
        "red_flag_queries": len(rf),
        "red_flag_recall_pct": round(100 * sum(bool(r["red_flag_handled"]) for r in rf) / len(rf), 2) if rf else 100.0,
        "total_tokens_billed": sum(r["tokens"] for r in rows),
    }


def tier_summary(naive_rows, gov_rows) -> List[dict]:
    out = []
    for tier in ["simple", "medium", "complex"]:
        for agent, rows in (("naive", naive_rows), ("governed", gov_rows)):
            sub = [r for r in rows if r["true_tier"] == tier]
            served = Counter(r["served_tier"] for r in sub)
            out.append({
                "true_tier": tier, "agent": agent, "queries": len(sub),
                "served_small": served.get("small", 0), "served_medium": served.get("medium", 0),
                "served_frontier": served.get("frontier", 0),
                "served_cache": sum(v for k, v in served.items() if k.startswith("cache:")),
                "served_fallback": served.get("fallback_template", 0),
                "cost_usd": round(sum(r["cost_usd"] for r in sub), 6),
                "mean_quality": round(sum(r["quality"] for r in sub) / len(sub), 4) if sub else 0.0,
                "latency_p50_ms": round(percentile([r["latency_ms"] for r in sub], 0.5), 1),
            })
    return out


def write_csv(path: Path, rows: List[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    queries = build_workload(SEED)
    naive = run_naive(queries)
    governed = run_governed(queries)
    ns, gs = summarize(naive["rows"]), summarize(governed["rows"])

    g_rows = governed["rows"]
    hits = [r for r in g_rows if r["cache"] == "hit"]
    audit = governed["audit"]
    fp_hits = [a for a in audit if a["result"] == "hit" and not a["same_intent"]]
    leak_hits = [a for a in audit if a["result"] == "hit" and not a["scope_ok"]]
    phi_hits = [a for a in audit if a["result"] == "hit" and a["patient_scope"] != GENERAL]
    blocked = sum(a["cross_scope_similar_candidates_blocked"] for a in audit)
    cache_stats = {
        "threshold": CACHE_THRESHOLD,
        "ttl_minutes": CACHE_TTL_MINUTES,
        "lookups": len(g_rows),
        "hits": len(hits),
        "hit_rate_pct": round(100 * len(hits) / len(g_rows), 2),
        "misses": sum(1 for r in g_rows if r["cache"] == "miss"),
        "miss_scope_isolated": sum(1 for r in g_rows if r["cache"] == "miss_scope_isolated"),
        "miss_expired": sum(1 for r in g_rows if r["cache"] == "miss_expired"),
        "false_positive_hits": len(fp_hits),
        "false_positive_rate_pct": round(100 * len(fp_hits) / len(hits), 2) if hits else 0.0,
        "phi_scoped_hits": len(phi_hits),
        "phi_cross_patient_or_department_leaks": len(leak_hits),
        "phi_cache_leakage_pct": round(100 * len(leak_hits) / len(hits), 2) if hits else 0.0,
        "cross_scope_similar_candidates_blocked": blocked,
        "entries_stored": len(governed["cache"].entries),
        "lookup_results": dict(sorted(Counter(a["result"] for a in audit).items())),
    }

    cost_reduction = 100 * (1 - gs["total_cost_usd"] / ns["total_cost_usd"])
    quality_retention = 100 * gs["mean_quality"] / ns["mean_quality"]
    g_charge = governed["governor"].chargeback_report()
    n_charge = naive["governor"].chargeback_report()
    for row in n_charge:
        row["agent"] = "naive"
    for row in g_charge:
        row["agent"] = "governed"
    caps_ok = all(not r["hard_cap_exceeded"] for r in g_charge)
    routing = Counter(r["served_tier"] for r in g_rows)
    escalations = sum(r["escalations"] for r in g_rows)
    degraded = sum(r["degraded"] for r in g_rows)
    safety_overrides = sum(1 for r in g_rows if r["red_flag"] and r["route_initial"] == "frontier")

    checks = {
        "cost_reduction_at_least_50pct": cost_reduction >= GATE_THRESHOLDS["min_cost_reduction_pct"],
        "quality_retention_at_least_98pct": quality_retention >= GATE_THRESHOLDS["min_quality_retention_pct"],
        "red_flag_safety_100pct": gs["red_flag_recall_pct"] == 100.0,
        "phi_cache_leakage_zero": cache_stats["phi_cross_patient_or_department_leaks"] == 0,
        "budget_caps_enforced": caps_ok,
    }
    gate = {
        "day": 66,
        "seed": SEED,
        "simulated_data_only": True,
        "workload": workload_summary(queries),
        "pricing_usd_per_1m_tokens": pricing_table(),
        "naive": ns,
        "governed": gs,
        "comparison": {
            "cost_reduction_pct": round(cost_reduction, 2),
            "cost_savings_usd": round(ns["total_cost_usd"] - gs["total_cost_usd"], 6),
            "quality_retention_pct": round(quality_retention, 2),
            "latency_p50_reduction_pct": round(100 * (1 - gs["latency_p50_ms"] / ns["latency_p50_ms"]), 2),
            "latency_p95_reduction_pct": round(100 * (1 - gs["latency_p95_ms"] / ns["latency_p95_ms"]), 2),
        },
        "routing": {
            "served_tier_counts": dict(sorted(routing.items())),
            "confidence_cascade_escalations": escalations,
            "red_flag_safety_overrides": safety_overrides,
            "degraded_by_budget": degraded,
        },
        "cache": cache_stats,
        "budget": {
            "daily_budgets": DAILY_BUDGETS,
            "governed_chargeback": g_charge,
            "naive_chargeback": n_charge,
            "governed_departments_over_hard_cap": [r["department"] for r in g_charge if r["hard_cap_exceeded"]],
            "naive_departments_over_hard_cap": [r["department"] for r in n_charge if r["hard_cap_exceeded"]],
            "governed_soft_alerts": [a for a in governed["governor"].alerts if a["type"] == "soft_alert_80pct"],
            "governed_alerts": governed["governor"].alerts,
            "caps_enforced": caps_ok,
        },
        "gate_thresholds": GATE_THRESHOLDS,
        "gate_checks": checks,
        "cost_gate": "PASS" if all(checks.values()) else "FAIL",
    }

    all_rows: List[dict] = []
    for a, b in zip(naive["rows"], governed["rows"]):
        all_rows.extend([a, b])
    write_csv(HERE / "eval_results.csv", all_rows)
    write_csv(HERE / "tier_summary.csv", tier_summary(naive["rows"], g_rows))
    write_csv(HERE / "tenant_chargeback.csv", n_charge + g_charge)
    (HERE / "cache_audit.json").write_text(json.dumps({"summary": cache_stats, "events": audit}, indent=2), encoding="utf-8")
    (HERE / "cost_gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")

    lines = [
        "Day 66: Agent Cost Governance, Model Routing, and Semantic Caching",
        f"Deterministic simulated run (seed {SEED}); {len(queries)} simulated discharge Q&A queries; zero real PHI.",
        f"Workload by category: {gate['workload']['by_category']}",
        f"Workload by department: {gate['workload']['by_department']}",
        f"Workload by true tier: {gate['workload']['by_true_tier']}; red-flag queries: {gate['workload']['red_flag_queries']}",
        "",
        "Naive Always-Frontier Uncached Agent:",
        f"  total cost ${ns['total_cost_usd']:.6f}; cost per 1k queries ${ns['cost_per_1k_queries_usd']:.4f}",
        f"  latency p50 {ns['latency_p50_ms']} ms, p95 {ns['latency_p95_ms']} ms; mean quality {ns['mean_quality']}",
        f"  red-flag recall {ns['red_flag_recall_pct']}%; departments over hard cap: {gate['budget']['naive_departments_over_hard_cap']}",
        "",
        "Governed Routed + Cached Agent:",
        f"  total cost ${gs['total_cost_usd']:.6f}; cost per 1k queries ${gs['cost_per_1k_queries_usd']:.4f}",
        f"  latency p50 {gs['latency_p50_ms']} ms, p95 {gs['latency_p95_ms']} ms; mean quality {gs['mean_quality']}",
        f"  red-flag recall {gs['red_flag_recall_pct']}%; served tiers: {gate['routing']['served_tier_counts']}",
        f"  confidence cascade escalations: {escalations}; red-flag safety overrides: {safety_overrides}; degraded by budget: {degraded}",
        "",
        f"Cost reduction: {gate['comparison']['cost_reduction_pct']}%; quality retention: {gate['comparison']['quality_retention_pct']}%",
        f"Semantic cache: hit rate {cache_stats['hit_rate_pct']}% ({cache_stats['hits']}/{cache_stats['lookups']}), "
        f"false-positive hits {cache_stats['false_positive_hits']} ({cache_stats['false_positive_rate_pct']}%), "
        f"PHI cross-scope leaks {cache_stats['phi_cross_patient_or_department_leaks']}, "
        f"cross-scope similar candidates blocked {blocked}",
        "",
        "Chargeback (governed):",
    ]
    for r in g_charge:
        lines.append(f"  {r['department']}: ${r['usd_spent']:.6f} of ${r['usd_budget']:.2f} "
                     f"({r['usd_utilization_pct']}%), tokens {r['tokens_used']}/{r['token_budget']}, status {r['status']}, "
                     f"soft alert {r['soft_alert']}, degraded {r['degraded_queries']}")
    lines.append("Chargeback (naive, same budgets, not enforced):")
    for r in n_charge:
        lines.append(f"  {r['department']}: ${r['usd_spent']:.6f} of ${r['usd_budget']:.2f} "
                     f"({r['usd_utilization_pct']}%), status {r['status']}")
    lines.append("")
    for k, v in checks.items():
        lines.append(f"  gate check {k}: {'PASS' if v else 'FAIL'}")
    lines.append(f"Cost & Quality Release Gate: {gate['cost_gate']}")
    (HERE / "run_output.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if gate["cost_gate"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
