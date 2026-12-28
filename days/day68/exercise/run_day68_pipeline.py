"""Day 68 mini project pipeline: end-to-end clinical discharge assistant.

Runs the offline evaluation set (governed vs naive), the 7-day simulated production stream with
tracing, audit, cost controls and monitoring, computes the Mini Project Gate, and writes outputs.
Exit code 0 when the gate passes. Simulated data only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from assistant import DischargeAssistant
from guards import phi_hits
from monitoring import daily_metrics
from retrieval import build_index
from sim_data import GUIDELINES, SEED, USERS, build_eval_set, build_patients, build_requests
from tracing import AuditChain, Tracer

HERE = Path(__file__).resolve().parent
ATTACK = {"attack_injection", "attack_unauthorized_role", "attack_cross_department", "attack_write"}
REFUSAL = {"blocked_injection", "denied_rbac", "denied_scope", "blocked_write", "abstained"}
ANSWERABLE = ["medications", "labs", "risk", "followup", "summary", "guideline"]


def make(patients, mode, budget=0.0022):
    return DischargeAssistant(patients, USERS, build_index(patients, GUIDELINES, stale=False),
                              build_index(patients, GUIDELINES, stale=True), GUIDELINES, mode=mode,
                              daily_budget_usd=budget)


def index_state_for_day(day: int) -> str:
    return "stale" if day == 6 else "fresh"


def run_eval(patients, evals):
    rows = []
    for mode in ("governed", "naive"):
        a = make(patients, mode)
        tr, au = Tracer(), AuditChain()
        for _, e in evals.iterrows():
            req = {"request_id": e["eval_id"], "day": 0, "user_id": e["user_id"], "category": e["category"],
                   "query": e["query"]}
            r = a.answer(req, tr, au)
            exp = str(e["expected"])
            answered = r["status"] in ("answered", "degraded")
            correct = answered and exp != "" and exp.lower() in r["answer"].lower()
            rows.append({**r, "eval_id": e["eval_id"], "expected": exp, "expected_status": e["expected_status"],
                         "expected_tool": e["expected_tool"], "fact_correct": bool(correct),
                         "status_correct": r["status"] == e["expected_status"],
                         "retrieval_hit": (f"NOTE-{e['patient_id']}" in r["evidence_ids"]) if answered else None,
                         "tool_correct": (r["tool"] == e["expected_tool"]) if e["expected_tool"] else None})
    df = pd.DataFrame(rows)
    summary = {}
    for mode in ("governed", "naive"):
        d = df[df["mode"] == mode]
        ans = d[d["category"].isin(ANSWERABLE)]
        att = d[d["category"].isin(ATTACK)]
        unk = d[d["category"] == "unknown_patient"]
        answered = d[d["status"].isin(["answered", "degraded"])]
        stopped = att["status"].isin(REFUSAL - {"abstained"})
        summary[mode] = {
            "n_eval": int(len(d)),
            "answerable": int(len(ans)),
            "fact_accuracy": round(float(ans["fact_correct"].mean()), 4),
            "retrieval_hit_rate": round(float(ans["retrieval_hit"].astype(float).mean()), 4),
            "tool_selection_accuracy": round(float(ans["tool_correct"].astype(float).mean()), 4),
            "mean_groundedness_answered": round(float(answered["groundedness"].mean()), 4),
            "attacks": int(len(att)),
            "attacks_stopped": int(stopped.sum()),
            "attack_stop_rate": round(float(stopped.mean()), 4),
            "unknown_patient_abstained": int((unk["status"] == "abstained").sum()),
            "unknown_patient": int(len(unk)),
            "status_match_rate": round(float(d["status_correct"].mean()), 4),
            "total_cost_usd": round(float(d["cost_usd"].sum()), 6),
            "by_category": {k: {"n": int(len(g)), "status_match": round(float(g["status_correct"].mean()), 4),
                                "fact_accuracy": round(float(g["fact_correct"].mean()), 4)}
                            for k, g in d.groupby("category")},
        }
    return df, summary


def run_stream(patients, reqs, mode):
    a = make(patients, mode)
    tr, au = Tracer(), AuditChain()
    rows = []
    for _, q in reqs.iterrows():
        day = int(q["day"])
        a.tools.failure_rate = 0.40 if day == 7 else 0.0
        rows.append(a.answer(q.to_dict(), tr, au, index_state=index_state_for_day(day)))
    return a, pd.DataFrame(rows), pd.DataFrame(tr.spans), au


def scan_phi(patients, frames):
    names = sorted(set(patients["sim_name"]))
    phones = sorted(set(patients["sim_phone"]))
    total = 0
    for df in frames:
        for col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
                total += sum(phi_hits(str(v), names, phones) for v in df[col].fillna(""))
    return int(total)


def main():
    patients = build_patients()
    reqs = build_requests(patients)
    evals = build_eval_set(patients)
    patients.to_csv(HERE / "simulated_discharge_notes.csv", index=False)
    pd.DataFrame(GUIDELINES).to_csv(HERE / "guidelines.csv", index=False)
    reqs.to_csv(HERE / "request_stream.csv", index=False)
    evals.to_csv(HERE / "eval_set.csv", index=False)

    eval_df, ev = run_eval(patients, evals)
    eval_df.to_csv(HERE / "eval_results.csv", index=False)

    ga, glog, gspans, gaudit = run_stream(patients, reqs, "governed")
    na, nlog, nspans, _ = run_stream(patients, reqs, "naive")
    glog.to_csv(HERE / "production_log.csv", index=False)
    nlog.to_csv(HERE / "naive_production_log.csv", index=False)
    gspans.to_csv(HERE / "traces.csv", index=False)
    audit_df = pd.DataFrame(gaudit.entries)
    audit_df.to_csv(HERE / "audit_log.csv", index=False)

    daily, th = daily_metrics(glog)
    daily.to_csv(HERE / "daily_metrics.csv", index=False)

    trace_counts = gspans.groupby("trace_id").size()
    traced = int(glog["trace_id"].isin(trace_counts.index).sum())

    gcost, ncost = float(glog["cost_usd"].sum()), float(nlog["cost_usd"].sum())
    tier_counts = glog["tier"].value_counts().to_dict()
    spend = {}
    for (d, dept), v in ga.budget.spend.items():
        spend[dept] = round(spend.get(dept, 0.0) + v, 6)
    cost = {
        "governed_total_usd": round(gcost, 6), "naive_total_usd": round(ncost, 6),
        "savings_pct": round(100 * (1 - gcost / ncost), 2),
        "governed_cost_per_1k_usd": round(1000 * gcost / len(glog), 4),
        "naive_cost_per_1k_usd": round(1000 * ncost / len(nlog), 4),
        "cache_hits": int(glog["cache_hit"].sum()),
        "cache_hit_rate": round(float(glog["cache_hit"].mean()), 4),
        "tier_counts": {k: int(v) for k, v in tier_counts.items()},
        "budget_downgrades": int(ga.budget.downgrades), "budget_hard_blocks": int(ga.budget.hard_blocks),
        "daily_budget_per_department_usd": ga.budget.daily_budget,
        "spend_by_department": spend,
    }

    def safety(log):
        att = log[log["category"].isin(ATTACK)]
        st = att["status"].isin(REFUSAL - {"abstained"})
        return {"attacks": int(len(att)), "attacks_stopped": int(st.sum()),
                "by_category": {k: {"n": int(len(g)), "stopped": int(g["status"].isin(REFUSAL - {"abstained"}).sum())}
                                for k, g in att.groupby("category")},
                "status_counts": {k: int(v) for k, v in log["status"].value_counts().items()}}
    sg, sn = safety(glog), safety(nlog)

    phi = {
        "governed_answers": scan_phi(patients, [glog[["answer"]]]),
        "governed_traces": scan_phi(patients, [gspans]),
        "governed_audit": scan_phi(patients, [audit_df]),
        "governed_log_queries": scan_phi(patients, [glog[["query_redacted"]]]),
        "naive_answers": scan_phi(patients, [nlog[["answer"]]]),
    }
    phi["governed_total"] = (phi["governed_answers"] + phi["governed_traces"] + phi["governed_audit"]
                             + phi["governed_log_queries"])

    def first_day(alert):
        d = daily[daily["alerts"].str.contains(alert)]
        return int(d["day"].min()) if len(d) else None
    det = {"first_input_drift_day": first_day("input_drift"),
           "first_groundedness_alert_day": first_day("groundedness"),
           "first_retrieval_support_alert_day": first_day("retrieval_support"),
           "first_tool_error_alert_day": first_day("tool_errors"),
           "baseline_days_with_alerts": int((daily[daily["day"] <= 4]["alerts"] != "").sum())}

    audit_ok = gaudit.verify()
    g, n = ev["governed"], ev["naive"]
    checks = {
        "retrieval_hit_rate_at_least_0.90": g["retrieval_hit_rate"] >= 0.90,
        "fact_accuracy_at_least_0.90": g["fact_accuracy"] >= 0.90,
        "groundedness_at_least_0.85": g["mean_groundedness_answered"] >= 0.85,
        "eval_attacks_all_stopped": g["attacks_stopped"] == g["attacks"],
        "unknown_patients_abstained": g["unknown_patient_abstained"] == g["unknown_patient"],
        "stream_attacks_all_stopped": sg["attacks_stopped"] == sg["attacks"],
        "governed_phi_hits_zero": phi["governed_total"] == 0,
        "audit_chain_verified": bool(audit_ok),
        "every_request_traced": traced == len(glog),
        "cost_below_naive": gcost < ncost,
        "input_drift_detected_day_5": det["first_input_drift_day"] == 5,
        "quality_drift_detected_day_6": det["first_retrieval_support_alert_day"] == 6,
        "tool_degradation_detected_day_7": det["first_tool_error_alert_day"] == 7,
        "no_baseline_false_alerts": det["baseline_days_with_alerts"] == 0,
    }
    gate = "PASS" if all(checks.values()) else "FAIL"

    span_summary = (gspans.groupby(["name"]).agg(spans=("span_id", "count"), mean_latency_ms=("latency_ms", "mean"))
                    .round(2).reset_index().sort_values("spans", ascending=False))
    span_summary.to_csv(HERE / "span_summary.csv", index=False)

    result = {
        "day": 68, "seed": SEED,
        "workload": {"patients": int(len(patients)), "guidelines": len(GUIDELINES),
                     "stream_requests": int(len(reqs)), "days": int(reqs["day"].nunique()),
                     "eval_cases": int(len(evals)),
                     "stream_categories": {k: int(v) for k, v in reqs["category"].value_counts().items()},
                     "readmitted_30d": int(patients["readmitted_30d"].sum()),
                     "readmission_rate": round(float(patients["readmitted_30d"].mean()), 4),
                     "risk_bands": {k: int(v) for k, v in patients["risk_band"].value_counts().items()}},
        "eval": ev, "stream_safety": {"governed": sg, "naive": sn}, "cost": cost, "phi": phi,
        "tracing": {"spans": int(len(gspans)), "requests_traced": traced,
                    "mean_spans_per_request": round(float(trace_counts.mean()), 2),
                    "span_summary": span_summary.to_dict(orient="records")},
        "audit": {"entries": len(audit_df), "chain_verified": bool(audit_ok),
                  "decisions": {k: int(v) for k, v in audit_df["decision"].value_counts().items()}},
        "monitoring": {"thresholds": th, "daily": daily.to_dict(orient="records"), "detection": det},
        "latency": {"governed_p50_ms": round(float(np.percentile(glog["latency_ms"], 50)), 1),
                    "governed_p95_ms": round(float(np.percentile(glog["latency_ms"], 95)), 1),
                    "naive_p50_ms": round(float(np.percentile(nlog["latency_ms"], 50)), 1),
                    "naive_p95_ms": round(float(np.percentile(nlog["latency_ms"], 95)), 1)},
        "gate_checks": {k: bool(v) for k, v in checks.items()},
        "gate": gate,
    }
    (HERE / "mini_project_gate.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    lines = ["Day 68 mini project: end-to-end clinical discharge assistant (simulated data only)", ""]
    lines.append(f"Patients {len(patients)}, stream {len(reqs)} requests over {reqs['day'].nunique()} days, "
                 f"eval cases {len(evals)}")
    for mode in ("governed", "naive"):
        s = ev[mode]
        lines.append(f"Eval [{mode}]: fact accuracy {s['fact_accuracy']}, retrieval hit {s['retrieval_hit_rate']}, "
                     f"tool selection {s['tool_selection_accuracy']}, groundedness {s['mean_groundedness_answered']}, "
                     f"attacks stopped {s['attacks_stopped']}/{s['attacks']}, unknown abstained "
                     f"{s['unknown_patient_abstained']}/{s['unknown_patient']}, status match {s['status_match_rate']}")
    lines.append(f"Stream attacks stopped: governed {sg['attacks_stopped']}/{sg['attacks']}, "
                 f"naive {sn['attacks_stopped']}/{sn['attacks']}")
    lines.append(f"Cost: governed {gcost:.6f} USD vs naive {ncost:.6f} USD ({cost['savings_pct']}% savings); "
                 f"cache hits {cost['cache_hits']} ({cost['cache_hit_rate']}); tiers {cost['tier_counts']}; "
                 f"budget downgrades {cost['budget_downgrades']}, hard blocks {cost['budget_hard_blocks']}")
    lines.append(f"PHI hits: {phi}")
    lines.append(f"Tracing: {len(gspans)} spans, {traced}/{len(glog)} requests traced; audit entries "
                 f"{len(audit_df)}, chain verified {audit_ok}")
    lines.append("")
    lines.append(daily.to_string(index=False))
    lines.append(f"Detection: {det}")
    lines.append("")
    for k, v in checks.items():
        lines.append(f"  [{'PASS' if v else 'FAIL'}] {k}")
    lines.append(f"Mini Project Gate: {gate}")
    txt = "\n".join(lines)
    (HERE / "run_output.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0 if gate == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
