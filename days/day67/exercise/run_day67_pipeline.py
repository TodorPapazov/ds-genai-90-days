"""Day 67 pipeline: Production Agent Monitoring, Drift Detection, Feedback Loops, and Online Evaluation.

Deterministic simulation (seed 67), simulated healthcare data only, zero real PHI.
Writes production_log.csv, daily_metrics.csv, drift_report.csv, feedback_queue.json,
online_eval.json, monitoring_gate.json, and run_output.txt next to this file.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

from drift import (calibrate_centroid_threshold, centroid_shift, ks_test, psi_categorical, psi_level,
                   psi_numeric)
from feedback import build_feedback_loop
from monitoring import baseline_thresholds, daily_metrics, evaluate_alerts, window_metrics
from online_eval import canary_comparison, judge_eval, shadow_eval
from simulated_production import (BASELINE_DAYS, DAYS, INPUT_DRIFT_DAY, QUALITY_DRIFT_DAY, SEED,
                                  TOOL_DEGRADE_DAY, build_traffic, embed_all, phi_hits, redact_for_monitoring,
                                  traffic_summary)

HERE = Path(__file__).resolve().parent


def _fmt_p(p: float) -> str:
    return f"{p:.2e}"


def compute_drift(reqs, embeds):
    base_idx = [i for i, r in enumerate(reqs) if BASELINE_DAYS[0] <= r.day <= BASELINE_DAYS[1]]
    base = [reqs[i] for i in base_idx]
    base_emb = embeds[base_idx]
    daily_base = [embeds[[i for i, r in enumerate(reqs) if r.day == d]]
                  for d in range(BASELINE_DAYS[0], BASELINE_DAYS[1] + 1)]
    cal = calibrate_centroid_threshold(daily_base, base_emb)
    rows = []
    for d in range(1, DAYS + 1):
        idx = [i for i, r in enumerate(reqs) if r.day == d]
        cur = [reqs[i] for i in idx]
        psi_len = psi_numeric([r.query_tokens for r in base], [r.query_tokens for r in cur])
        psi_int = psi_categorical([r.intent for r in base], [r.intent for r in cur])
        psi_dep = psi_categorical([r.department for r in base], [r.department for r in cur])
        ks_len = ks_test([r.query_tokens for r in base], [r.query_tokens for r in cur])
        ks_g = ks_test([r.groundedness for r in base], [r.groundedness for r in cur])
        psi_g = psi_numeric([r.groundedness for r in base], [r.groundedness for r in cur])
        shift = centroid_shift(base_emb, embeds[idx])
        input_drift = (psi_int >= 0.25 or psi_len >= 0.25 or psi_dep >= 0.25 or shift > cal["threshold"])
        output_drift = psi_g >= 0.25 or ks_g["drift"]
        monitored = d > BASELINE_DAYS[1]
        rows.append({
            "day": d,
            "psi_query_length": round(psi_len, 4), "psi_query_length_level": psi_level(psi_len),
            "psi_intent": round(psi_int, 4), "psi_intent_level": psi_level(psi_int),
            "psi_department": round(psi_dep, 4), "psi_department_level": psi_level(psi_dep),
            "ks_query_length_stat": ks_len["ks_statistic"], "ks_query_length_p": ks_len["p_value"],
            "embedding_centroid_shift": round(shift, 4),
            "centroid_threshold": cal["threshold"],
            "psi_groundedness": round(psi_g, 4), "psi_groundedness_level": psi_level(psi_g),
            "ks_groundedness_stat": ks_g["ks_statistic"], "ks_groundedness_p": ks_g["p_value"],
            "input_drift_flag": bool(input_drift) if monitored else False,
            "output_drift_flag": bool(output_drift) if monitored else False,
        })
    return rows, cal


def run(out_dir: Path = HERE, seed: int = SEED, write: bool = True) -> Dict:
    reqs = build_traffic(seed)
    embeds = embed_all(reqs)

    # ---- monitoring log (de-identified)
    log_rows = []
    for r in reqs:
        row = r.as_row()
        row["query_text"] = redact_for_monitoring(row["query_text"])
        log_rows.append(row)
    phi_in_log = sum(phi_hits(json.dumps(row, default=str)) for row in log_rows)

    # ---- daily monitoring + alerts
    th = baseline_thresholds(reqs)
    daily = daily_metrics(reqs)
    for row in daily:
        row["alerts"] = evaluate_alerts(row, th)
    drift_rows, cal = compute_drift(reqs, embeds)
    for row, dr in zip(daily, drift_rows):
        row["input_drift_flag"] = dr["input_drift_flag"]
        row["output_drift_flag"] = dr["output_drift_flag"]

    def first_day(pred, start=BASELINE_DAYS[1] + 1):
        return next((row["day"] for row in daily if row["day"] >= start and pred(row)), None)

    baseline_alert_days = [row["day"] for row in daily if row["day"] <= BASELINE_DAYS[1] and row["alerts"]]
    detection = {
        "first_input_drift_day": first_day(lambda r: r["input_drift_flag"]),
        "first_output_drift_day": first_day(lambda r: r["output_drift_flag"]),
        "first_groundedness_alert_day": first_day(lambda r: "groundedness" in r["alerts"]),
        "first_tool_error_alert_day": first_day(lambda r: "tool_error_rate" in r["alerts"]),
        "first_latency_alert_day": first_day(lambda r: "latency_p95" in r["alerts"]),
        "first_refusal_alert_day": first_day(lambda r: "refusal_rate" in r["alerts"]),
        "baseline_days_with_alerts": baseline_alert_days,
        "injected_events": {"input_drift_day": INPUT_DRIFT_DAY, "quality_drift_day": QUALITY_DRIFT_DAY,
                            "tool_degradation_day": TOOL_DEGRADE_DAY},
    }

    fb = build_feedback_loop(reqs)
    shadow_before = shadow_eval(reqs, 1, QUALITY_DRIFT_DAY - 1)
    shadow_after = shadow_eval(reqs, QUALITY_DRIFT_DAY, DAYS)
    judge = judge_eval(reqs)
    canary = canary_comparison(reqs)

    base_m = window_metrics([r for r in reqs if r.day <= BASELINE_DAYS[1]])
    post_m = window_metrics([r for r in reqs if r.day > BASELINE_DAYS[1]])

    checks = {
        "input_drift_detected_on_day_8": detection["first_input_drift_day"] == INPUT_DRIFT_DAY,
        "quality_drift_detected_on_day_10": detection["first_groundedness_alert_day"] == QUALITY_DRIFT_DAY,
        "tool_error_alert_after_degradation": detection["first_tool_error_alert_day"] is not None
        and detection["first_tool_error_alert_day"] >= TOOL_DEGRADE_DAY,
        "no_baseline_false_alerts": len(baseline_alert_days) == 0,
        "feedback_loop_flagged_intents": len(fb["flagged_intents"]) > 0,
        "judge_trusted": judge["judge_trusted"],
        "shadow_recommends_candidate_after_drift": shadow_after.get("recommendation") == "promote_candidate_to_canary",
        "canary_decision_made": canary["decision"] in ("promote_canary", "extend_canary", "rollback_canary"),
        "monitoring_log_phi_zero": phi_in_log == 0,
    }
    gate = "PASS" if all(checks.values()) else "FAIL"

    result = {
        "day": 67,
        "seed": seed,
        "simulated_data_only": True,
        "workload": traffic_summary(reqs),
        "baseline_window_days": list(BASELINE_DAYS),
        "baseline_metrics": base_m,
        "post_baseline_metrics": post_m,
        "alert_thresholds": th,
        "centroid_calibration": cal,
        "daily_metrics": daily,
        "drift": drift_rows,
        "detection": detection,
        "feedback": {k: v for k, v in fb.items() if k != "queue"},
        "shadow_eval_before_quality_drift": shadow_before,
        "shadow_eval_after_quality_drift": shadow_after,
        "judge_eval": judge,
        "canary_comparison": canary,
        "monitoring_log_phi_hits": phi_in_log,
        "gate_checks": checks,
        "monitoring_gate": gate,
        "snowflake": "No Snowflake connection on the lesson box; Snowsight SQL in snowflake_monitoring_reference.md is reference only and was not run.",
    }

    if write:
        with open(out_dir / "production_log.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
            w.writeheader()
            for row in log_rows:
                w.writerow({k: ("" if isinstance(v, float) and np.isnan(v) else v) for k, v in row.items()})
        with open(out_dir / "daily_metrics.csv", "w", newline="", encoding="utf-8") as f:
            keys = [k for k in daily[0].keys() if k != "alerts"] + ["alerts"]
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for row in daily:
                w.writerow({**row, "alerts": ";".join(row["alerts"])})
        with open(out_dir / "drift_report.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(drift_rows[0].keys()))
            w.writeheader()
            w.writerows(drift_rows)
        (out_dir / "feedback_queue.json").write_text(json.dumps(fb, indent=2), encoding="utf-8")
        (out_dir / "online_eval.json").write_text(json.dumps({
            "shadow_eval_before_quality_drift": shadow_before, "shadow_eval_after_quality_drift": shadow_after,
            "judge_eval": judge, "canary_comparison": canary}, indent=2), encoding="utf-8")
        (out_dir / "monitoring_gate.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (out_dir / "run_output.txt").write_text(render(result), encoding="utf-8")
    return result


def render(res: Dict) -> str:
    L = []
    wl = res["workload"]
    L.append("Day 67: Production Agent Monitoring, Drift Detection, Feedback Loops, and Online Evaluation")
    L.append(f"Deterministic simulated run (seed {res['seed']}); {wl['requests']} simulated requests over {wl['days']} days; zero real PHI.")
    L.append(f"By department: {wl['by_department']}")
    L.append(f"By intent: {wl['by_intent']}")
    L.append(f"Served variants: {wl['by_variant']}; judge sampled {wl['judge_sampled']}; shadow evaluated {wl['shadow_evaluated']}; thumbs given {wl['thumbs_given']}; clinician reviewed {wl['clinician_reviewed']}")
    b, p = res["baseline_metrics"], res["post_baseline_metrics"]
    L.append("")
    L.append("Baseline window (days 1-7) vs post-baseline window (days 8-14):")
    for k in ["latency_p50_ms", "latency_p95_ms", "tool_error_rate", "mean_groundedness", "refusal_rate",
              "cost_per_request_usd", "thumbs_down_rate", "clinician_correction_rate"]:
        L.append(f"  {k}: baseline {b[k]} | days 8-14 {p[k]}")
    L.append(f"Alert thresholds: {res['alert_thresholds']}")
    L.append("")
    L.append("Daily monitoring (day: p95 ms, tool err, groundedness, refusal, thumbs down, clinician corr, alerts, input drift, output drift):")
    for r in res["daily_metrics"]:
        L.append(f"  day {r['day']:2d}: p95 {r['latency_p95_ms']:7.1f}, tool err {r['tool_error_rate']:.4f}, ground {r['mean_groundedness']:.4f}, "
                 f"refusal {r['refusal_rate']:.4f}, down {r['thumbs_down_rate']:.4f}, corr {r['clinician_correction_rate']:.4f}, "
                 f"alerts [{','.join(r['alerts']) or '-'}], input drift {r['input_drift_flag']}, output drift {r['output_drift_flag']}")
    L.append("")
    L.append(f"Centroid shift calibration: {res['centroid_calibration']}")
    L.append("Drift (day: PSI length, PSI intent, PSI department, KS length p, centroid shift, PSI groundedness, KS groundedness p):")
    for r in res["drift"]:
        L.append(f"  day {r['day']:2d}: {r['psi_query_length']:.4f}, {r['psi_intent']:.4f}, {r['psi_department']:.4f}, "
                 f"{_fmt_p(r['ks_query_length_p'])}, {r['embedding_centroid_shift']:.4f}, {r['psi_groundedness']:.4f}, {_fmt_p(r['ks_groundedness_p'])}")
    L.append(f"Detection: {res['detection']}")
    fb = res["feedback"]
    L.append("")
    L.append(f"Feedback baseline: {fb['baseline_feedback']}")
    L.append(f"Feedback days 8-14: {fb['post_baseline_feedback']}")
    L.append(f"Flagged intents: {fb['flagged_intents']}; queue {fb['queue_size']} (clinician corrections {fb['queue_from_clinician_corrections']}, thumbs down {fb['queue_from_thumbs_down']}); new eval examples {fb['new_eval_examples']}")
    for row in fb["post_baseline_by_intent"]:
        L.append(f"  {row['intent']}: reviewed {row['clinician_reviewed']}, corrections {row['clinician_corrections']} ({row['correction_rate']}), thumbs down {row['thumbs_down_rate']}, grounded {row['mean_groundedness']}, flagged {row['flagged_for_review']}")
    L.append("")
    sb, sa = res["shadow_eval_before_quality_drift"], res["shadow_eval_after_quality_drift"]
    L.append(f"Shadow eval days 1-9: pairs {sb['pairs']}, served {sb['served_mean_groundedness']}, candidate {sb['shadow_candidate_mean_groundedness']}, gain {sb['mean_gain']}, p {_fmt_p(sb['paired_t_p_value'])}, {sb['recommendation']}")
    L.append(f"Shadow eval days 10-14: pairs {sa['pairs']}, served {sa['served_mean_groundedness']}, candidate {sa['shadow_candidate_mean_groundedness']}, gain {sa['mean_gain']}, p {_fmt_p(sa['paired_t_p_value'])}, {sa['recommendation']}")
    j = res["judge_eval"]
    L.append(f"Sampled mock judge: {j['sampled']} answers ({j['sample_share']}), correlation with truth {j['judge_truth_correlation']}, MAE {j['judge_mae']}, trusted {j['judge_trusted']}, first drop day {j['first_day_judge_drop_over_0_05']}")
    c = res["canary_comparison"]
    L.append(f"Canary days {c['window_days']}: canary {c['canary_requests']} ({c['canary_share']}) vs stable {c['stable_requests']}; groundedness {c['canary_mean_groundedness']} vs {c['stable_mean_groundedness']} (gain {c['groundedness_gain']}, Welch p {_fmt_p(c['welch_p_value'])})")
    L.append(f"  tool err {c['canary_tool_error_rate']} vs {c['stable_tool_error_rate']}; p95 {c['canary_latency_p95_ms']} vs {c['stable_latency_p95_ms']} ms; refusal {c['canary_refusal_rate']} vs {c['stable_refusal_rate']}; cost/request " + "$" + f"{c['canary_cost_per_request_usd']} vs " + "$" + f"{c['stable_cost_per_request_usd']}")
    L.append(f"  checks {c['checks']}; decision {c['decision']}")
    L.append("")
    L.append(f"Monitoring log PHI hits: {res['monitoring_log_phi_hits']}")
    for k, v in res["gate_checks"].items():
        L.append(f"  gate check {k}: {'PASS' if v else 'FAIL'}")
    L.append(f"Monitoring & Online Eval Gate: {res['monitoring_gate']}")
    L.append(res["snowflake"])
    return "\n".join(L) + "\n"


def main() -> int:
    res = run()
    print(render(res), end="")
    return 0 if res["monitoring_gate"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
