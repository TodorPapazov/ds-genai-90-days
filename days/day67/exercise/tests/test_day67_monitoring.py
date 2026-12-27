"""Day 67 pytest suite: simulated production traffic, monitoring metrics, alert thresholds,
PSI / KS / embedding centroid drift, feedback loops, shadow eval, sampled judge, canary comparison,
PHI hygiene in monitoring logs, and the Monitoring & Online Eval Gate. Simulated data only (seed 67)."""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import run_day67_pipeline as pipe  # noqa: E402
from drift import (centroid, centroid_shift, ks_test, psi_categorical, psi_from_shares, psi_level,  # noqa: E402
                   psi_numeric)
from feedback import build_feedback_loop, feedback_summary, intent_feedback  # noqa: E402
from monitoring import baseline_thresholds, daily_metrics, evaluate_alerts, window_metrics  # noqa: E402
from online_eval import canary_comparison, judge_eval, shadow_eval  # noqa: E402
from simulated_production import (BASELINE_DAYS, DRIFT_INTENTS, SEED, build_traffic, embed,  # noqa: E402
                                  embed_all, phi_hits, redact_for_monitoring, traffic_summary)

REQS = build_traffic(SEED)
GATE = json.loads((HERE / "monitoring_gate.json").read_text(encoding="utf-8"))


def read_csv(name):
    with open(HERE / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- traffic
def test_traffic_size():
    assert len(REQS) == 14 * 90


def test_traffic_deterministic():
    a = [r.as_row() for r in build_traffic(SEED)]
    b = [r.as_row() for r in build_traffic(SEED)]
    assert json.dumps(a, default=str) == json.dumps(b, default=str)


def test_traffic_changes_with_seed():
    a = [r.query_text for r in build_traffic(SEED)]
    b = [r.query_text for r in build_traffic(SEED + 1)]
    assert a != b


def test_simulated_patient_ids_only():
    assert all(r.patient_id.startswith("SIM-PAT-") for r in REQS)


def test_new_intents_only_after_input_drift():
    assert not any(r.intent in DRIFT_INTENTS for r in REQS if r.day < 8)
    assert any(r.intent in DRIFT_INTENTS for r in REQS if r.day >= 8)


def test_canary_only_from_day_12():
    assert not any(r.variant == "canary" for r in REQS if r.day < 12)
    share = sum(r.variant == "canary" for r in REQS if r.day >= 12) / sum(1 for r in REQS if r.day >= 12)
    assert 0.12 <= share <= 0.30


def test_scores_in_range():
    assert all(0.0 <= r.groundedness <= 1.0 for r in REQS)
    assert all(r.latency_ms > 0 and r.cost_usd > 0 for r in REQS)
    assert all(r.tool_errors <= r.tool_calls for r in REQS)


def test_judge_and_shadow_sampling_shares():
    s = traffic_summary(REQS)
    assert 0.15 <= s["judge_sampled"] / s["requests"] <= 0.27
    assert 0.24 <= s["shadow_evaluated"] / s["requests"] <= 0.36


def test_unsampled_judge_is_nan():
    assert all(math.isnan(r.judge_groundedness) for r in REQS if not r.judge_sampled)
    assert all(math.isnan(r.shadow_groundedness) for r in REQS if not r.shadow_evaluated)


# ---------------------------------------------------------------- embeddings and PHI
def test_embedding_deterministic_and_normalized():
    v1, v2 = embed("What medications are listed for SIM-PAT-001?"), embed("What medications are listed for SIM-PAT-001?")
    assert np.allclose(v1, v2)
    assert abs(np.linalg.norm(v1) - 1.0) < 1e-9


def test_embedding_ignores_patient_number():
    assert np.allclose(embed("Follow up for SIM-PAT-001?"), embed("Follow up for SIM-PAT-222?"))


def test_redaction_masks_simulated_identifiers():
    txt = "Patient MRN-100073 SSN 999-49-6828 phone 555-0131 email a.b@example.test"
    red = redact_for_monitoring(txt)
    assert phi_hits(txt) >= 4
    assert phi_hits(red) == 0


def test_production_log_has_no_phi():
    rows = read_csv("production_log.csv")
    assert len(rows) == len(REQS)
    assert sum(phi_hits(",".join(r.values())) for r in rows) == 0


# ---------------------------------------------------------------- monitoring
def test_window_metrics_keys():
    m = window_metrics(REQS)
    for k in ["latency_p50_ms", "latency_p95_ms", "tool_error_rate", "mean_groundedness", "refusal_rate",
              "cost_per_request_usd", "thumbs_down_rate", "clinician_correction_rate"]:
        assert k in m


def test_p95_at_least_p50():
    for row in daily_metrics(REQS):
        assert row["latency_p95_ms"] >= row["latency_p50_ms"]


def test_daily_metrics_cover_14_days():
    assert [r["day"] for r in daily_metrics(REQS)] == list(range(1, 15))


def test_tool_error_rate_formula():
    m = window_metrics(REQS)
    assert m["tool_error_rate"] == round(sum(r.tool_errors for r in REQS) / sum(r.tool_calls for r in REQS), 4)


def test_thresholds_relative_to_baseline():
    th = baseline_thresholds(REQS)
    assert th["latency_p95_alert_ms"] == pytest.approx(th["baseline_latency_p95_ms"] * 1.30, abs=0.1)
    assert th["groundedness_min"] == 0.85


def test_no_alerts_during_baseline():
    th = baseline_thresholds(REQS)
    for row in daily_metrics(REQS):
        if row["day"] <= BASELINE_DAYS[1]:
            assert evaluate_alerts(row, th) == []


def test_alert_fires_on_low_groundedness():
    th = baseline_thresholds(REQS)
    row = dict(daily_metrics(REQS)[0])
    row["mean_groundedness"] = 0.70
    assert "groundedness" in evaluate_alerts(row, th)


def test_alert_fires_on_tool_errors():
    th = baseline_thresholds(REQS)
    row = dict(daily_metrics(REQS)[0])
    row["tool_error_rate"] = 0.20
    assert "tool_error_rate" in evaluate_alerts(row, th)


def test_groundedness_drops_after_quality_drift():
    b = window_metrics([r for r in REQS if r.day <= 7])["mean_groundedness"]
    a = window_metrics([r for r in REQS if r.day >= 10])["mean_groundedness"]
    assert a < b - 0.05


def test_tool_errors_rise_after_degradation():
    b = window_metrics([r for r in REQS if r.day <= 7])["tool_error_rate"]
    a = window_metrics([r for r in REQS if r.day >= 11])["tool_error_rate"]
    assert a > b


# ---------------------------------------------------------------- drift
def test_psi_zero_for_identical_shares():
    assert psi_from_shares([0.2, 0.3, 0.5], [0.2, 0.3, 0.5]) == pytest.approx(0.0, abs=1e-9)


def test_psi_positive_for_shift():
    assert psi_from_shares([0.2, 0.3, 0.5], [0.5, 0.3, 0.2]) > 0.25


def test_psi_symmetric():
    a, b = [0.1, 0.6, 0.3], [0.3, 0.3, 0.4]
    assert psi_from_shares(a, b) == pytest.approx(psi_from_shares(b, a))


@pytest.mark.parametrize("psi,level", [(0.05, "stable"), (0.10, "moderate"), (0.2, "moderate"),
                                       (0.25, "significant"), (1.0, "significant")])
def test_psi_levels(psi, level):
    assert psi_level(psi) == level


def test_psi_numeric_same_distribution_small():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=2000), rng.normal(size=2000)
    assert psi_numeric(a, b) < 0.10


def test_psi_numeric_shifted_large():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=2000), rng.normal(loc=1.5, size=2000)
    assert psi_numeric(a, b) > 0.25


def test_psi_categorical_detects_new_category():
    ref = ["a", "b"] * 50
    cur = ["a", "b", "c"] * 40
    assert psi_categorical(ref, cur) > 0.10


def test_ks_same_distribution_not_drift():
    rng = np.random.default_rng(2)
    assert not ks_test(rng.normal(size=500), rng.normal(size=500))["drift"]


def test_ks_shifted_distribution_drift():
    rng = np.random.default_rng(2)
    res = ks_test(rng.normal(size=500), rng.normal(loc=1.0, size=500))
    assert res["drift"] and res["ks_statistic"] > 0.2


def test_centroid_shift_zero_for_same_set():
    E = embed_all(REQS[:100])
    assert centroid_shift(E, E) == pytest.approx(0.0, abs=1e-9)


def test_centroid_normalized():
    assert abs(np.linalg.norm(centroid(embed_all(REQS[:50]))) - 1.0) < 1e-9


def test_centroid_shift_detects_new_topics():
    E = embed_all(REQS)
    base = E[[r.day <= 7 for r in REQS]]
    d3 = E[[r.day == 3 for r in REQS]]
    d8 = E[[r.day == 8 for r in REQS]]
    assert centroid_shift(base, d8) > 5 * centroid_shift(base, d3)


def test_drift_report_input_drift_from_day_8():
    rows = read_csv("drift_report.csv")
    flags = {int(r["day"]): r["input_drift_flag"] for r in rows}
    assert all(flags[d] == "False" for d in range(1, 8))
    assert all(flags[d] == "True" for d in range(8, 15))


def test_centroid_threshold_above_baseline_noise():
    cal = GATE["centroid_calibration"]
    base = [r["embedding_centroid_shift"] for r in GATE["drift"] if r["day"] <= 7]
    assert cal["threshold"] > max(base)


# ---------------------------------------------------------------- feedback
def test_feedback_summary_rates():
    s = feedback_summary(REQS)
    assert s["thumbs_down"] <= s["thumbs_given"] <= s["requests"]
    assert 0 <= s["clinician_correction_rate"] <= 1


def test_thumbs_down_answers_less_grounded_after_drift():
    s = feedback_summary([r for r in REQS if r.day >= 8])
    assert s["mean_groundedness_thumbs_down"] < s["mean_groundedness_thumbs_up"]


def test_intent_feedback_lists_all_intents():
    rows = intent_feedback(REQS)
    assert {r["intent"] for r in rows} == {r.intent for r in REQS}


def test_feedback_queue_only_negative_signals():
    fb = build_feedback_loop(REQS)
    ids = {q["request_id"]: q for q in fb["queue"]}
    by_id = {r.request_id: r for r in REQS}
    for rid in ids:
        r = by_id[rid]
        assert r.day > 7 and (r.clinician_corrected or r.thumbs == "down")


def test_feedback_queue_deidentified():
    fb = json.loads((HERE / "feedback_queue.json").read_text(encoding="utf-8"))
    assert phi_hits(json.dumps(fb)) == 0


def test_feedback_loop_flags_intents():
    assert len(GATE["feedback"]["flagged_intents"]) > 0
    assert GATE["feedback"]["new_eval_examples"] > 0


# ---------------------------------------------------------------- online evaluation
def test_shadow_before_drift_small_gain():
    s = shadow_eval(REQS, 1, 9)
    assert s["mean_gain"] < 0.05


def test_shadow_after_drift_recommends_candidate():
    s = shadow_eval(REQS, 10, 14)
    assert s["recommendation"] == "promote_candidate_to_canary"
    assert s["mean_gain"] >= 0.02


def test_shadow_excludes_canary_served_requests():
    s = shadow_eval(REQS, 12, 14)
    eligible = sum(1 for r in REQS if r.shadow_evaluated and 12 <= r.day <= 14 and r.variant == "stable")
    assert s["pairs"] == eligible


def test_judge_trusted():
    j = judge_eval(REQS)
    assert j["judge_trusted"]
    assert j["judge_truth_correlation"] >= 0.8


def test_judge_detects_drop_on_day_10():
    assert judge_eval(REQS)["first_day_judge_drop_over_0_05"] == 10


def test_canary_counts():
    c = canary_comparison(REQS)
    assert c["canary_requests"] + c["stable_requests"] == sum(1 for r in REQS if r.day >= 12)
    assert c["canary_mean_groundedness"] > c["stable_mean_groundedness"]


def test_canary_decision_valid():
    c = canary_comparison(REQS)
    assert c["decision"] in ("promote_canary", "extend_canary", "rollback_canary")
    if c["decision"] == "promote_canary":
        assert all(c["checks"].values())


# ---------------------------------------------------------------- artifacts and gate
def test_gate_passes():
    assert GATE["monitoring_gate"] == "PASS"
    assert all(GATE["gate_checks"].values())


def test_detection_days():
    d = GATE["detection"]
    assert d["first_input_drift_day"] == 8
    assert d["first_groundedness_alert_day"] == 10
    assert d["first_tool_error_alert_day"] >= 11


def test_daily_metrics_csv_matches_gate():
    rows = read_csv("daily_metrics.csv")
    assert len(rows) == 14
    for row, g in zip(rows, GATE["daily_metrics"]):
        assert float(row["mean_groundedness"]) == pytest.approx(g["mean_groundedness"])


def test_online_eval_json_matches_gate():
    oe = json.loads((HERE / "online_eval.json").read_text(encoding="utf-8"))
    assert oe["canary_comparison"]["decision"] == GATE["canary_comparison"]["decision"]


def test_pipeline_rerun_is_deterministic(tmp_path):
    pipe.run(out_dir=tmp_path)
    for name in ["production_log.csv", "daily_metrics.csv", "drift_report.csv", "monitoring_gate.json",
                 "feedback_queue.json", "online_eval.json", "run_output.txt"]:
        assert (tmp_path / name).read_bytes() == (HERE / name).read_bytes(), name


def test_run_output_reports_gate():
    assert "Monitoring & Online Eval Gate: PASS" in (HERE / "run_output.txt").read_text(encoding="utf-8")


def test_snowflake_reference_says_not_run():
    txt = (HERE / "snowflake_monitoring_reference.md").read_text(encoding="utf-8")
    assert "not run" in txt.lower()
    assert "AUTO_SUSPEND = 60" in txt


def test_no_em_dash_in_exercise_files():
    bad = []
    for p in HERE.rglob("*"):
        if p.is_file() and p.suffix in {".py", ".md", ".txt", ".csv", ".json"} and "__pycache__" not in str(p):
            if "\u2014" in p.read_text(encoding="utf-8"):
                bad.append(p.name)
    assert bad == []
