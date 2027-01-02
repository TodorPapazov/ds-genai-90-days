"""Day 73: fit calibrators, lock choices, and evaluate on the later test period."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from capstone.calibration import (COLUMNS, DUMMY, ISOTONIC, METHODS, RAW, SIGMOID,
                                  SQL_DEPARTMENTS, net_benefit, run_calibration, sql_departments)
from capstone.data import DATA_PATH, FEATURES, SEED, TARGET, load_cohort
from capstone.model import REVIEW_CAPACITY, build_pipeline, check_features, classification_metrics, select_threshold

OUT = ROOT / "outputs"


def records(table: pd.DataFrame) -> list[dict]:
    return json.loads(table.to_json(orient="records", double_precision=12))


def main() -> int:
    OUT.mkdir(exist_ok=True)
    before = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    df = load_cohort()
    original = df.copy(deep=True)
    r = run_calibration(df)
    m = r.model

    # Reproduce the original Day 69 baseline to confirm that calibration did not change it.
    original_pipe = build_pipeline().fit(r.parts["train"][FEATURES], r.parts["train"][TARGET])
    validation = pd.concat([r.parts["calibration"], r.parts["selection"]]).sort_values(
        ["discharge_date", "encounter_id"])
    day69_threshold = select_threshold(validation[TARGET], original_pipe.predict_proba(validation[FEATURES])[:, 1])
    test = r.scored["test"]
    expected = original_pipe.predict_proba(r.parts["test"][FEATURES])[:, 1]
    same = bool(np.allclose(expected, test["p_uncalibrated"].to_numpy()))

    sql = sql_departments(test)
    dep = r.subgroups[(r.subgroups["subgroup"] == "department") &
                      (r.subgroups["model"] == m.selected)].set_index("group")
    sql_ok = all(
        int(row.discharges) == int(dep.loc[row.department, "n"])
        and int(row.readmitted) == int(dep.loc[row.department, "readmitted"])
        and np.isclose(row.mean_selected, dep.loc[row.department, "mean_predicted"])
        and np.isclose(row.brier_selected, dep.loc[row.department, "brier"])
        for row in sql.itertuples()) and len(sql) == len(dep)

    rejected = {}
    for extra in ["post_discharge_calls_30d", "readmitted_30d", "patient_id"]:
        try:
            check_features([*FEATURES, extra])
            rejected[extra] = False
        except ValueError:
            rejected[extra] = True

    benefits = []
    for t in [0.10, 0.15, 0.20, 0.25, 0.30]:
        for name in METHODS:
            benefits.append({"threshold": t, "model": name,
                             **net_benefit(test[TARGET], test[COLUMNS[name]], t)})
    nb = pd.DataFrame(benefits)

    frozen_ok = all(np.allclose(c.calibrated_classifiers_[0].estimator.estimator.predict_proba(
        r.parts["test"][FEATURES])[:, 1], expected) for c in m.calibrators.values())

    after = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    checks = {
        "baseline_matches_day69": same,
        "calibrators_keep_base_frozen": bool(frozen_ok),
        "sql_matches_pandas": bool(sql_ok),
        "forbidden_features_rejected": all(rejected.values()),
        "input_unchanged": bool(df.equals(original)),
        "source_file_unchanged": before == after,
    }

    scored = pd.concat([d.assign(period=n) for n, d in r.scored.items()], ignore_index=True)
    outputs = {
        "day73_splits.csv": r.split_info,
        "day73_metrics.csv": r.metrics,
        "day73_reliability.csv": r.curves,
        "day73_subgroups.csv": r.subgroups,
        "day73_thresholds.csv": r.thresholds,
        "day73_bootstrap.csv": r.bootstrap,
        "day73_ece_sensitivity.csv": r.sensitivity,
        "day73_mapping.csv": r.mapping,
        "day73_predictions.csv": scored,
        "day73_net_benefit.csv": nb,
        "day73_sql_departments.csv": sql,
    }
    for name, table in outputs.items():
        table.to_csv(OUT / name, index=False, float_format="%.10g")
    (OUT / "day73_departments.sql").write_text(SQL_DEPARTMENTS + "\n", encoding="utf-8")

    summary = {
        "day": 73, "simulated": True, "seed": SEED, "rows": int(len(df)),
        "selected_method": m.selected,
        "selection_rule": "Lowest Brier score on the selection period; ties prefer uncalibrated, sigmoid, then isotonic.",
        "thresholds": m.thresholds, "review_capacity": REVIEW_CAPACITY,
        "day69_threshold": day69_threshold,
        "day69_test": classification_metrics(test[TARGET], test["p_uncalibrated"], day69_threshold),
        "reference_rate": m.reference,
        "splits": records(r.split_info),
        "metrics": {period: {row["model"]: row for row in records(r.metrics[r.metrics["period"] == period])}
                    for period in ["calibration", "selection", "test"]},
        "thresholds_test": records(r.thresholds[r.thresholds["period"] == "test"]),
        "bootstrap": records(r.bootstrap),
        "checks": checks,
        "all_passed": all(checks.values()),
        "test_used_for_fitting_or_selection": False,
    }
    (OUT / "day73_calibration.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("Day 73: probability calibration (simulated data only, seed 69)")
    print("Day 72 quality gate passed. The Day 69 baseline was trained on the training period.")
    print()
    print("Chronological periods")
    print(r.split_info.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    cols = ["model", "mean_predicted", "observed_rate", "gap", "brier", "ece", "log_loss", "roc_auc"]
    for period in ["calibration", "selection", "test"]:
        print()
        label = " (in-sample for the calibrators; not used to judge them)" if period == "calibration" else ""
        print(f"{period.capitalize()} metrics{label}")
        print(r.metrics.loc[r.metrics["period"] == period, cols].to_string(
            index=False, float_format=lambda x: f"{x:.4f}"))
    print()
    print(f"Selected before testing: {m.selected} (lowest selection Brier score)")
    print("Locked thresholds:", ", ".join(f"{k} {v:.2f}" for k, v in m.thresholds.items()))
    print()
    print("Test decisions")
    print(r.thresholds.loc[r.thresholds["period"] == "test",
                           ["model", "policy", "threshold", "flagged", "flagged_rate", "tp", "fp", "fn",
                            "precision", "recall"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    d69 = summary["day69_test"]
    print(f"Day 69 reference: uncalibrated threshold {day69_threshold:.2f}, "
          f"{d69['flagged']} flagged, {d69['tp']} readmissions found.")
    print()
    print(f"Test subgroups: {m.selected}")
    sub = r.subgroups[(r.subgroups["model"] == m.selected) &
                      r.subgroups["subgroup"].isin(["age_group", "department", "living"])]
    print(sub[["subgroup", "group", "n", "readmitted", "mean_predicted", "observed_rate",
               "gap", "ci_low", "ci_high", "flagged", "small_group"]].to_string(
                   index=False, float_format=lambda x: f"{x:.4f}"))
    print()
    print("Test ECE with different bins")
    print(r.sensitivity.pivot(index=["strategy", "bins"], columns="model", values="ece")[METHODS]
          .to_string(float_format=lambda x: f"{x:.4f}"))
    print()
    print("Paired bootstrap on test: Brier difference from uncalibrated (500 resamples)")
    print(r.bootstrap.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()
    for k, v in checks.items():
        print(f"{'PASS' if v else 'FAIL'}: {k}")
    print("Existing Risk Model and Discharge Assistant pages retain the Day 69 baseline.")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
