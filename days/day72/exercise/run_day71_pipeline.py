"""Day 71: train feature pipelines and compare models on validation data only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from capstone.data import FEATURES, SEED, TARGET, load_cohort
from capstone.iteration import (BASELINE, DUMMY, EXPERIMENTS, top_k_sql, capacity_table, evaluate,
                                iteration_from_cohort, sql_top_k)

OUT = ROOT / "outputs"


def records(table: pd.DataFrame) -> list[dict]:
    return json.loads(table.to_json(orient="records", double_precision=10))


def display_comparison(table: pd.DataFrame) -> pd.DataFrame:
    names = {"model": "Model", "roc_auc": "AUROC", "average_precision": "Average precision",
             "pr_auc_trapezoid": "PR AUC (trapezoid)", "brier": "Brier", "ece": "ECE",
             "mean_predicted": "Mean predicted", "top_k_readmitted": "Top-k readmitted",
             "top_k_precision": "Top-k precision", "top_k_recall": "Top-k recall"}
    return table[[c for c in names if c in table]].rename(columns=names)


def main() -> int:
    OUT.mkdir(exist_ok=True)
    df = load_cohort()
    r = iteration_from_cohort(df)
    y = r.validation[TARGET].to_numpy(dtype=int)
    dummy = DummyClassifier(strategy="prior")
    dummy.fit(r.train[FEATURES], r.train[TARGET])
    dummy_metrics = evaluate(y, dummy.predict_proba(r.validation[FEATURES])[:, 1])
    # The dummy gives every row the same score. A top-k list would just take the first rows.
    dummy_summary = {k: dummy_metrics[k] for k in ["roc_auc", "average_precision", "brier",
                                                    "log_loss", "ece", "mean_predicted"]}
    dummy_summary["top_k_precision"] = float(y.mean())

    capacity = pd.concat(
        [capacity_table(r.validation, r.predictions, c) for c in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]],
        ignore_index=True)

    coefficients = []
    for name, pipe in r.pipelines.items():
        if EXPERIMENTS[name]["kind"] == "logistic":
            for feature, value in zip(pipe.named_steps["preprocess"].get_feature_names_out(),
                                      pipe.named_steps["model"].coef_[0]):
                coefficients.append({"model": name, "feature": str(feature).split("__", 1)[1],
                                     "coefficient": float(value)})
    coef = pd.DataFrame(coefficients)

    day70 = json.loads((OUT / "day70_eda.json").read_text(encoding="utf-8"))["comparison"]["models"]
    mapping = {BASELINE: day70[0], "Sodium distance": day70[1], "Both features": day70[2]}
    table = r.comparison.set_index("model")
    reproduces = all(
        abs(round(float(table.loc[name, metric]), 4) - old[metric]) <= 0.00010001
        for name, old in mapping.items()
        for metric in ["roc_auc", "average_precision", "brier"])

    k = int(r.comparison.loc[0, "k"])
    sql_results = {name: sql_top_k(p, y, k) for name, p in r.predictions.items()}
    sql_ok = all(sql_results[name]["readmitted"] == int(table.loc[name, "top_k_readmitted"])
                 and sql_results[name]["reviewed"] == k for name in r.predictions)

    predictions = r.validation[["encounter_id", "discharge_date", "department", TARGET]].copy()
    predictions.insert(0, "row_order", np.arange(len(predictions)))
    short = ["baseline", "sodium", "interaction", "both", "both_regularized", "boosting"]
    for (name, p), s in zip(r.predictions.items(), short):
        predictions[s] = p

    checks = {
        "reproduces Day 69 baseline and Day 70 candidates": bool(reproduces),
        "feature center learned from training data": all(
            pipe.named_steps["features"].sodium_median_ == float(r.train["sodium"].median())
            for pipe in r.pipelines.values()),
        "every model reviews the same number of discharges": bool(
            (r.comparison["k"] <= 0.30 * len(y)).all() and r.comparison["k"].nunique() == 1),
        "SQL agrees with pandas top-k": bool(sql_ok),
        "probabilities are valid": all(bool(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all())
                                       for p in r.predictions.values()),
        "training precedes validation": bool(r.train["discharge_date"].max() <
                                             r.validation["discharge_date"].min()),
    }
    summary = {
        "seed": SEED,
        "cohort_n": int(len(df)),
        "splits": r.split_info,
        "sodium_train_median": float(r.pipelines[BASELINE].named_steps["features"].sodium_median_),
        "experiments": EXPERIMENTS,
        "models": records(r.comparison),
        "dummy": {"model": DUMMY, **dummy_summary},
        "calibration": records(r.calibration),
        "capacity": records(capacity),
        "bootstrap": records(r.bootstrap),
        "importance": records(r.importance),
        "coefficients": records(coef),
        "recommended": r.recommended,
        "app_scoring_model": BASELINE,
        "day71_used_test_outcomes": False,
        "checks": checks,
        "all_passed": all(checks.values()),
    }
    (OUT / "day71_iteration.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    r.comparison.to_csv(OUT / "day71_comparison.csv", index=False)
    r.calibration.to_csv(OUT / "day71_calibration.csv", index=False)
    capacity.to_csv(OUT / "day71_capacity.csv", index=False)
    r.bootstrap.to_csv(OUT / "day71_bootstrap.csv", index=False)
    r.importance.to_csv(OUT / "day71_importance.csv", index=False)
    predictions.to_csv(OUT / "day71_validation_predictions.csv", index=False)
    (OUT / "day71_top_k.sql").write_text(top_k_sql(k) + "\n", encoding="utf-8")

    lines = []

    def say(text=""):
        lines.append(str(text))

    say("Day 71 healthcare capstone: feature engineering and model iteration (simulated data only)")
    for name in ["train", "validation"]:
        s = r.split_info[name]
        say(f"{name}: {s['n']} discharges, {s['readmitted']} readmitted, {s['start']} to {s['end']}")
    say(f"Test: {r.split_info['test']['n']} discharges, not used for Day 71 comparison")
    say(f"Sodium training median: {summary['sodium_train_median']}")
    say()
    say(f"Validation comparison; each model reviews the top {k} discharges")
    say(display_comparison(r.comparison).round(4).to_string(index=False))
    say()
    say("Dummy reference (top-k precision is the expected precision of a random list)")
    say(json.dumps({key: round(float(v), 4) if not isinstance(v, str) else v
                    for key, v in summary["dummy"].items()}))
    say()
    say("Training and validation average precision (overfitting check)")
    say(r.comparison[["model", "train_roc_auc", "roc_auc", "train_average_precision",
                      "average_precision"]].round(4).to_string(index=False))
    say()
    say("Precision at several review capacities")
    say(capacity.pivot(index="capacity", columns="model", values="precision")
        [list(EXPERIMENTS)].round(4).to_string())
    say()
    say("Paired bootstrap differences versus Day 69 baseline")
    say(r.bootstrap.round(4).to_string(index=False))
    say()
    say("Calibration on validation data")
    say(r.calibration.round(4).to_string(index=False))
    say()
    say("Permutation importance: Both features model, drop in validation average precision")
    say(r.importance.round(4).to_string(index=False))
    say()
    say(f"Recommended candidate under the fixed rule: {r.recommended}")
    say("Risk Model and Discharge Assistant continue to use the Day 69 baseline.")
    say("The Day 71 comparison did not use test outcomes.")
    for name, ok in checks.items():
        say(f"Check {name}: {'PASS' if ok else 'FAIL'}")
    say("Day 71 checks: " + ("PASS" if summary["all_passed"] else "FAIL"))
    text = "\n".join(lines) + "\n"
    (ROOT / "run_output.txt").write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
