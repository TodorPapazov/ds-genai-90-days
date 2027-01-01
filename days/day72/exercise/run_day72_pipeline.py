"""Day 72: run data quality checks on the original cohort and simulated problem scenarios."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from capstone.data import DATA_PATH, FEATURES, NUMERIC, SEED
from capstone.model import check_features, temporal_split
from capstone.quality import (DUPLICATE_SQL, SCENARIOS, TEST_START, VALIDATION_START,
                              QualityGateError, check_quality, feature_bins,
                              fit_checked_baseline, load_raw, missing_by_department,
                              period_parts, scenario_frame, sql_duplicates)

OUT = ROOT / "outputs"


def records(table: pd.DataFrame) -> list[dict]:
    return json.loads(table.to_json(orient="records", double_precision=10))


def main() -> int:
    OUT.mkdir(exist_ok=True)
    before = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    df = load_raw()
    original = df.copy(deep=True)
    frames = {name: scenario_frame(df, name) for name in SCENARIOS}
    reports = {name: check_quality(frame) for name, frame in frames.items()}

    mixed = reports["Mixed data errors"]
    duplicate_sql = sql_duplicates(frames["Mixed data errors"])
    pandas_counts = frames["Mixed data errors"]["encounter_id"].value_counts()
    pandas_dups = pandas_counts[pandas_counts > 1].sort_index()
    sql_ok = (duplicate_sql["encounter_id"].tolist() == pandas_dups.index.tolist()
              and duplicate_sql["copies"].tolist() == [int(x) for x in pandas_dups.tolist()])

    pipe = fit_checked_baseline(df)
    splits = temporal_split(df)
    parts = period_parts(df)
    same_split = all(set(parts[n]["encounter_id"]) == set(splits[n]["encounter_id"])
                     for n in splits)
    imputer = pipe.named_steps["preprocess"].named_transformers_["num"].named_steps["impute"]
    learned = float(imputer.statistics_[NUMERIC.index("sodium")])

    blocked = []
    allowed = []
    for name, report in reports.items():
        if report.status == "FAIL":
            try:
                fit_checked_baseline(frames[name])
            except QualityGateError:
                blocked.append(name)
        else:
            allowed.append(name)

    rejected_features = {}
    for extra in ["post_discharge_calls_30d", "readmitted_30d", "patient_id"]:
        try:
            check_features([*FEATURES, extra])
            rejected_features[extra] = False
        except ValueError:
            rejected_features[extra] = True

    distributions = {}
    for name in ["Original cohort", "Shifted later period"]:
        p = period_parts(frames[name])
        distributions[name] = {}
        for c in ["age", "sodium"]:
            e, a, labels, _ = feature_bins(p["train"], p["test"], c)
            distributions[name][c] = {
                "labels": labels,
                "train": (e / e.sum()).round(6).tolist(),
                "test": (a / a.sum()).round(6).tolist(),
            }

    expected_status = {name: "FAIL" for name in SCENARIOS}
    expected_status["Original cohort"] = "PASS"
    expected_status["Shifted later period"] = "WARN"

    after = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    checks = {
        "original cohort passes every check": reports["Original cohort"].status == "PASS",
        "fixed periods match the Day 69 temporal split": same_split,
        "every scenario has the expected status": all(
            reports[n].status == expected_status[n] for n in SCENARIOS),
        "every failing scenario is blocked before training": blocked == [
            n for n in SCENARIOS if expected_status[n] == "FAIL"],
        "forbidden model inputs are rejected": all(rejected_features.values()),
        "SQL agrees with pandas duplicate counts": bool(sql_ok),
        "imputation uses the training median": learned == float(splits["train"]["sodium"].median()),
        "source data remains unchanged": bool(before == after and df.equals(original)),
    }
    departments = missing_by_department(df)
    summary = {
        "seed": SEED,
        "injection_seed": 72,
        "validation_start": VALIDATION_START,
        "test_start": TEST_START,
        "thresholds": {"psi_moderate": 0.10, "psi_large": 0.25,
                       "sodium_missing_limit": 0.15, "missing_change_limit": 0.05},
        "sodium_train_median": learned,
        "scenarios": {n: r.summary() for n, r in reports.items()},
        "periods": records(reports["Original cohort"].periods),
        "original_missingness": records(reports["Original cohort"].missingness),
        "mixed_missingness": records(mixed.missingness),
        "departments": records(departments),
        "distributions": distributions,
        "mixed_issues": records(mixed.issues),
        "duplicate_encounters": records(duplicate_sql),
        "leakage": records(reports["Original cohort"].leakage),
        "blocked_scenarios": blocked,
        "allowed_scenarios": allowed,
        "rejected_features": rejected_features,
        "day72_used_test_outcomes": False,
        "checks": {k: bool(v) for k, v in checks.items()},
        "all_passed": bool(all(checks.values())),
    }
    (OUT / "day72_quality.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    def combine(attr):
        tables = []
        for name, report in reports.items():
            t = getattr(report, attr).copy()
            t.insert(0, "scenario", name)
            tables.append(t)
        return pd.concat(tables, ignore_index=True)

    combine("checks").to_csv(OUT / "day72_checks.csv", index=False)
    combine("issues").to_csv(OUT / "day72_issues.csv", index=False)
    drift = combine("drift")
    drift.to_csv(OUT / "day72_drift.csv", index=False)
    mixed_frame = frames["Mixed data errors"]
    # Show which rows would be held for review. Values themselves remain unchanged.
    quarantine = pd.DataFrame({"row_number": mixed.quarantined_rows})
    if len(quarantine):
        quarantine["encounter_id"] = [
            mixed_frame.iloc[n - 1]["encounter_id"] for n in mixed.quarantined_rows]
        quarantine["rules"] = [
            "; ".join(mixed.issues.loc[mixed.issues["row_number"] == n, "rule"])
            for n in mixed.quarantined_rows]
    quarantine.to_csv(OUT / "day72_quarantine.csv", index=False)
    departments.to_csv(OUT / "day72_department_missingness.csv", index=False)
    (OUT / "day72_duplicates.sql").write_text(DUPLICATE_SQL + "\n", encoding="utf-8")

    lines = []

    def say(text=""):
        lines.append(str(text))

    say("Day 72 healthcare capstone: data quality checks (simulated data only)")
    say(f"Original cohort: {len(df)} discharges, {len(df.columns)} columns")
    say(reports["Original cohort"].periods.to_string(index=False))
    say()
    say("Scenario summary")
    rows = []
    for name, r in reports.items():
        rows.append({
            "scenario": name,
            "status": r.status,
            "rows": r.rows,
            "failed_checks": int((r.checks["status"] == "FAIL").sum()),
            "row_issues": len(r.issues),
            "affected_rows": len(r.quarantined_rows),
            "drift_warnings": int((r.drift["status"] == "WARN").sum()),
            "leakage_failures": int((r.leakage["status"] == "FAIL").sum()),
        })
    say(pd.DataFrame(rows).to_string(index=False))
    say()
    say("Mixed data errors: failed checks")
    say(mixed.checks.loc[mixed.checks["status"] == "FAIL",
                         ["rule", "failed_count"]].to_string(index=False))
    say()
    say("Missing sodium by period")
    for name in ["Original cohort", "Mixed data errors"]:
        m = reports[name].missingness.set_index("column").loc["sodium"]
        say(f"{name}: all {m['missing']}/{reports[name].rows} ({m['missing_rate']:.2%}); "
            + "; ".join(f"{p} {m[p]:.2%}" for p in ["train", "validation", "test"]))
    say()
    say("Drift from training: population stability index")
    for name in ["Original cohort", "Shifted later period", "Mixed data errors"]:
        say(name)
        say(reports[name].drift.pivot(index="feature", columns="period", values="psi")
            [["validation", "test"]].round(4).to_string())
        say()
    say(f"Sodium training median: {learned}")
    say("Scenarios are copies held in memory. Other app pages continue to use the original cohort.")
    say("The Day 72 checks did not use test outcomes.")
    for name, ok in checks.items():
        say(f"Check {name}: {'PASS' if ok else 'FAIL'}")
    say("Day 72 checks: " + ("PASS" if summary["all_passed"] else "FAIL"))
    text = "\n".join(lines) + "\n"
    (ROOT / "run_output.txt").write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
