"""Day 72 tests for data quality checks and the Data Quality page."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from capstone.data import DATA_PATH, FEATURES, NUMERIC, ContractError
from capstone.model import temporal_split
from capstone.quality import (SCENARIOS, QualityGateError, check_quality, feature_bins,
                              fit_checked_baseline, inject_problems, leakage_report, load_raw,
                              period_parts, psi, scenario_frame, sql_duplicates)


@pytest.fixture(scope="module")
def cohort():
    return load_raw()


@pytest.fixture(scope="module")
def mixed_report(cohort):
    return check_quality(scenario_frame(cohort, "Mixed data errors"))


def rule(report, name):
    return report.checks.set_index("rule").loc[name]


def test_original_cohort_passes(cohort):
    r = check_quality(cohort)
    assert r.status == "PASS"
    assert r.rows == 2400
    assert r.issues.empty
    assert len(r.drift) == 16
    assert len(r.leakage) == 12


def test_fixed_periods_match_temporal_split(cohort):
    parts = period_parts(cohort)
    splits = temporal_split(cohort)
    for name in splits:
        assert set(parts[name]["encounter_id"]) == set(splits[name]["encounter_id"])


def test_mixed_errors_collect_all_issues(mixed_report):
    r = mixed_report
    assert r.status == "FAIL"
    assert r.rows == 2407
    assert len(r.issues) == 30
    assert len(r.quarantined_rows) == 26
    assert set(r.issues.columns) >= {"row_number", "encounter_id", "rule", "observed", "expected"}


def test_injection_does_not_change_source(cohort):
    before = cohort.copy(deep=True)
    digest = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    for name in SCENARIOS:
        check_quality(scenario_frame(cohort, name))
    pd.testing.assert_frame_equal(cohort, before)
    assert hashlib.sha256(DATA_PATH.read_bytes()).hexdigest() == digest


def test_injection_is_reproducible(cohort):
    a = inject_problems(cohort, ["missing", "invalid", "duplicates"])
    b = inject_problems(cohort, ["missing", "invalid", "duplicates"])
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize("column,value,name", [
    ("age", 17, "age.range"),
    ("age", 101, "age.range"),
    ("age", 50.5, "age.range"),
    ("sodium", np.inf, "sodium.range"),
    ("sodium", 114.9, "sodium.range"),
    ("lives_alone", 2, "lives_alone.range"),
    ("discharge_date", "not a date", "discharge_date.format"),
    ("discharge_date", "2026-11-20", "discharge_date.follow_up"),
    ("diagnosis", "Unknown condition", "diagnosis.allowed"),
    ("department", "Unknown department", "department.consistent"),
    ("simulated", 0, "simulated.only"),
    ("note_text", " ", "note_text.present"),
    ("encounter_id", "OTHER-1", "encounter_id.format"),
])
def test_invalid_value_is_located(cohort, column, value, name):
    d = cohort.copy()
    d[column] = d[column].astype(object if isinstance(value, str) else float)
    if isinstance(value, str):
        d[column] = d[column].astype(object)
    d.loc[5, column] = value
    r = check_quality(d)
    assert r.status == "FAIL"
    found = r.issues[(r.issues["rule"] == name) & (r.issues["row_number"] == 6)]
    assert len(found) == 1
    assert "note omitted" not in " ".join(
        r.issues.loc[r.issues["column"] != "note_text", "observed"])
    assert not any(x in set(cohort["note_text"]) for x in r.issues["observed"])


@pytest.mark.parametrize("column,value", [
    ("age", 18), ("age", 100), ("sodium", 115.0), ("sodium", 160.0),
    ("discharge_date", "2026-10-31"),
])
def test_boundary_values_are_allowed(cohort, column, value):
    d = cohort.copy()
    d.loc[2399, column] = value
    assert check_quality(d).status in {"PASS", "WARN"}


def test_missing_sodium_is_allowed_but_large_change_warns(cohort):
    d = cohort.copy()
    d.loc[0, "sodium"] = np.nan
    assert check_quality(d).status == "PASS"
    d.loc[d.index[-100:], "sodium"] = np.nan
    r = check_quality(d)
    assert r.status == "WARN"
    row = r.drift[(r.drift["feature"] == "sodium") & (r.drift["period"] == "test")].iloc[0]
    assert row["status"] == "WARN"
    assert row["missing_change"] > 0.05


def test_text_sodium_fails_type_check(cohort):
    d = cohort.copy()
    d["sodium"] = d["sodium"].astype(object)
    d.loc[0, "sodium"] = "not recorded"
    r = check_quality(d)
    assert r.status == "FAIL"
    assert rule(r, "sodium.dtype")["status"] == "FAIL"
    assert rule(r, "sodium.range")["failed_count"] == 1


def test_all_sodium_missing_blocks_training(cohort):
    d = cohort.copy()
    d["sodium"] = np.nan
    r = check_quality(d)
    assert rule(r, "sodium.not_all_missing")["status"] == "FAIL"
    with pytest.raises(QualityGateError):
        fit_checked_baseline(d)


def test_exact_and_conflicting_duplicates(cohort):
    d = scenario_frame(cohort, "Duplicate records")
    r = check_quality(d)
    assert rule(r, "encounter_id.unique")["failed_count"] == 6
    assert rule(r, "patient_id.unique")["failed_count"] == 5
    assert d.duplicated(keep="first").sum() == 4
    sql = sql_duplicates(d)
    assert len(sql) == 6
    assert (sql["copies"] == 2).all()
    assert set(sql["encounter_id"]) == set(
        r.issues.loc[r.issues["rule"] == "encounter_id.unique", "encounter_id"])


def test_schema_changes_are_reported(cohort):
    r = check_quality(scenario_frame(cohort, "Changed schema"))
    assert r.status == "FAIL"
    assert rule(r, "schema.missing_columns")["failed_count"] == 1
    assert rule(r, "schema.unexpected_columns")["failed_count"] == 1
    assert rule(r, "medication_count.range")["status"] == "SKIPPED"
    assert r.issues.empty


def test_empty_and_duplicate_columns(cohort):
    assert check_quality(cohort.iloc[0:0]).status == "FAIL"
    d = pd.concat([cohort, cohort[["age"]]], axis=1)
    with pytest.raises(QualityGateError, match="duplicate column"):
        check_quality(d)


def test_psi_basics():
    assert psi(np.array([10, 20, 30]), np.array([20, 40, 60])) == pytest.approx(0)
    assert psi(np.array([10, 0]), np.array([0, 10])) > 1
    assert np.isnan(psi(np.array([0, 0]), np.array([1, 2])))


def test_drift_bins_depend_only_on_training(cohort):
    p = period_parts(cohort)
    shifted = period_parts(scenario_frame(cohort, "Shifted later period"))
    _, _, _, a = feature_bins(p["train"], p["test"], "age")
    _, _, _, b = feature_bins(p["train"], shifted["test"], "age")
    np.testing.assert_array_equal(a, b)


def test_shifted_values_can_be_valid_and_still_drift(cohort):
    d = scenario_frame(cohort, "Shifted later period")
    r = check_quality(d)
    assert r.status == "WARN"
    assert r.issues.empty
    warned = r.drift[r.drift["status"] == "WARN"]
    assert set(warned["feature"]) == {"age", "sodium"}
    assert set(warned["period"]) == {"test"}
    assert (warned["psi"] >= 0.25).all()


@pytest.mark.parametrize("extra", ["post_discharge_calls_30d", "readmitted_30d", "patient_id"])
def test_forbidden_features_block_training(cohort, extra):
    r = leakage_report(cohort, [*FEATURES, extra])
    assert r.set_index("check").loc["features.forbidden", "status"] == "FAIL"
    with pytest.raises(ContractError):
        fit_checked_baseline(cohort, [*FEATURES, extra])


def test_copied_outcome_is_detected(cohort):
    r = check_quality(scenario_frame(cohort, "Possible leakage"))
    assert r.status == "FAIL"
    assert r.leakage.set_index("check").loc["features.copied", "status"] == "FAIL"


def test_overlap_between_periods_is_detected(cohort):
    d = cohort.copy()
    d.loc[2399, "patient_id"] = d.loc[0, "patient_id"]
    r = leakage_report(d).set_index("check")
    assert r.loc["overlap.patient_id.train_test", "status"] == "FAIL"


def test_gate_fits_training_median_and_blocks_errors(cohort):
    pipe = fit_checked_baseline(cohort)
    imputer = pipe.named_steps["preprocess"].named_transformers_["num"].named_steps["impute"]
    assert imputer.statistics_[NUMERIC.index("sodium")] == 139.1
    with pytest.raises(QualityGateError, match="training blocked"):
        fit_checked_baseline(scenario_frame(cohort, "Invalid values"))


def test_test_outcomes_do_not_change_drift(cohort):
    d = cohort.copy()
    test = d["discharge_date"] >= "2026-08-09"
    d.loc[test, "readmitted_30d"] = 1 - d.loc[test, "readmitted_30d"]
    pd.testing.assert_frame_equal(check_quality(cohort).drift, check_quality(d).drift)


def test_saved_outputs():
    saved = json.loads((ROOT / "outputs" / "day72_quality.json").read_text(encoding="utf-8"))
    assert saved["all_passed"]
    assert saved["day72_used_test_outcomes"] is False
    q = pd.read_csv(ROOT / "outputs" / "day72_quarantine.csv")
    assert len(q) == 26


def app():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    at.switch_page("views/quality.py").run()
    assert not at.exception
    return at


def test_quality_page_scenarios():
    at = app()
    assert at.title[0].value == "Data quality"
    assert at.metric[0].value == "2,400"
    assert any("PASS:" in x.value for x in at.success)
    at.selectbox(key="dq_scenario").set_value("Mixed data errors").run()
    assert not at.exception
    assert at.metric[1].value == "26"
    assert any("FAIL:" in x.value for x in at.error)
    at.multiselect(key="dq_rules").set_value(["age.required"]).run()
    assert not at.exception
    at.checkbox(key="dq_only_problems").set_value(False).run()
    assert not at.exception
    at.multiselect(key="dq_rules").set_value([]).run()
    at.selectbox(key="dq_scenario").set_value("Shifted later period").run()
    assert not at.exception
    assert at.metric[2].value == "2"
    assert len(at.warning) == 1


@pytest.mark.parametrize("scenario", ["Missing values", "Invalid values", "Duplicate records",
                                      "Changed schema", "Possible leakage"])
def test_quality_page_other_scenarios(scenario):
    at = app()
    at.selectbox(key="dq_scenario").set_value(scenario).run()
    assert not at.exception
    assert any("FAIL:" in x.value for x in at.error)


def test_quality_page_drift_and_leakage_controls():
    at = app()
    at.selectbox(key="dq_period").set_value("validation").run()
    at.selectbox(key="dq_feature").set_value("diagnosis").run()
    assert not at.exception
    at.checkbox(key="dq_all_missing").set_value(True).run()
    assert not at.exception
    at.multiselect(key="dq_features").set_value([*FEATURES, "post_discharge_calls_30d"]).run()
    assert not at.exception
    assert any("Leakage guard failed" in x.value for x in at.error)
    at.multiselect(key="dq_features").set_value([]).run()
    assert not at.exception
    assert any("Leakage guard failed" in x.value for x in at.error)
