"""Day 73 tests for probability calibration and the Calibration page."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from capstone.calibration import (COLUMNS, DUMMY, ISOTONIC, METHODS, RAW, SIGMOID, SUBGROUPS,
                                  calibration_splits, check_order, choose_method, fit_calibration,
                                  net_benefit, probability_metrics, reliability, run_calibration,
                                  sql_departments, subgroup_table)
from capstone.data import FEATURES, NUMERIC, TARGET, load_cohort
from capstone.model import REVIEW_CAPACITY, build_pipeline, temporal_split
from capstone.quality import QualityGateError


@pytest.fixture(scope="module")
def cohort():
    return load_cohort()


@pytest.fixture(scope="module")
def result(cohort):
    return run_calibration(cohort, n_boot=100)


def test_four_periods_preserve_original_split(cohort, result):
    s = temporal_split(cohort)
    p = result.parts
    assert [len(p[n]) for n in ["train", "calibration", "selection", "test"]] == [1436, 233, 240, 491]
    assert list(p["calibration"]["encounter_id"]) + list(p["selection"]["encounter_id"]) == list(
        s["validation"]["encounter_id"])
    assert list(p["test"]["encounter_id"]) == list(s["test"]["encounter_id"])
    check_order(p)
    dates = [set(d["discharge_date"]) for d in p.values()]
    for i in range(len(dates)):
        for j in range(i + 1, len(dates)):
            assert not dates[i] & dates[j]


def test_overlapping_periods_are_rejected(result):
    p = result.parts
    with pytest.raises(ValueError):
        check_order({"train": p["train"], "calibration": p["train"]})
    with pytest.raises(ValueError):
        check_order({"later": p["test"], "earlier": p["train"]})


def test_validation_with_one_date_is_rejected(cohort):
    d = cohort.copy()
    v = temporal_split(d)["validation"]
    d.loc[d["encounter_id"].isin(v["encounter_id"]), "discharge_date"] = "2026-07-01"
    with pytest.raises(ValueError, match="empty"):
        calibration_splits(d)


def test_base_model_and_preprocessing_are_unchanged(result):
    p = result.parts
    X = p["test"][FEATURES]
    base = build_pipeline().fit(p["train"][FEATURES], p["train"][TARGET])
    expected = base.predict_proba(X)[:, 1]
    np.testing.assert_allclose(result.model.base.predict_proba(X)[:, 1], expected)
    for c in result.model.calibrators.values():
        inner = c.calibrated_classifiers_[0].estimator
        np.testing.assert_allclose(inner.predict_proba(X)[:, 1], expected)
    imputer = result.model.base.named_steps["preprocess"].named_transformers_["num"].named_steps["impute"]
    assert imputer.statistics_[NUMERIC.index("sodium")] == p["train"]["sodium"].median()


@pytest.mark.parametrize("method", METHODS)
def test_probabilities_are_valid_and_ordered(result, method):
    d = result.scored["test"].sort_values("p_uncalibrated")
    p = d[COLUMNS[method]].to_numpy()
    assert np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()
    assert (np.diff(p) >= -1e-12).all()


def test_isotonic_creates_ties(result):
    d = result.scored["test"]
    assert d[COLUMNS[ISOTONIC]].nunique() < d[COLUMNS[SIGMOID]].nunique() / 2


def test_selection_uses_lowest_brier(result):
    s = result.metrics[(result.metrics["period"] == "selection") & result.metrics["model"].isin(METHODS)]
    best = s.loc[s["brier"].idxmin(), "model"]
    assert result.model.selected == best
    tie = pd.DataFrame({"model": METHODS, "brier": [0.1, 0.1, 0.1]})
    assert choose_method(tie) == RAW


@pytest.mark.parametrize("method", METHODS)
def test_locked_threshold_respects_selection_capacity(result, method):
    m = result.model
    d = result.scored["selection"]
    flags = d[COLUMNS[method]] >= m.thresholds[method]
    assert flags.mean() <= REVIEW_CAPACITY
    t = result.thresholds
    row = t[(t["period"] == "test") & (t["model"] == method) &
            (t["policy"] == "Locked capacity threshold")].iloc[0]
    assert row["threshold"] == m.thresholds[method]
    assert row["tp"] + row["fp"] + row["tn"] + row["fn"] == len(result.parts["test"])


def test_test_outcomes_do_not_change_fitted_choices(cohort, result):
    d = cohort.copy()
    test_ids = set(result.parts["test"]["encounter_id"])
    mask = d["encounter_id"].isin(test_ids)
    y = d.loc[mask, TARGET].to_numpy().copy()
    y[0] = 1 - y[0]
    d.loc[mask, TARGET] = y
    changed = run_calibration(d, n_boot=20)
    assert changed.model.selected == result.model.selected
    assert changed.model.thresholds == result.model.thresholds
    for m in [*METHODS, DUMMY]:
        np.testing.assert_allclose(changed.scored["test"][COLUMNS[m]], result.scored["test"][COLUMNS[m]])
    assert not np.isclose(changed.metrics.query("period == 'test'").iloc[0]["observed_rate"],
                          result.metrics.query("period == 'test'").iloc[0]["observed_rate"])


def test_selection_period_does_not_fit_calibrators(result):
    p = result.parts
    selection = p["selection"].copy()
    selection[TARGET] = 1 - selection[TARGET]
    changed = fit_calibration(p["train"], p["calibration"], selection, base=result.model.base)
    pd.testing.assert_frame_equal(
        changed.predict(p["test"])[[COLUMNS[m] for m in METHODS]],
        result.model.predict(p["test"])[[COLUMNS[m] for m in METHODS]])


def test_metrics_known_example():
    y = np.array([0, 0, 0, 0, 0, 1, 0, 1, 1, 1])
    p = np.array([0.1] * 5 + [0.6] * 5)
    m = probability_metrics(y, p, reference=0.4, bins=2)
    assert m["brier"] == pytest.approx(np.mean((p - y) ** 2))
    assert m["ece"] == pytest.approx((0.1 + 0.2) / 2)
    assert m["mean_predicted"] == pytest.approx(0.35)
    assert m["gap"] == pytest.approx(-0.05)
    assert m["expected_readmissions"] == pytest.approx(3.5)


@pytest.mark.parametrize("strategy", ["quantile", "uniform"])
@pytest.mark.parametrize("bins", [5, 10])
def test_reliability_counts_every_row(result, strategy, bins):
    d = result.scored["test"]
    t = reliability(d[TARGET], d[COLUMNS[ISOTONIC]], bins=bins, strategy=strategy)
    assert t["n"].sum() == len(d)
    assert t["readmitted"].sum() == d[TARGET].sum()
    assert (t["ci_low"] <= t["observed"] + 1e-12).all()
    assert (t["ci_high"] >= t["observed"] - 1e-12).all()


def test_uniform_bins_include_zero_and_one():
    t = reliability([0, 0, 1, 1], [0.0, 0.2, 0.5, 1.0], bins=2, strategy="uniform")
    assert list(t["n"]) == [2, 2]


@pytest.mark.parametrize("y,p", [
    ([], []),
    ([0, 1], [0.2]),
    ([0, 2], [0.2, 0.3]),
    ([0, 1], [-0.1, 0.3]),
    ([0, 1], [0.2, 1.1]),
    ([0, 1], [0.2, np.nan]),
])
def test_invalid_metric_inputs(y, p):
    with pytest.raises(ValueError):
        probability_metrics(y, p, reference=0.2, bins=2)


def test_invalid_bin_settings():
    with pytest.raises(ValueError):
        reliability([0, 1], [0.1, 0.2], bins=5)
    with pytest.raises(ValueError):
        reliability([0, 1], [0.1, 0.2], bins=2, strategy="other")


@pytest.mark.parametrize("by", list(SUBGROUPS.values()))
def test_subgroups_cover_test_period(result, by):
    d = result.scored["test"]
    t = subgroup_table(d, result.model, by)
    for m in METHODS:
        g = t[t["model"] == m]
        assert g["n"].sum() == len(d)
        assert g["readmitted"].sum() == d[TARGET].sum()
        assert np.average(g["mean_predicted"], weights=g["n"]) == pytest.approx(d[COLUMNS[m]].mean())
        assert (g["small_group"] == ((g["n"] < 50) | (g["readmitted"] < 10))).all()


def test_sql_matches_department_summary(result):
    d = result.scored["test"]
    sql = sql_departments(d).set_index("department")
    t = subgroup_table(d, result.model, "department")
    t = t[t["model"] == result.model.selected].set_index("group").loc[sql.index]
    np.testing.assert_allclose(sql["mean_selected"], t["mean_predicted"])
    np.testing.assert_allclose(sql["brier_selected"], t["brier"])
    assert list(sql["discharges"]) == list(t["n"])


def test_net_benefit_known_example():
    y = [1, 1, 0, 0]
    p = [0.8, 0.1, 0.7, 0.2]
    nb = net_benefit(y, p, 0.5)
    assert nb["model_net_benefit"] == pytest.approx(0.0)
    assert nb["review_all_net_benefit"] == pytest.approx(0.0)
    with pytest.raises(ValueError):
        net_benefit(y, p, 0.0)


def test_bootstrap_is_ordered(result):
    b = result.bootstrap
    assert len(b) == 2
    assert (b["ci_low"] <= b["ci_high"]).all()
    assert (b["samples"] == 100).all()


def test_quality_gate_blocks_bad_data(cohort):
    d = cohort.copy()
    d.loc[0, "age"] = np.nan
    with pytest.raises(QualityGateError):
        run_calibration(d, n_boot=10)


def test_predictions_ignore_outcome_and_post_discharge_fields(result):
    d = result.parts["test"].copy()
    expected = result.model.predict(d)
    d[TARGET] = 1 - d[TARGET]
    d["post_discharge_calls_30d"] = 30
    d["note_text"] = "changed"
    pd.testing.assert_frame_equal(result.model.predict(d), expected)


def test_saved_outputs(result):
    saved = json.loads((ROOT / "outputs" / "day73_calibration.json").read_text(encoding="utf-8"))
    assert saved["all_passed"]
    assert saved["test_used_for_fitting_or_selection"] is False
    assert saved["selected_method"] == result.model.selected
    for m in METHODS:
        row = result.metrics[(result.metrics["period"] == "test") & (result.metrics["model"] == m)].iloc[0]
        assert saved["metrics"]["test"][m]["brier"] == pytest.approx(row["brier"])
    pred = pd.read_csv(ROOT / "outputs" / "day73_predictions.csv")
    assert len(pred) == 233 + 240 + 491
    assert "note_text" not in pred.columns


def app():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    at.switch_page("views/calibration.py").run()
    assert not at.exception
    return at


def test_calibration_page_test_period(result):
    at = app()
    assert at.title[0].value == "Probability calibration"
    assert at.metric[0].value == "17.9%"
    assert any(result.model.selected in x.value for x in at.success)
    at.checkbox(key="cal_intervals").set_value(True).run()
    assert not at.exception
    at.radio(key="cal_bins").set_value(10).run()
    assert not at.exception
    t = result.scored["test"]
    ece = probability_metrics(t[TARGET], t["p_selected"], result.model.reference, bins=10)["ece"]
    assert at.metric[3].value == f"{ece:.4f}"


def test_calibration_page_periods_and_subgroups():
    at = app()
    for label in list(at.selectbox(key="cal_group").options):
        at.selectbox(key="cal_group").set_value(label).run()
        assert not at.exception
    options = list(at.selectbox(key="cal_period").options)
    at.selectbox(key="cal_period").set_value(options[1]).run()
    assert not at.exception
    assert at.metric[0].value == "15.0%"
    at.selectbox(key="cal_period").set_value(options[2]).run()
    assert not at.exception
    assert any("optimistic" in w.value for w in at.warning)
    encounters = list(at.selectbox(key="cal_encounter").options)
    at.selectbox(key="cal_encounter").set_value(encounters[-1]).run()
    assert not at.exception


def test_calibration_page_threshold(result):
    at = app()
    at.slider(key="cal_threshold").set_value(0.02).run()
    assert not at.exception
    assert any("above the assumed review capacity" in w.value for w in at.warning)
    at.slider(key="cal_threshold").set_value(0.90).run()
    assert not at.exception
    assert not any("above the assumed review capacity" in w.value for w in at.warning)
    at.selectbox(key="cal_method").set_value(ISOTONIC).run()
    assert not at.exception
    assert any(f"{result.model.thresholds[result.model.selected]:.2f}" in x.value for x in at.success)
