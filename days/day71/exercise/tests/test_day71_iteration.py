"""Day 71 tests for feature pipelines, validation metrics, and the Model Iteration page."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from capstone.data import FEATURES, TARGET, load_cohort
from capstone.deep_eda import add_features
from capstone.iteration import (BASELINE, EXPERIMENTS, INTERACTION, SODIUM, DischargeFeatures,
                                build_iteration_pipeline, calibration_table, capacity_count,
                                capacity_table, experiment_pipeline, iteration_from_cohort,
                                recommend, review_list, run_iteration, sql_top_k, top_k_metrics)
from capstone.model import build_pipeline, temporal_split


@pytest.fixture(scope="module")
def cohort():
    return load_cohort()


@pytest.fixture(scope="module")
def splits(cohort):
    return temporal_split(cohort)


@pytest.fixture(scope="module")
def iteration(cohort):
    return iteration_from_cohort(cohort, n_boot=20, repeats=2)


def test_features_match_day70_and_do_not_mutate(splits):
    train = splits["train"]
    X = train[FEATURES].copy()
    before = X.copy()
    t = DischargeFeatures(extra=(SODIUM, INTERACTION)).fit(X)
    assert t.sodium_median_ == pytest.approx(139.1)
    out = t.transform(X)
    expected = add_features(X, 139.1)[FEATURES + [SODIUM, INTERACTION]]
    pd.testing.assert_frame_equal(out, expected, check_dtype=False)
    pd.testing.assert_frame_equal(X, before)
    assert list(t.get_feature_names_out()) == list(out.columns)
    assert out.loc[X["sodium"].isna(), SODIUM].isna().all()


def test_interaction_boundaries(splits):
    X = splits["train"][FEATURES].head(4).copy()
    X["age"] = [79, 80, 80, 90]
    X["lives_alone"] = [1, 1, 0, 1]
    X["sodium"] = [135.1, 143.1, 139.1, np.nan]
    out = DischargeFeatures(extra=(SODIUM, INTERACTION)).fit(splits["train"][FEATURES]).transform(X)
    assert out[INTERACTION].tolist() == [0, 1, 0, 1]
    assert out[SODIUM].iloc[:3].tolist() == pytest.approx([4.0, 4.0, 0.0])


def test_transform_reuses_training_median(splits):
    train = splits["train"][FEATURES]
    later = splits["validation"][FEATURES].copy()
    later["sodium"] = later["sodium"] + 5
    t = DischargeFeatures(extra=(SODIUM,)).fit(train)
    out = t.transform(later)
    assert t.sodium_median_ == pytest.approx(train["sodium"].median())
    assert np.allclose(out[SODIUM], (later["sodium"] - train["sodium"].median()).abs(), equal_nan=True)


@pytest.mark.parametrize("column", ["post_discharge_calls_30d", "readmitted_30d", "patient_id", "note_text"])
def test_pipeline_rejects_unapproved_columns(splits, column):
    train = splits["train"]
    with pytest.raises(ValueError, match="forbidden"):
        experiment_pipeline("Both features").fit(train[FEATURES + [column]], train[TARGET])


def test_invalid_feature_configuration(splits):
    train = splits["train"][FEATURES]
    with pytest.raises(NotFittedError):
        DischargeFeatures(extra=(SODIUM,)).transform(train)
    with pytest.raises(ValueError, match="unknown engineered"):
        DischargeFeatures(extra=("unknown",)).fit(train)
    empty = train.head(5).copy()
    empty["sodium"] = np.nan
    with pytest.raises(ValueError, match="recorded sodium"):
        DischargeFeatures(extra=(SODIUM,)).fit(empty)
    with pytest.raises(ValueError, match="unknown model"):
        build_iteration_pipeline(kind="unknown")


def test_clone_save_and_load(iteration, splits):
    pipe = iteration.pipelines["Both features"]
    copied = clone(pipe)
    assert copied.named_steps["features"].extra == (SODIUM, INTERACTION)
    restored = pickle.loads(pickle.dumps(pipe))  # Only load a model created locally in this test.
    X = splits["validation"][FEATURES].head(20).copy()
    X.loc[X.index[0], "diagnosis"] = "Unseen diagnosis"
    X.loc[X.index[1], "sodium"] = np.nan
    p = restored.predict_proba(X)[:, 1]
    assert np.isfinite(p).all()
    assert np.allclose(p, pipe.predict_proba(X)[:, 1])


def test_baseline_and_day70_are_reproduced(iteration, splits):
    train, val = splits["train"], splits["validation"]
    baseline = build_pipeline().fit(train[FEATURES], train[TARGET])
    assert np.allclose(baseline.predict_proba(val[FEATURES])[:, 1], iteration.predictions[BASELINE])
    both = [SODIUM, INTERACTION]
    old = build_pipeline(both).fit(add_features(train, 139.1)[FEATURES + both], train[TARGET])
    expected = old.predict_proba(add_features(val, 139.1)[FEATURES + both])[:, 1]
    assert np.allclose(expected, iteration.predictions["Both features"])


def test_top_k_known_values_and_ties():
    y = [1, 0, 1, 0, 1, 0, 0, 0, 0, 1]
    p = [0.8, 0.9, 0.8, 0.1, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1]
    m = top_k_metrics(y, p, .30)
    assert m["k"] == 3 and m["readmitted_in_top_k"] == 2
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(.5)
    assert capacity_count(473, .30) == 141
    assert capacity_count(100, .29) == 29
    for bad in [0, -0.1, 1.1]:
        with pytest.raises(ValueError):
            capacity_count(100, bad)
    tied = sql_top_k([.5] * 10, y, 3)
    assert tied["readmitted"] == top_k_metrics(y, [.5] * 10, .30)["readmitted_in_top_k"] == 2


def test_all_capacities_match_sql(iteration):
    val = iteration.validation
    y = val[TARGET].to_numpy()
    for capacity in [.05, .10, .20, .30]:
        table = capacity_table(val, iteration.predictions, capacity)
        for _, row in table.iterrows():
            sql = sql_top_k(iteration.predictions[row["model"]], y, int(row["k"]))
            assert row["k"] == sql["reviewed"] <= capacity * len(val)
            assert row["readmitted_in_top_k"] == sql["readmitted"]
    ranked = review_list(val, iteration.predictions[BASELINE], .10)
    assert len(ranked) == 47
    assert ranked["probability"].is_monotonic_decreasing
    assert "note_text" not in ranked and "patient_id" not in ranked


def test_calibration_and_probabilities(iteration):
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1, 1, 0])
    cal = calibration_table(y, np.linspace(.1, .9, 10))
    assert cal["n"].sum() == 10 and cal["readmitted"].sum() == y.sum()
    for name, p in iteration.predictions.items():
        c = iteration.calibration[iteration.calibration["model"] == name]
        assert c["n"].sum() == 473 and c["readmitted"].sum() == 72
        assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
        row = iteration.comparison.set_index("model").loc[name]
        assert row["brier"] == pytest.approx(np.mean((p - iteration.validation[TARGET]) ** 2))


def test_test_outcomes_do_not_change_iteration(cohort, splits, iteration):
    changed = cohort.copy()
    mask = changed["encounter_id"].isin(splits["test"]["encounter_id"])
    changed.loc[mask, TARGET] = 1 - changed.loc[mask, TARGET]
    changed.loc[mask, "sodium"] = 120.0
    other = iteration_from_cohort(changed, n_boot=20, repeats=2)
    pd.testing.assert_frame_equal(iteration.comparison, other.comparison)
    pd.testing.assert_frame_equal(iteration.bootstrap, other.bootstrap)
    assert iteration.recommended == other.recommended


def test_excluded_columns_do_not_change_predictions(iteration, splits):
    val = splits["validation"].copy()
    val[TARGET] = 1 - val[TARGET]
    val["post_discharge_calls_30d"] = 30
    for name, pipe in iteration.pipelines.items():
        assert np.allclose(pipe.predict_proba(val[FEATURES])[:, 1], iteration.predictions[name])


def test_rejects_invalid_time_order(splits):
    with pytest.raises(ValueError, match="later"):
        run_iteration(splits["validation"], splits["train"], n_boot=1, repeats=1)


def test_recommendation_rule(iteration):
    comparison = iteration.comparison.copy()
    boot = iteration.bootstrap.copy()
    boot["ci_low"] = -0.01
    assert recommend(comparison, boot) == BASELINE
    base = comparison.set_index("model").loc[BASELINE]
    idx = comparison.index[comparison["model"] == "Both features"][0]
    comparison.loc[idx, "brier"] = base["brier"] - .01
    comparison.loc[idx, "top_k_precision"] = base["top_k_precision"] + .01
    boot.loc[(boot["model"] == "Both features") & (boot["metric"] == "average_precision"), "ci_low"] = .01
    assert recommend(comparison, boot) == "Both features"
    comparison.loc[idx, "brier"] = base["brier"] + .01
    assert recommend(comparison, boot) == BASELINE


def test_saved_results(iteration):
    saved = json.loads((ROOT / "outputs" / "day71_iteration.json").read_text(encoding="utf-8"))
    assert saved["all_passed"] and all(saved["checks"].values())
    assert saved["day71_used_test_outcomes"] is False
    assert saved["app_scoring_model"] == BASELINE
    assert saved["recommended"] == iteration.recommended
    assert [m["model"] for m in saved["models"]] == list(EXPERIMENTS)
    for old, new in zip(saved["models"], iteration.comparison.to_dict("records")):
        for metric in ["roc_auc", "average_precision", "brier", "top_k_precision"]:
            assert old[metric] == pytest.approx(new[metric], abs=1e-8)
    assert set(iteration.importance["feature"]) == set(FEATURES)
    predictions = pd.read_csv(ROOT / "outputs" / "day71_validation_predictions.csv")
    assert predictions["encounter_id"].tolist() == iteration.validation["encounter_id"].tolist()


def start_iteration():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception
    at.switch_page("views/iteration.py").run()
    assert not at.exception
    return at


def test_iteration_page_default_and_capacity():
    at = start_iteration()
    assert at.title[0].value == "Model iteration"
    assert at.metric[0].value == "473"
    assert at.metric[1].value == "141"
    assert at.selectbox(key="it_model").value == "Both features"
    at.slider(key="it_capacity").set_value(10).run()
    assert not at.exception
    assert at.metric[1].value == "47"
    at.slider(key="it_capacity").set_value(5).run()
    assert not at.exception
    assert at.metric[1].value == "23"


def test_iteration_page_every_model():
    at = start_iteration()
    for name in list(EXPERIMENTS)[1:]:
        at.selectbox(key="it_model").set_value(name).run()
        assert not at.exception
        assert any(name in md.value for md in at.markdown)
    at.checkbox(key="it_show_all").set_value(True).run()
    assert not at.exception
    at.checkbox(key="it_all_boot").set_value(True).run()
    assert not at.exception


def test_iteration_page_handles_bad_data(monkeypatch):
    pytest.importorskip("streamlit")
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    import capstone.data as data

    def bad_load(*args, **kwargs):
        raise data.ContractError("simulated contract failure")

    st.cache_resource.clear()
    try:
        # Start on another page before switching, as the navigation needs the main script.
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
        monkeypatch.setattr(data, "load_cohort", bad_load)
        st.cache_resource.clear()
        at.switch_page("views/iteration.py").run()
        assert not at.exception
        assert len(at.error) == 1
        assert "simulated contract failure" in at.error[0].value
    finally:
        st.cache_resource.clear()
