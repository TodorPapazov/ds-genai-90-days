"""Day 70 tests for training analysis, candidate features, and the new Streamlit page."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from capstone.data import FEATURES, TARGET, load_cohort
from capstone.deep_eda import (DIMENSIONS, SODIUM_LABELS, add_features, add_groups, analyze,
                               compare_candidates, sql_sodium, summarize, wilson)
from capstone.model import temporal_split


@pytest.fixture(scope="module")
def cohort():
    return load_cohort()


@pytest.fixture(scope="module")
def splits(cohort):
    return temporal_split(cohort)


@pytest.fixture(scope="module")
def analysis(cohort):
    return analyze(cohort)


def test_wilson_interval():
    low, high = wilson(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-4)
    assert high == pytest.approx(0.7634, abs=1e-4)
    assert wilson(0, 10)[0] == 0
    assert wilson(10, 10)[1] == 1
    assert all(np.isnan(wilson(0, 0)))
    small = wilson(2, 10)
    large = wilson(200, 1000)
    assert small[1] - small[0] > large[1] - large[0]


@pytest.mark.parametrize("dimension", list(DIMENSIONS))
def test_groups_preserve_training_totals(analysis, splits, dimension):
    t = analysis["tables"][dimension]
    assert int(t["discharges"].sum()) == len(splits["train"])
    assert int(t["readmitted"].sum()) == int(splits["train"][TARGET].sum())
    assert (t["ci_low"] <= t["readmission_rate"]).all()
    assert (t["ci_high"] >= t["readmission_rate"]).all()


def test_sodium_boundaries_and_missing(splits):
    d = splits["train"].head(9).copy()
    d["sodium"] = [115.0, 134.9, 135.0, 137.0, 140.9, 141.0, 143.0, 160.0, np.nan]
    g = add_groups(d)
    assert g["sodium_group"].astype(str).tolist() == [
        "<135", "<135", "135-136.9", "137-140.9", "137-140.9", "141-142.9", "143+", "143+", "Missing"]
    sql = sql_sodium(d).set_index("sodium_group")
    py = summarize(g, ["sodium_group"]).set_index("sodium_group")
    assert sql["discharges"].to_dict() == py["discharges"].loc[sql.index].to_dict()
    assert list(sql.index) == SODIUM_LABELS


def test_cross_tables_and_small_groups(analysis, splits):
    for name in ["diagnosis_by_prior", "age_by_living", "monthly"]:
        t = analysis[name]
        assert int(t["discharges"].sum()) == len(splits["train"])
        assert (t["small_group"] == (t["discharges"] < 30)).all()
    empty = add_groups(splits["train"].head(0))
    assert summarize(empty, ["diagnosis"]).empty


def test_features_keep_missing_and_do_not_change_baseline(splits):
    d = splits["train"].head(4).copy()
    d["sodium"] = [135.1, 139.1, 143.1, np.nan]
    before = d.copy()
    f = add_features(d, 139.1)
    assert f["sodium_distance"].iloc[:3].tolist() == pytest.approx([4.0, 0.0, 4.0])
    assert np.isnan(f["sodium_distance"].iloc[3])
    pd.testing.assert_frame_equal(d, before)
    assert "sodium_distance" not in FEATURES
    other = d.copy()
    other[TARGET] = 1 - other[TARGET]
    other["post_discharge_calls_30d"] = 30
    pd.testing.assert_frame_equal(
        add_features(other, 139.1)[["sodium_distance", "older_lives_alone"]],
        f[["sodium_distance", "older_lives_alone"]])


def test_analysis_does_not_use_test_outcomes(cohort, splits, analysis):
    changed = cohort.copy()
    mask = changed["encounter_id"].isin(splits["test"]["encounter_id"])
    changed.loc[mask, TARGET] = 1 - changed.loc[mask, TARGET]
    b = analyze(changed)
    for name in DIMENSIONS:
        pd.testing.assert_frame_equal(analysis["tables"][name], b["tables"][name])
    pd.testing.assert_frame_equal(analysis["validation_sodium"], b["validation_sodium"])


def test_candidates_and_saved_results(analysis):
    saved = json.loads((ROOT / "outputs" / "day70_eda.json").read_text(encoding="utf-8"))
    result = compare_candidates(analysis["train_raw"], analysis["validation_raw"], n_boot=20)
    baseline = json.loads((ROOT / "outputs" / "metrics.json").read_text(encoding="utf-8"))
    first = result["models"][0]
    for metric in ["roc_auc", "average_precision", "brier", "threshold"]:
        assert first[metric] == baseline["model"]["validation"][metric]
    assert result["models"] == saved["comparison"]["models"]
    assert saved["day70_used_test_outcomes"] is False
    assert saved["all_passed"]
    assert all(m["flagged"] / result["validation_n"] <= .30 for m in result["models"])


def test_candidate_comparison_rejects_reversed_time(splits):
    with pytest.raises(ValueError, match="later"):
        compare_candidates(splits["validation"], splits["train"], n_boot=1)


def test_leakage_comparison_is_labeled(analysis):
    a = analysis["associations"].set_index("feature")
    assert a.loc["post_discharge_calls_30d", "use"] == "leakage comparison only"
    assert (a.drop(index="post_discharge_calls_30d")["use"] == "approved or candidate").all()


def start_patterns():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception
    at.switch_page("views/patterns.py").run()
    assert not at.exception
    return at


def test_patterns_page_filters_and_empty_selection(splits):
    at = start_patterns()
    assert at.title[0].value == "Training cohort patterns"
    assert at.metric[0].value == f"{len(splits['train']):,}"
    at.multiselect(key="eda_departments").set_value(["Oncology"]).run()
    assert not at.exception
    n = int((splits["train"]["department"] == "Oncology").sum())
    assert at.metric[0].value == f"{n:,}"
    at.multiselect(key="eda_departments").set_value([]).run()
    assert not at.exception
    assert len(at.warning) == 1


def test_patterns_page_all_dimensions():
    at = start_patterns()
    for name in DIMENSIONS:
        at.selectbox(key="eda_dimension").set_value(name).run()
        assert not at.exception
    at.selectbox(key="eda_rows").set_value("prior_group").run()
    assert not at.exception
    at.selectbox(key="eda_rows").set_value("diagnosis").run()
    at.selectbox(key="eda_cols").set_value("sodium_group").run()
    assert not at.exception
