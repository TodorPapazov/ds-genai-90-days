"""Day 71: reusable feature pipeline and validation-only model iteration."""
from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (auc, average_precision_score, brier_score_loss, log_loss,
                             precision_recall_curve, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from capstone.data import FEATURES, TARGET
from capstone.deep_eda import wilson
from capstone.model import REVIEW_CAPACITY, build_pipeline, check_features, temporal_split

SODIUM = "sodium_distance"
INTERACTION = "older_lives_alone"
BASELINE = "Day 69 baseline"
DUMMY = "Dummy (training rate)"

# A small, fixed experiment list. Every model receives the same approved input columns.
EXPERIMENTS = {
    "Day 69 baseline": {"extra": [], "kind": "logistic", "C": 1.0,
                        "description": "Original Day 69 logistic regression"},
    "Sodium distance": {"extra": [SODIUM], "kind": "logistic", "C": 1.0,
                        "description": "Add distance of sodium from the training median"},
    "Older, lives alone": {"extra": [INTERACTION], "kind": "logistic", "C": 1.0,
                           "description": "Add the age 80+ and living-alone interaction"},
    "Both features": {"extra": [SODIUM, INTERACTION], "kind": "logistic", "C": 1.0,
                      "description": "Add both Day 70 candidate features"},
    "Both, stronger penalty": {"extra": [SODIUM, INTERACTION], "kind": "logistic", "C": 0.1,
                               "description": "Both features with stronger L2 regularization (C=0.1)"},
    "Gradient boosting": {"extra": [SODIUM, INTERACTION], "kind": "boosting", "C": None,
                          "description": "Small hist gradient boosting model with both features"},
}


class DischargeFeatures(TransformerMixin, BaseEstimator):
    """Learn the sodium center during fit and reuse it for every later prediction."""

    def __init__(self, extra=()):
        self.extra = extra

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("DischargeFeatures expects a pandas DataFrame")
        check_features(list(X.columns))
        unknown = sorted(set(self.extra) - {SODIUM, INTERACTION})
        if unknown:
            raise ValueError(f"unknown engineered features: {unknown}")
        median = float(X["sodium"].median())
        if not np.isfinite(median):
            raise ValueError("training data needs at least one recorded sodium value")
        self.sodium_median_ = median
        self.feature_names_in_ = np.asarray(FEATURES, dtype=object)
        self.n_features_in_ = len(FEATURES)
        return self

    def transform(self, X):
        check_is_fitted(self, "sodium_median_")
        if not isinstance(X, pd.DataFrame):
            raise TypeError("DischargeFeatures expects a pandas DataFrame")
        check_features(list(X.columns))
        d = X.copy()
        if SODIUM in self.extra:
            d[SODIUM] = (d["sodium"] - self.sodium_median_).abs()
        if INTERACTION in self.extra:
            d[INTERACTION] = ((d["age"] >= 80) & (d["lives_alone"] == 1)).astype(int)
        return d

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "sodium_median_")
        extra = [c for c in [SODIUM, INTERACTION] if c in self.extra]
        return np.asarray(FEATURES + extra, dtype=object)


def build_iteration_pipeline(extra=(), kind: str = "logistic", C: float | None = 1.0) -> Pipeline:
    """One pipeline from the approved discharge columns to a predicted probability."""
    extra = tuple(c for c in [SODIUM, INTERACTION] if c in extra)
    tail = build_pipeline(list(extra))
    if kind == "logistic":
        if float(C) != 1.0:
            # scikit-learn 1.8 and later support alpha; older versions use C.
            params = LogisticRegression().get_params()
            if "alpha" in params:
                tail.set_params(model=LogisticRegression(alpha=1.0 / float(C), max_iter=1000))
            else:
                tail.set_params(model=LogisticRegression(C=float(C), max_iter=1000))
    elif kind == "boosting":
        tail.set_params(model=HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.05, max_leaf_nodes=7, min_samples_leaf=30,
            l2_regularization=1.0, early_stopping=False, random_state=71))
    else:
        raise ValueError(f"unknown model kind: {kind}")
    return Pipeline([
        ("features", DischargeFeatures(extra=extra)),
        ("preprocess", tail.named_steps["preprocess"]),
        ("model", tail.named_steps["model"]),
    ])


def experiment_pipeline(name: str) -> Pipeline:
    e = EXPERIMENTS[name]
    p = build_iteration_pipeline(e["extra"], e["kind"], 1.0 if e["C"] is None else e["C"])
    return clone(p)


def capacity_count(n: int, capacity: float = REVIEW_CAPACITY) -> int:
    """Largest whole number of discharges that does not exceed the review capacity."""
    if not 0 < capacity <= 1:
        raise ValueError("review capacity must be greater than 0 and at most 1")
    return max(1, int(math.floor(n * capacity + 1e-9)))


def rank_indices(p) -> np.ndarray:
    """Highest probability first. Exact ties keep the earlier row, as stored in time order."""
    return np.argsort(-np.asarray(p, dtype=float), kind="stable")


def top_k_metrics(y, p, capacity: float = REVIEW_CAPACITY) -> dict:
    y = np.asarray(y, dtype=int)
    if len(y) == 0 or len(y) != len(p):
        raise ValueError("outcomes and predictions must have the same nonzero length")
    k = capacity_count(len(y), capacity)
    idx = rank_indices(p)[:k]
    tp = int(y[idx].sum())
    positives = int(y.sum())
    prevalence = float(y.mean())
    precision = tp / k
    low, high = wilson(tp, k)
    return {
        "capacity": float(capacity), "k": k, "readmitted_in_top_k": tp,
        "precision": precision, "recall": tp / positives if positives else 0.0,
        "lift": precision / prevalence if prevalence else 0.0,
        "precision_ci_low": low, "precision_ci_high": high,
    }


def calibration_table(y, p, bins: int = 5) -> pd.DataFrame:
    """Calibration bins with nearly equal numbers of discharges."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    if len(y) < bins:
        raise ValueError("not enough rows for the calibration bins")
    order = np.argsort(p, kind="stable")
    rows = []
    for i, idx in enumerate(np.array_split(order, bins)):
        observed = float(y[idx].mean())
        low, high = wilson(int(y[idx].sum()), len(idx))
        rows.append({"bin": i + 1, "n": int(len(idx)), "readmitted": int(y[idx].sum()),
                     "mean_predicted": float(p[idx].mean()), "observed": observed,
                     "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def evaluate(y, p, capacity: float = REVIEW_CAPACITY) -> dict:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    precision, recall, _ = precision_recall_curve(y, p)
    cal = calibration_table(y, p)
    ece = float((cal["n"] * (cal["mean_predicted"] - cal["observed"]).abs()).sum() / len(y))
    top = top_k_metrics(y, p, capacity)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "pr_auc_trapezoid": float(auc(recall, precision)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "ece": ece,
        "mean_predicted": float(p.mean()),
        "observed_rate": float(y.mean()),
        "k": top["k"],
        "top_k_readmitted": top["readmitted_in_top_k"],
        "top_k_precision": top["precision"],
        "top_k_recall": top["recall"],
        "top_k_lift": top["lift"],
    }


def capacity_table(validation: pd.DataFrame, predictions: dict, capacity: float) -> pd.DataFrame:
    y = validation[TARGET].to_numpy(dtype=int)
    rows = []
    for name, p in predictions.items():
        rows.append({"model": name, **top_k_metrics(y, p, capacity)})
    return pd.DataFrame(rows)


def review_list(validation: pd.DataFrame, p, capacity: float = REVIEW_CAPACITY) -> pd.DataFrame:
    """Ranked validation discharges for retrospective human review. No notes are included."""
    k = capacity_count(len(validation), capacity)
    idx = rank_indices(p)[:k]
    d = validation.iloc[idx][["encounter_id", "discharge_date", "department", "age", TARGET]].copy()
    d.insert(0, "rank", np.arange(1, k + 1))
    d.insert(4, "probability", np.asarray(p, dtype=float)[idx])
    return d.reset_index(drop=True)


def paired_bootstrap(y, predictions: dict, capacity: float = REVIEW_CAPACITY,
                     n_boot: int = 300, seed: int = 71) -> pd.DataFrame:
    """Resample the same validation rows for every model. Fitted models stay fixed."""
    y = np.asarray(y, dtype=int)
    functions = {
        "roc_auc": roc_auc_score,
        "average_precision": lambda yy, pp: average_precision_score(yy, pp),
        "brier": lambda yy, pp: brier_score_loss(yy, pp),
        "top_k_precision": lambda yy, pp: top_k_metrics(yy, pp, capacity)["precision"],
    }
    rng = np.random.default_rng(seed)
    names = [n for n in predictions if n != BASELINE]
    values = {(n, m): [] for n in names for m in functions}
    done = 0
    attempts = 0
    while done < n_boot and attempts < max(1, n_boot) * 20:
        attempts += 1
        # Preserve original row order so exact ties keep the same convention.
        idx = np.sort(rng.integers(0, len(y), len(y)))
        yy = y[idx]
        if len(np.unique(yy)) < 2:
            continue
        base = {m: f(yy, predictions[BASELINE][idx]) for m, f in functions.items()}
        for n in names:
            pp = predictions[n][idx]
            for m, f in functions.items():
                values[(n, m)].append(float(f(yy, pp) - base[m]))
        done += 1
    rows = []
    for (n, m), v in values.items():
        f = functions[m]
        lo, hi = np.quantile(v, [0.025, 0.975]) if v else (np.nan, np.nan)
        rows.append({"model": n, "metric": m,
                     "difference": float(f(y, predictions[n]) - f(y, predictions[BASELINE])),
                     "ci_low": float(lo), "ci_high": float(hi), "samples": len(v)})
    return pd.DataFrame(rows)


def permutation_importance_table(pipe: Pipeline, validation: pd.DataFrame,
                                 repeats: int = 10, seed: int = 71) -> pd.DataFrame:
    """Drop in average precision when one original input column is shuffled."""
    X = validation[FEATURES]
    y = validation[TARGET].to_numpy(dtype=int)
    original = float(average_precision_score(y, pipe.predict_proba(X)[:, 1]))
    rng = np.random.default_rng(seed)
    rows = []
    for c in FEATURES:
        drops = []
        for _ in range(repeats):
            shuffled = X.copy()
            shuffled[c] = X[c].iloc[rng.permutation(len(X))].to_numpy()
            drops.append(original - float(average_precision_score(y, pipe.predict_proba(shuffled)[:, 1])))
        rows.append({"feature": c, "mean_drop": float(np.mean(drops)), "std_drop": float(np.std(drops))})
    return pd.DataFrame(rows).sort_values(["mean_drop", "feature"], ascending=[False, True],
                                          kind="stable").reset_index(drop=True)


SQL_TOP_K = """WITH ranked AS (
  SELECT encounter_id, probability, readmitted_30d,
         ROW_NUMBER() OVER (ORDER BY probability DESC, row_order) AS review_rank
  FROM validation_predictions
)
SELECT COUNT(*) AS reviewed,
       COALESCE(SUM(readmitted_30d), 0) AS readmitted,
       1.0 * COALESCE(SUM(readmitted_30d), 0) / NULLIF(COUNT(*), 0) AS precision_at_k
FROM ranked
WHERE review_rank <= {k};"""


def top_k_sql(k: int) -> str:
    return SQL_TOP_K.replace("{k}", str(int(k)))


def sql_top_k(probabilities, y, k: int) -> dict:
    """Equivalent top-k selection in a local in-memory SQLite database."""
    d = pd.DataFrame({"encounter_id": [f"SIM-ENC-{i + 1:04d}" for i in range(len(y))],
                      "row_order": np.arange(len(y)),
                      "probability": np.asarray(probabilities, dtype=float),
                      "readmitted_30d": np.asarray(y, dtype=int)})
    con = sqlite3.connect(":memory:")
    try:
        d.to_sql("validation_predictions", con, index=False)
        r = pd.read_sql_query(top_k_sql(k), con).iloc[0]
    finally:
        con.close()
    return {"reviewed": int(r["reviewed"]), "readmitted": int(r["readmitted"]),
            "precision_at_k": float(r["precision_at_k"])}


@dataclass
class IterationResult:
    pipelines: dict
    train: pd.DataFrame
    validation: pd.DataFrame
    predictions: dict
    comparison: pd.DataFrame
    calibration: pd.DataFrame
    bootstrap: pd.DataFrame
    importance: pd.DataFrame
    recommended: str
    split_info: dict


def recommend(comparison: pd.DataFrame, bootstrap: pd.DataFrame) -> str:
    """Fixed rule: require consistent validation evidence before suggesting a replacement."""
    table = comparison.set_index("model")
    base = table.loc[BASELINE]
    eligible = []
    for name in list(EXPERIMENTS)[1:]:
        row = table.loc[name]
        ap = bootstrap[(bootstrap["model"] == name) & (bootstrap["metric"] == "average_precision")].iloc[0]
        if (ap["ci_low"] > 0 and row["brier"] <= base["brier"]
                and row["top_k_precision"] >= base["top_k_precision"]):
            eligible.append(name)
    if not eligible:
        return BASELINE
    return max(eligible, key=lambda n: table.loc[n, "average_precision"])


def run_iteration(train: pd.DataFrame, validation: pd.DataFrame,
                  n_boot: int = 300, repeats: int = 10) -> IterationResult:
    if train.empty or validation.empty:
        raise ValueError("training and validation data are required")
    if train["discharge_date"].max() >= validation["discharge_date"].min():
        raise ValueError("validation discharges must be later than training discharges")
    if set(train["encounter_id"]) & set(validation["encounter_id"]):
        raise ValueError("training and validation encounters overlap")
    if train[TARGET].nunique() < 2 or validation[TARGET].nunique() < 2:
        raise ValueError("training and validation data must contain both outcome classes")
    train = train.sort_values(["discharge_date", "encounter_id"]).reset_index(drop=True)
    validation = validation.sort_values(["discharge_date", "encounter_id"]).reset_index(drop=True)
    y = validation[TARGET].to_numpy(dtype=int)
    pipelines, predictions, rows, calibrations = {}, {}, [], []
    for name, e in EXPERIMENTS.items():
        pipe = experiment_pipeline(name)
        pipe.fit(train[FEATURES], train[TARGET])
        p = pipe.predict_proba(validation[FEATURES])[:, 1]
        p_train = pipe.predict_proba(train[FEATURES])[:, 1]
        pipelines[name] = pipe
        predictions[name] = p
        rows.append({
            "model": name,
            "added_features": ", ".join(e["extra"]) if e["extra"] else "none",
            "train_roc_auc": float(roc_auc_score(train[TARGET], p_train)),
            "train_average_precision": float(average_precision_score(train[TARGET], p_train)),
            **evaluate(y, p),
        })
        cal = calibration_table(y, p)
        cal.insert(0, "model", name)
        calibrations.append(cal)
    comparison = pd.DataFrame(rows)
    bootstrap = paired_bootstrap(y, predictions, n_boot=n_boot)
    importance = permutation_importance_table(pipelines["Both features"], validation, repeats=repeats)
    info = {name: {"n": int(len(part)), "readmitted": int(part[TARGET].sum()),
                   "start": str(part["discharge_date"].min()), "end": str(part["discharge_date"].max())}
            for name, part in [("train", train), ("validation", validation)]}
    return IterationResult(pipelines, train, validation, predictions, comparison,
                           pd.concat(calibrations, ignore_index=True), bootstrap, importance,
                           recommend(comparison, bootstrap), info)


def iteration_from_cohort(df: pd.DataFrame, n_boot: int = 300, repeats: int = 10) -> IterationResult:
    splits = temporal_split(df)
    result = run_iteration(splits["train"], splits["validation"], n_boot=n_boot, repeats=repeats)
    result.split_info["test"] = {"n": int(len(splits["test"]))}
    return result
