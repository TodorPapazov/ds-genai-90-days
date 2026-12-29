"""Baseline 30-day readmission model with a temporal split and train-only preprocessing."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from capstone.data import CATEGORICAL, FEATURES, LEAKAGE_COLUMNS, NUMERIC, TARGET, validate_cohort

REVIEW_CAPACITY = 0.30


@dataclass
class TrainedModel:
    pipeline: Pipeline
    dummy: DummyClassifier
    threshold: float
    splits: dict[str, pd.DataFrame]
    report: dict


def temporal_split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Earlier discharges train, the middle period selects the threshold, later ones test."""
    validate_cohort(df)
    d = df.sort_values(["discharge_date", "encounter_id"]).reset_index(drop=True)
    n = len(d)
    if n < 100:
        raise ValueError("at least 100 encounters are required for the three-way split")
    cut1 = d.loc[int(n * 0.60), "discharge_date"]
    cut2 = d.loc[int(n * 0.80), "discharge_date"]
    splits = {
        "train": d[d["discharge_date"] < cut1].copy(),
        "validation": d[(d["discharge_date"] >= cut1) & (d["discharge_date"] < cut2)].copy(),
        "test": d[d["discharge_date"] >= cut2].copy(),
    }
    for name, part in splits.items():
        if part.empty or part[TARGET].nunique() < 2:
            raise ValueError(f"{name} split must contain both outcome classes")
    return splits


def build_pipeline(extra_numeric: list[str] | None = None) -> Pipeline:
    numeric = NUMERIC + list(extra_numeric or [])
    num = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    pre = ColumnTransformer([
        ("num", num, numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("preprocess", pre), ("model", LogisticRegression(max_iter=1000))])


def check_features(columns: list[str]) -> None:
    forbidden = sorted(set(columns) & set(LEAKAGE_COLUMNS))
    if forbidden:
        raise ValueError(f"forbidden model features: {forbidden}")
    if list(columns) != FEATURES:
        raise ValueError("model features must match the approved feature list")


def classification_metrics(y, p, threshold: float) -> dict:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "flagged": int(pred.sum()),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def scoring_metrics(y, p, threshold: float) -> dict:
    out = classification_metrics(y, p, threshold)
    out.update({
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "average_precision": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
    })
    return out


def select_threshold(y, p) -> float:
    """Maximize validation recall while flagging at most the care team's review capacity."""
    p = np.asarray(p)
    y = np.asarray(y)
    candidates = [round(float(t), 2) for t in np.arange(0.02, 0.91, 0.01)]
    feasible = [t for t in candidates if float((p >= t).mean()) <= REVIEW_CAPACITY]
    if not feasible:
        raise ValueError("no candidate threshold satisfies the review capacity")
    return max(feasible, key=lambda t: (recall_score(y, (p >= t).astype(int), zero_division=0), t))


def train_and_evaluate(df: pd.DataFrame) -> TrainedModel:
    check_features(FEATURES)
    splits = temporal_split(df)
    train, val, test = splits["train"], splits["validation"], splits["test"]
    pipe = build_pipeline()
    pipe.fit(train[FEATURES], train[TARGET])
    dummy = DummyClassifier(strategy="prior")
    dummy.fit(train[FEATURES], train[TARGET])

    p_val = pipe.predict_proba(val[FEATURES])[:, 1]
    threshold = select_threshold(val[TARGET], p_val)
    p_test = pipe.predict_proba(test[FEATURES])[:, 1]
    p_dummy = dummy.predict_proba(test[FEATURES])[:, 1]

    # Teaching demonstration only. This model is discarded and never used by the app for scoring.
    leaky_cols = FEATURES + ["post_discharge_calls_30d"]
    leaky = build_pipeline(["post_discharge_calls_30d"])
    leaky.fit(train[leaky_cols], train[TARGET])
    p_leaky = leaky.predict_proba(test[leaky_cols])[:, 1]

    fpr, tpr, _ = roc_curve(test[TARGET], p_test)
    scored = test[["encounter_id", "department", "diagnosis", "age", TARGET]].copy()
    scored["probability"] = p_test
    scored["age_group"] = pd.cut(scored["age"], bins=[17, 49, 64, 79, 100],
                                 labels=["18-49", "50-64", "65-79", "80+"]).astype(str)

    calibration = []
    scored["bin"] = pd.qcut(scored["probability"].rank(method="first"), q=5, labels=False)
    for b, g in scored.groupby("bin"):
        calibration.append({"bin": int(b) + 1, "n": int(len(g)),
                            "mean_predicted": round(float(g["probability"].mean()), 4),
                            "observed": round(float(g[TARGET].mean()), 4)})

    subgroups = []
    for group, g in scored.groupby("age_group"):
        m = classification_metrics(g[TARGET], g["probability"], threshold)
        subgroups.append({"age_group": group, "n": int(len(g)), "readmitted": int(g[TARGET].sum()),
                          "observed_rate": round(float(g[TARGET].mean()), 4),
                          "mean_predicted": round(float(g["probability"].mean()), 4),
                          "recall": m["recall"], "precision": m["precision"], "flagged": m["flagged"]})

    names = pipe.named_steps["preprocess"].get_feature_names_out()
    coefs = pipe.named_steps["model"].coef_[0]
    coefficients = {str(k).split("__", 1)[1]: round(float(v), 4) for k, v in zip(names, coefs)}

    report = {
        "features": FEATURES,
        "splits": {
            name: {"n": int(len(part)), "readmitted": int(part[TARGET].sum()),
                   "rate": round(float(part[TARGET].mean()), 4),
                   "start": str(part["discharge_date"].min()), "end": str(part["discharge_date"].max())}
            for name, part in splits.items()
        },
        "threshold": threshold,
        "sodium_train_median": float(pipe.named_steps["preprocess"].named_transformers_["num"]
                                     .named_steps["impute"].statistics_[NUMERIC.index("sodium")]),
        "validation": scoring_metrics(val[TARGET], p_val, threshold),
        "test_model": scoring_metrics(test[TARGET], p_test, threshold),
        "test_model_at_050": scoring_metrics(test[TARGET], p_test, 0.50),
        "test_dummy": scoring_metrics(test[TARGET], p_dummy, 0.50),
        "test_leakage_demo": scoring_metrics(test[TARGET], p_leaky, 0.50),
        "roc": {"fpr": [round(float(x), 5) for x in fpr], "tpr": [round(float(x), 5) for x in tpr]},
        "calibration": calibration,
        "age_groups": subgroups,
        "coefficients": coefficients,
    }
    return TrainedModel(pipe, dummy, threshold, splits, report)


def threshold_table(trained: TrainedModel, split: str = "test") -> pd.DataFrame:
    part = trained.splits[split]
    p = trained.pipeline.predict_proba(part[FEATURES])[:, 1]
    rows = []
    thresholds = sorted(set([0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, trained.threshold]))
    for t in thresholds:
        rows.append(classification_metrics(part[TARGET], p, t))
    return pd.DataFrame(rows)


def score(trained: TrainedModel, df: pd.DataFrame) -> np.ndarray:
    """Score encounters using only the approved features."""
    return trained.pipeline.predict_proba(df[FEATURES])[:, 1]
