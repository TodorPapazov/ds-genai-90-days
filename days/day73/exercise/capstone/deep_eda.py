"""Day 70: training-only exploratory analysis and a small feature comparison."""
from __future__ import annotations

import math
import sqlite3

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from capstone.data import FEATURES, NUMERIC, TARGET
from capstone.model import REVIEW_CAPACITY, build_pipeline, check_features, scoring_metrics, select_threshold

SMALL_GROUP = 30

DIMENSIONS = {
    "age_group": "Age group",
    "prior_group": "Prior admissions (12 months)",
    "sodium_group": "Sodium (mmol/L)",
    "stay_group": "Length of stay (days)",
    "living_group": "Living arrangement",
    "comorbidity_group": "Comorbidities",
    "diagnosis": "Diagnosis",
    "department": "Department",
}
SODIUM_LABELS = ["<135", "135-136.9", "137-140.9", "141-142.9", "143+", "Missing"]
CANDIDATES = {
    "Day 69 baseline": [],
    "Add sodium distance": ["sodium_distance"],
    "Add sodium distance and older living alone": ["sodium_distance", "older_lives_alone"],
}


def wilson(events: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% confidence interval for a proportion."""
    if n == 0:
        return float("nan"), float("nan")
    p = events / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    low = 0.0 if events == 0 else max(0.0, center - half)
    high = 1.0 if events == n else min(1.0, center + half)
    return low, high


def add_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Add analysis groups using fixed boundaries. Keep missing sodium as its own group."""
    d = df.copy()
    d["age_group"] = pd.cut(d["age"], [17, 49, 64, 79, 100], labels=["18-49", "50-64", "65-79", "80+"])
    d["prior_group"] = pd.cut(d["prior_admissions_12m"], [-1, 0, 1, 2, 20], labels=["0", "1", "2", "3+"])
    sodium = pd.cut(d["sodium"], [115, 135, 137, 141, 143, 161], right=False,
                    labels=SODIUM_LABELS[:-1])
    sodium = sodium.cat.add_categories(["Missing"]).fillna("Missing")
    d["sodium_group"] = pd.Categorical(sodium, categories=SODIUM_LABELS, ordered=True)
    d["stay_group"] = pd.cut(d["length_of_stay"], [0, 2, 4, 6, 30], labels=["1-2", "3-4", "5-6", "7+"])
    d["living_group"] = pd.Categorical(
        np.where(d["lives_alone"] == 1, "Lives alone", "Does not live alone"),
        categories=["Does not live alone", "Lives alone"])
    d["comorbidity_group"] = pd.cut(d["comorbidity_count"], [-1, 0, 2, 4, 20],
                                    labels=["0", "1-2", "3-4", "5+"])
    d["month"] = d["discharge_date"].astype(str).str[:7]
    return d


def summarize(d: pd.DataFrame, by: list[str], include_empty: bool = False) -> pd.DataFrame:
    """Count discharges and readmissions for each group, with a Wilson interval."""
    overall = float(d[TARGET].mean()) if len(d) else float("nan")
    records = []
    if len(d):
        grouped = d.groupby(by, observed=not include_empty, sort=True, dropna=False)
        for key, g in grouped:
            if not isinstance(key, tuple):
                key = (key,)
            n = int(len(g))
            events = int(g[TARGET].sum())
            low, high = wilson(events, n)
            rate = events / n if n else float("nan")
            rec = {name: str(value) for name, value in zip(by, key)}
            rec.update({
                "discharges": n,
                "readmitted": events,
                "readmission_rate": rate,
                "ci_low": low,
                "ci_high": high,
                "difference_pp": (rate - overall) * 100 if n else float("nan"),
                "sodium_missing": int(g["sodium"].isna().sum()),
                "small_group": n < SMALL_GROUP,
            })
            records.append(rec)
    columns = [*by, "discharges", "readmitted", "readmission_rate", "ci_low", "ci_high",
               "difference_pp", "sodium_missing", "small_group"]
    return pd.DataFrame(records, columns=columns)


def cross_summary(d: pd.DataFrame, row: str, col: str) -> pd.DataFrame:
    return summarize(d, [row, col], include_empty=True)


def association_table(train: pd.DataFrame, median: float) -> pd.DataFrame:
    """Spearman rank correlations. Post-discharge calls are a labeled leakage comparison."""
    d = train.copy()
    d["sodium_distance"] = (d["sodium"] - median).abs()
    d["sodium_missing"] = d["sodium"].isna().astype(int)
    approved = [*NUMERIC, "sodium_distance", "sodium_missing"]
    records = []
    for c in [*approved, "post_discharge_calls_30d"]:
        valid = d[[c, TARGET]].dropna()
        rho = valid[c].rank().corr(valid[TARGET].rank()) if valid[c].nunique() > 1 else float("nan")
        records.append({
            "feature": c,
            "spearman_with_readmission": float(rho),
            "available_rows": int(len(valid)),
            "missing_rows": int(d[c].isna().sum()),
            "use": "approved or candidate" if c in approved else "leakage comparison only",
        })
    return pd.DataFrame(records)


SQL = """
SELECT
  CASE
    WHEN sodium IS NULL THEN 'Missing'
    WHEN sodium < 135 THEN '<135'
    WHEN sodium < 137 THEN '135-136.9'
    WHEN sodium < 141 THEN '137-140.9'
    WHEN sodium < 143 THEN '141-142.9'
    ELSE '143+'
  END AS sodium_group,
  COUNT(*) AS discharges,
  SUM(readmitted_30d) AS readmitted,
  1.0 * SUM(readmitted_30d) / COUNT(*) AS readmission_rate
FROM training_discharges
GROUP BY 1
"""


def sql_sodium(train: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the sodium summary in a local in-memory SQLite database."""
    with sqlite3.connect(":memory:") as con:
        train[["encounter_id", "sodium", TARGET]].to_sql("training_discharges", con, index=False)
        out = pd.read_sql_query(SQL, con)
    order = {label: i for i, label in enumerate(SODIUM_LABELS)}
    return out.sort_values("sodium_group", key=lambda s: s.map(order)).reset_index(drop=True)


def add_features(df: pd.DataFrame, median: float) -> pd.DataFrame:
    """Create candidate features from information available at discharge."""
    d = df.copy()
    d["sodium_distance"] = (d["sodium"] - median).abs()
    d["older_lives_alone"] = ((d["age"] >= 80) & (d["lives_alone"] == 1)).astype(int)
    return d


def compare_candidates(train: pd.DataFrame, validation: pd.DataFrame,
                       n_boot: int = 300, seed: int = 70) -> dict:
    """Fit every candidate on training data and compare on validation data only."""
    check_features(FEATURES)
    if train.empty or validation.empty:
        raise ValueError("training and validation data are required")
    if train["discharge_date"].max() >= validation["discharge_date"].min():
        raise ValueError("validation discharges must be later than training discharges")
    if train[TARGET].nunique() < 2 or validation[TARGET].nunique() < 2:
        raise ValueError("training and validation data must contain both outcome classes")
    median = float(train["sodium"].median())
    if not np.isfinite(median):
        raise ValueError("training data needs at least one recorded sodium value")

    tr = add_features(train, median)
    va = add_features(validation, median)
    y = va[TARGET].to_numpy(dtype=int)
    predictions = {}
    results = []
    for name, extra in CANDIDATES.items():
        cols = FEATURES + extra
        pipe = build_pipeline(extra)
        pipe.fit(tr[cols], tr[TARGET])
        p = pipe.predict_proba(va[cols])[:, 1]
        threshold = select_threshold(y, p)
        m = scoring_metrics(y, p, threshold)
        flagged_share = m["flagged"] / len(va)
        if flagged_share > REVIEW_CAPACITY:
            raise ValueError("validation review capacity exceeded")
        results.append({"model": name, "added_features": extra, **m})
        predictions[name] = p

    rng = np.random.default_rng(seed)
    base_name = next(iter(CANDIDATES))
    boot = {name: {"roc_auc": [], "average_precision": [], "brier": []}
            for name in list(CANDIDATES)[1:]}
    done = 0
    attempts = 0
    while done < n_boot and attempts < n_boot * 20:
        attempts += 1
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        b = predictions[base_name][idx]
        for name in boot:
            p = predictions[name][idx]
            boot[name]["roc_auc"].append(roc_auc_score(y[idx], p) - roc_auc_score(y[idx], b))
            boot[name]["average_precision"].append(
                average_precision_score(y[idx], p) - average_precision_score(y[idx], b))
            boot[name]["brier"].append(brier_score_loss(y[idx], p) - brier_score_loss(y[idx], b))
        done += 1

    differences = []
    for name, metrics in boot.items():
        for metric, values in metrics.items():
            base_val = results[0][metric]
            cand_val = next(r for r in results if r["model"] == name)[metric]
            lo, hi = np.quantile(values, [0.025, 0.975]) if values else (float("nan"), float("nan"))
            differences.append({
                "model": name, "metric": metric,
                "difference": round(float(cand_val - base_val), 4),
                "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4),
            })
    return {"sodium_train_median": median, "validation_n": int(len(va)),
            "bootstrap_samples": done, "models": results, "differences": differences}


def analyze(df: pd.DataFrame) -> dict:
    """Load validated cohorts through temporal_split; analyze training rows first."""
    from capstone.model import temporal_split

    splits = temporal_split(df)
    train, validation = splits["train"], splits["validation"]
    d = add_groups(train)
    median = float(train["sodium"].median())
    tables = {name: summarize(d, [name]) for name in DIMENSIONS}
    sql = sql_sodium(train)
    py = tables["sodium_group"]
    if sql["sodium_group"].tolist() != py["sodium_group"].tolist() or \
            sql["discharges"].tolist() != py["discharges"].tolist() or \
            sql["readmitted"].tolist() != py["readmitted"].tolist():
        raise ValueError("SQL and pandas sodium summaries do not match")
    return {
        "train": d,
        "splits": {name: {"n": int(len(part)), "start": str(part["discharge_date"].min()),
                          "end": str(part["discharge_date"].max())}
                   for name, part in splits.items()},
        "tables": tables,
        "diagnosis_by_prior": cross_summary(d, "diagnosis", "prior_group"),
        "age_by_living": cross_summary(d, "age_group", "living_group"),
        "monthly": summarize(d, ["month"]),
        "associations": association_table(train, median),
        "correlations": train[NUMERIC].corr(method="spearman"),
        "sql_sodium": sql,
        "median": median,
        "train_raw": train,
        "validation_raw": validation,
        "validation_sodium": summarize(add_groups(validation), ["sodium_group"]),
    }
