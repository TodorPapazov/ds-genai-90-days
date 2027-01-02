"""Day 73: probability calibration with separate chronological calibration and selection periods."""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from capstone.data import DEPARTMENTS, FEATURES, TARGET, validate_cohort
from capstone.deep_eda import wilson
from capstone.iteration import calibration_table
from capstone.model import REVIEW_CAPACITY, check_features, classification_metrics, select_threshold, temporal_split
from capstone.quality import QualityGateError, fit_checked_baseline

RAW = "Uncalibrated"
SIGMOID = "Sigmoid (Platt)"
ISOTONIC = "Isotonic"
DUMMY = "Dummy (training rate)"
METHODS = [RAW, SIGMOID, ISOTONIC]
COLUMNS = {RAW: "p_uncalibrated", SIGMOID: "p_sigmoid", ISOTONIC: "p_isotonic", DUMMY: "p_dummy"}
SUBGROUPS = {"Age group": "age_group", "Department": "department",
             "Living situation": "living", "Diagnosis": "diagnosis"}
GROUPS_ORDER = {
    "age_group": ["18-49", "50-64", "65-79", "80+"],
    "department": DEPARTMENTS,
    "living": ["Lives with others", "Lives alone"],
    "diagnosis": ["Heart failure", "Chest pain", "Type 2 diabetes", "COPD", "Oncology"],
}

SQL_DEPARTMENTS = """SELECT department,
       COUNT(*) AS discharges,
       SUM(readmitted_30d) AS readmitted,
       AVG(p_uncalibrated) AS mean_uncalibrated,
       AVG(p_selected) AS mean_selected,
       AVG(1.0 * readmitted_30d) AS observed_rate,
       AVG((p_selected - readmitted_30d) * (p_selected - readmitted_30d)) AS brier_selected
FROM test_predictions
GROUP BY department
ORDER BY department;"""


def _arrays(y, p) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) == 0 or len(y) != len(p):
        raise ValueError("outcomes and probabilities must be nonempty arrays of the same length")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("outcomes must be 0 or 1")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("probabilities must be finite and between 0 and 1")
    return y.astype(int), p


def check_order(parts: dict[str, pd.DataFrame]) -> None:
    """Every period must end before the next begins, with no shared encounters or patients."""
    names = list(parts)
    for i, a in enumerate(names):
        if parts[a].empty:
            raise ValueError(f"{a} period is empty")
        for b in names[i + 1:]:
            if parts[b].empty:
                raise ValueError(f"{b} period is empty")
            if parts[a]["discharge_date"].max() >= parts[b]["discharge_date"].min():
                raise ValueError(f"{a} must end before {b} starts")
            for key in ["encounter_id", "patient_id"]:
                if set(parts[a][key]) & set(parts[b][key]):
                    raise ValueError(f"{a} and {b} share {key} values")


def calibration_splits(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Keep the original outer splits and divide validation by whole discharge dates."""
    s = temporal_split(df)
    v = s["validation"].reset_index(drop=True)
    cut = v.loc[len(v) // 2, "discharge_date"]
    parts = {
        "train": s["train"],
        "calibration": v[v["discharge_date"] < cut].copy(),
        "selection": v[v["discharge_date"] >= cut].copy(),
        "test": s["test"],
    }
    check_order(parts)
    for name, part in parts.items():
        if part[TARGET].nunique() < 2:
            raise ValueError(f"{name} period must contain both outcome classes")
        if len(part) < 10:
            raise ValueError(f"{name} period needs at least 10 discharges")
    return parts


def reliability(y, p, bins: int = 5, strategy: str = "quantile") -> pd.DataFrame:
    y, p = _arrays(y, p)
    if bins < 2 or len(y) < bins:
        raise ValueError("use at least two bins and no more bins than discharges")
    if strategy == "quantile":
        # Same equal-sized bins as Day 71. Stable time order breaks ties.
        return calibration_table(y, p, bins)
    if strategy != "uniform":
        raise ValueError("strategy must be quantile or uniform")
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    rows = []
    for b in range(bins):
        mask = idx == b
        n = int(mask.sum())
        if n == 0:
            continue
        events = int(y[mask].sum())
        low, high = wilson(events, n)
        rows.append({"bin": b + 1, "n": n, "readmitted": events,
                     "mean_predicted": float(p[mask].mean()), "observed": float(y[mask].mean()),
                     "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def probability_metrics(y, p, reference: float, bins: int = 5) -> dict:
    y, p = _arrays(y, p)
    table = reliability(y, p, bins)
    brier = float(brier_score_loss(y, p))
    ref_brier = float(brier_score_loss(y, np.repeat(reference, len(y))))
    return {
        "n": int(len(y)),
        "readmitted": int(y.sum()),
        "mean_predicted": float(p.mean()),
        "observed_rate": float(y.mean()),
        # Positive means the average prediction is higher than the observed rate.
        "gap": float(p.mean() - y.mean()),
        "expected_readmissions": float(p.sum()),
        "observed_to_expected": float(y.sum() / p.sum()) if p.sum() > 0 else None,
        "brier": brier,
        "brier_skill": float(1 - brier / ref_brier) if ref_brier > 0 else None,
        "ece": float((table["n"] * (table["mean_predicted"] - table["observed"]).abs()).sum() / len(y)),
        # Isotonic regression can return exactly 0 or 1, so log loss uses clipped values.
        "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "average_precision": float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else None,
        "distinct_probabilities": int(len(np.unique(p))),
    }


def choose_method(selection: pd.DataFrame) -> str:
    """Lowest selection Brier score. Exact ties prefer uncalibrated, then sigmoid, then isotonic."""
    scores = selection.set_index("model")["brier"]
    return min(METHODS, key=lambda m: float(scores.loc[m]))


@dataclass
class CalibrationModel:
    base: object
    calibrators: dict
    selected: str
    thresholds: dict[str, float]
    reference: float

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        check_features(FEATURES)
        X = df[FEATURES]
        out = pd.DataFrame(index=df.index)
        out[COLUMNS[RAW]] = self.base.predict_proba(X)[:, 1]
        for method, model in self.calibrators.items():
            out[COLUMNS[method]] = model.predict_proba(X)[:, 1]
        out[COLUMNS[DUMMY]] = self.reference
        out["p_selected"] = out[COLUMNS[self.selected]]
        return out


def fit_calibration(train: pd.DataFrame, calibration: pd.DataFrame, selection: pd.DataFrame,
                    base=None) -> CalibrationModel:
    """Fit and choose everything without receiving the test period."""
    parts = {"train": train, "calibration": calibration, "selection": selection}
    check_order(parts)
    for name, part in parts.items():
        if part[TARGET].nunique() < 2:
            raise ValueError(f"{name} period must contain both outcome classes")
    if base is None:
        from capstone.model import build_pipeline
        base = build_pipeline().fit(train[FEATURES], train[TARGET])
    calibrators = {}
    for name, method in [(SIGMOID, "sigmoid"), (ISOTONIC, "isotonic")]:
        # FrozenEstimator keeps the base model and its preprocessing unchanged.
        c = CalibratedClassifierCV(FrozenEstimator(base), method=method)
        c.fit(calibration[FEATURES], calibration[TARGET])
        calibrators[name] = c
    reference = float(train[TARGET].mean())
    model = CalibrationModel(base, calibrators, RAW, {}, reference)
    scored = model.predict(selection)
    y = selection[TARGET].to_numpy(dtype=int)
    table = pd.DataFrame([{"model": m, **probability_metrics(y, scored[COLUMNS[m]], reference)}
                          for m in METHODS])
    model.selected = choose_method(table)
    for m in METHODS:
        model.thresholds[m] = select_threshold(y, scored[COLUMNS[m]].to_numpy())
    return model


def subgroup_table(scored: pd.DataFrame, model: CalibrationModel, by: str = "age_group") -> pd.DataFrame:
    if by not in GROUPS_ORDER:
        raise ValueError(f"unknown subgroup column: {by}")
    rows = []
    for group in GROUPS_ORDER[by]:
        g = scored[scored[by] == group]
        if g.empty:
            continue
        y = g[TARGET].to_numpy(dtype=int)
        low, high = wilson(int(y.sum()), len(g))
        for m in METHODS:
            p = g[COLUMNS[m]].to_numpy(dtype=float)
            c = classification_metrics(y, p, model.thresholds[m])
            rows.append({
                "subgroup": by, "group": group, "model": m, "n": int(len(g)),
                "readmitted": int(y.sum()), "mean_predicted": float(p.mean()),
                "observed_rate": float(y.mean()), "gap": float(p.mean() - y.mean()),
                "ci_low": float(low), "ci_high": float(high),
                "brier": float(brier_score_loss(y, p)), "flagged": c["flagged"],
                "flagged_rate": float(c["flagged"] / len(g)),
                "recall": float(c["tp"] / y.sum()) if y.sum() else None,
                "small_group": bool(len(g) < 50 or y.sum() < 10),
            })
    return pd.DataFrame(rows)


def threshold_table(scored: pd.DataFrame, model: CalibrationModel, period: str) -> pd.DataFrame:
    y = scored[TARGET].to_numpy(dtype=int)
    rows = []
    for m in METHODS:
        p = scored[COLUMNS[m]].to_numpy(dtype=float)
        policies = [("Locked capacity threshold", model.thresholds[m]),
                    ("Fixed 0.20", 0.20), ("Fixed 0.50", 0.50)]
        for policy, t in policies:
            c = classification_metrics(y, p, t)
            rows.append({"period": period, "model": m, "policy": policy, **c,
                         "flagged_rate": float(c["flagged"] / len(y)),
                         "over_capacity": bool(c["flagged"] / len(y) > REVIEW_CAPACITY)})
    return pd.DataFrame(rows)


def net_benefit(y, p, threshold: float) -> dict:
    """Decision-curve values for a threshold that represents the cost tradeoff of extra review."""
    y, p = _arrays(y, p)
    if not 0 < threshold < 1:
        raise ValueError("threshold must be strictly between 0 and 1")
    flagged = p >= threshold
    tp = int(((y == 1) & flagged).sum())
    fp = int(((y == 0) & flagged).sum())
    weight = threshold / (1 - threshold)
    prevalence = float(y.mean())
    return {"model_net_benefit": float((tp - fp * weight) / len(y)),
            "review_all_net_benefit": float(prevalence - (1 - prevalence) * weight)}


def bootstrap(scored: pd.DataFrame, n_boot: int = 500, seed: int = 73) -> pd.DataFrame:
    """Paired test-set bootstrap with fitted models held fixed. Descriptive only."""
    y = scored[TARGET].to_numpy(dtype=int)
    raw = scored[COLUMNS[RAW]].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    rows = []
    for m in [SIGMOID, ISOTONIC]:
        p = scored[COLUMNS[m]].to_numpy()
        d = (p - y) ** 2 - (raw - y) ** 2
        samples = d[idx].mean(axis=1)
        low, high = np.quantile(samples, [0.025, 0.975])
        rows.append({"model": m, "brier_difference": float(d.mean()),
                     "ci_low": float(low), "ci_high": float(high), "samples": int(n_boot)})
    return pd.DataFrame(rows)


def sql_departments(scored: pd.DataFrame) -> pd.DataFrame:
    con = sqlite3.connect(":memory:")
    try:
        scored[["department", TARGET, "p_uncalibrated", "p_selected"]].to_sql(
            "test_predictions", con, index=False)
        return pd.read_sql_query(SQL_DEPARTMENTS, con)
    finally:
        con.close()


@dataclass
class CalibrationResult:
    model: CalibrationModel
    parts: dict
    scored: dict
    split_info: pd.DataFrame
    metrics: pd.DataFrame
    curves: pd.DataFrame
    subgroups: pd.DataFrame
    thresholds: pd.DataFrame
    bootstrap: pd.DataFrame
    sensitivity: pd.DataFrame
    mapping: pd.DataFrame


def score_period(model: CalibrationModel, part: pd.DataFrame) -> pd.DataFrame:
    out = part[["encounter_id", "discharge_date", "department", "diagnosis", "age", TARGET]].copy()
    out["age_group"] = pd.cut(out["age"], bins=[17, 49, 64, 79, 100],
                              labels=GROUPS_ORDER["age_group"]).astype(str)
    out["living"] = np.where(part["lives_alone"].to_numpy() == 1, "Lives alone", "Lives with others")
    return pd.concat([out, model.predict(part)], axis=1)


def run_calibration(df: pd.DataFrame, n_boot: int = 500) -> CalibrationResult:
    base = fit_checked_baseline(df)  # Day 72 quality gate; trains only on the training period.
    validate_cohort(df)
    parts = calibration_splits(df)
    imputer = base.named_steps["preprocess"].named_transformers_["num"].named_steps["impute"]
    from capstone.data import NUMERIC
    if float(imputer.statistics_[NUMERIC.index("sodium")]) != float(parts["train"]["sodium"].median()):
        raise QualityGateError("sodium imputation did not use the training median")

    model = fit_calibration(parts["train"], parts["calibration"], parts["selection"], base=base)
    # All choices are locked before test predictions are evaluated.
    scored = {name: score_period(model, parts[name]) for name in ["calibration", "selection", "test"]}

    split_info = pd.DataFrame([
        {"period": name, "n": int(len(part)), "readmitted": int(part[TARGET].sum()),
         "observed_rate": float(part[TARGET].mean()),
         "start": str(part["discharge_date"].min()), "end": str(part["discharge_date"].max())}
        for name, part in parts.items()])

    metrics, curves, sensitivity = [], [], []
    for period, d in scored.items():
        y = d[TARGET].to_numpy(dtype=int)
        for m in [*METHODS, DUMMY]:
            p = d[COLUMNS[m]].to_numpy(dtype=float)
            metrics.append({"period": period, "model": m,
                            **probability_metrics(y, p, model.reference)})
            curve = reliability(y, p, 5)
            curve.insert(0, "model", m)
            curve.insert(0, "period", period)
            curves.append(curve)
    test = scored["test"]
    for strategy, bins in [("quantile", 5), ("quantile", 10), ("uniform", 5), ("uniform", 10)]:
        for m in METHODS:
            t = reliability(test[TARGET], test[COLUMNS[m]], bins, strategy)
            sensitivity.append({
                "strategy": strategy, "bins": bins, "model": m, "nonempty_bins": int(len(t)),
                "ece": float((t["n"] * (t["mean_predicted"] - t["observed"]).abs()).sum() / len(test))})

    subgroups = pd.concat([subgroup_table(test, model, by) for by in SUBGROUPS.values()],
                          ignore_index=True)
    thresholds = pd.concat([threshold_table(scored[n], model, n) for n in ["selection", "test"]],
                           ignore_index=True)

    # Describe each fitted mapping at every distinct calibration-period raw probability.
    ordered = scored["calibration"].sort_values("p_uncalibrated", kind="stable")
    mapping = ordered[["p_uncalibrated", "p_sigmoid", "p_isotonic"]].drop_duplicates(
        "p_uncalibrated").reset_index(drop=True)

    return CalibrationResult(model, parts, scored, split_info, pd.DataFrame(metrics),
                             pd.concat(curves, ignore_index=True), subgroups, thresholds,
                             bootstrap(test, n_boot=n_boot), pd.DataFrame(sensitivity), mapping)
