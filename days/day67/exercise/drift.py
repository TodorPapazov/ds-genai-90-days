"""Day 67 drift detection: PSI, two-sample KS test, and embedding centroid shift.

Reference window: baseline days 1-7. Current window: one production day (or a range of days).
Simulated data only.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from scipy import stats

PSI_MODERATE = 0.10
PSI_SIGNIFICANT = 0.25
KS_ALPHA = 0.01
EPS = 1e-4


def psi_from_shares(ref: Sequence[float], cur: Sequence[float]) -> float:
    """Population Stability Index = sum((cur - ref) * ln(cur / ref)) over bins."""
    ref = np.asarray(ref, dtype=float) + EPS
    cur = np.asarray(cur, dtype=float) + EPS
    ref = ref / ref.sum()
    cur = cur / cur.sum()
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def psi_numeric(ref: Sequence[float], cur: Sequence[float], bins: int = 10) -> float:
    """PSI for a numeric feature using baseline quantile bin edges."""
    ref = np.asarray(ref, dtype=float)
    cur = np.asarray(cur, dtype=float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        edges = np.unique(np.concatenate([edges, [ref.min() - 0.5, ref.max() + 0.5]]))
    edges = edges.astype(float)
    edges[0], edges[-1] = -np.inf, np.inf
    r_counts = np.histogram(ref, bins=edges)[0] / len(ref)
    c_counts = np.histogram(cur, bins=edges)[0] / len(cur)
    return psi_from_shares(r_counts, c_counts)


def psi_categorical(ref: Sequence[str], cur: Sequence[str]) -> float:
    cats = sorted(set(ref) | set(cur))
    r = [sum(1 for x in ref if x == c) / len(ref) for c in cats]
    c_ = [sum(1 for x in cur if x == c) / len(cur) for c in cats]
    return psi_from_shares(r, c_)


def psi_level(psi: float) -> str:
    if psi >= PSI_SIGNIFICANT:
        return "significant"
    if psi >= PSI_MODERATE:
        return "moderate"
    return "stable"


def ks_test(ref: Sequence[float], cur: Sequence[float]) -> Dict[str, float]:
    res = stats.ks_2samp(np.asarray(ref, dtype=float), np.asarray(cur, dtype=float))
    return {"ks_statistic": round(float(res.statistic), 4), "p_value": float(res.pvalue),
            "drift": bool(res.pvalue < KS_ALPHA)}


def centroid(vectors: np.ndarray) -> np.ndarray:
    c = np.asarray(vectors, dtype=float).mean(axis=0)
    n = np.linalg.norm(c)
    return c / n if n else c


def centroid_shift(ref_vectors: np.ndarray, cur_vectors: np.ndarray) -> float:
    """Cosine distance between the reference centroid and the current centroid."""
    a, b = centroid(ref_vectors), centroid(cur_vectors)
    return float(1.0 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def calibrate_centroid_threshold(baseline_daily_vectors: List[np.ndarray], baseline_all: np.ndarray,
                                 k_sigma: float = 3.0, floor: float = 0.02) -> Dict[str, float]:
    """Threshold = max(floor, mean + k * std) of daily baseline centroid shifts."""
    shifts = [centroid_shift(baseline_all, v) for v in baseline_daily_vectors]
    mu, sd = float(np.mean(shifts)), float(np.std(shifts))
    return {"baseline_daily_mean": round(mu, 4), "baseline_daily_std": round(sd, 4),
            "threshold": round(max(floor, mu + k_sigma * sd), 4)}
