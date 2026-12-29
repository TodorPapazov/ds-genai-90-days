"""Cohort summaries shared by the pipeline, app, and printable sheets."""
from __future__ import annotations

import pandas as pd

from capstone.data import TARGET


def group_summary(df: pd.DataFrame, by: str) -> pd.DataFrame:
    out = df.groupby(by, observed=True).agg(
        encounters=("encounter_id", "count"),
        readmitted=(TARGET, "sum"),
        readmission_rate=(TARGET, "mean"),
        mean_length_of_stay=("length_of_stay", "mean"),
    ).reset_index()
    out["readmission_rate"] = out["readmission_rate"].round(4)
    out["mean_length_of_stay"] = out["mean_length_of_stay"].round(2)
    return out


def prior_summary(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["prior_group"] = pd.Categorical(
        d["prior_admissions_12m"].map(lambda x: "3+" if x >= 3 else str(int(x))),
        categories=["0", "1", "2", "3+"], ordered=True)
    return group_summary(d, "prior_group")
