"""Simulated discharge cohort and the executable data contract."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 69
N_ENCOUNTERS = 2400
AS_OF_DATE = pd.Timestamp("2026-11-30")
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "simulated_discharges.csv"

NUMERIC = ["age", "length_of_stay", "prior_admissions_12m", "comorbidity_count",
           "medication_count", "sodium", "lives_alone"]
CATEGORICAL = ["diagnosis"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "readmitted_30d"
LEAKAGE_COLUMNS = ["patient_id", "encounter_id", "readmitted_30d", "post_discharge_calls_30d", "note_text"]

# diagnosis: (department, guideline id, discharge medication, condition)
CONDITIONS = {
    "Heart failure": ("Cardiology", "GL-HF", "furosemide", "increasing swelling"),
    "Chest pain": ("Cardiology", "GL-ACS", "aspirin", "chest pain or shortness of breath"),
    "Type 2 diabetes": ("Internal Medicine", "GL-DM", "metformin", "unusual blood glucose readings"),
    "COPD": ("Pulmonology", "GL-COPD", "tiotropium inhaler", "worsening breathlessness"),
    "Oncology": ("Oncology", "GL-ONC", "ondansetron", "fever or chills"),
}
DEPARTMENTS = ["Cardiology", "Internal Medicine", "Pulmonology", "Oncology"]

INTEGER_RANGES = {
    "age": (18, 100),
    "length_of_stay": (1, 30),
    "prior_admissions_12m": (0, 20),
    "comorbidity_count": (0, 20),
    "medication_count": (0, 40),
    "lives_alone": (0, 1),
    "post_discharge_calls_30d": (0, 30),
    "readmitted_30d": (0, 1),
}
SODIUM_RANGE = (115, 160)
COLUMNS = ["encounter_id", "patient_id", "discharge_date", "department", "diagnosis", *NUMERIC,
           "post_discharge_calls_30d", "readmitted_30d", "note_text", "simulated"]


class ContractError(ValueError):
    """Raised when a table does not satisfy the data contract."""


def generate_cohort(n: int = N_ENCOUNTERS, seed: int = SEED) -> pd.DataFrame:
    """Create one simulated index discharge per simulated patient."""
    rng = np.random.default_rng(seed)
    names = list(CONDITIONS)
    diag = rng.choice(names, size=n, p=[0.24, 0.20, 0.20, 0.20, 0.16])
    age = np.clip(rng.normal(65, 14, n), 18, 95).round().astype(int)
    los = np.clip(rng.poisson(3, n) + 1, 1, 30)
    prior = np.clip(rng.poisson(0.8, n), 0, 20)
    comorb = np.clip(rng.poisson(2.0, n), 0, 20)
    meds = np.clip(rng.poisson(4 + 0.8 * comorb), 0, 40)
    sodium = np.round(rng.normal(139, 3.5, n), 1)
    alone = rng.binomial(1, 0.30, n)
    condition_effect = pd.Series(diag).map({
        "Heart failure": 0.45, "Chest pain": -0.55, "Type 2 diabetes": -0.25,
        "COPD": 0.15, "Oncology": 0.30}).to_numpy()
    logit = (-2.55 + 0.025 * (age - 65) + 0.10 * (los - 4) + 0.48 * prior
             + 0.18 * (comorb - 2) + 0.05 * (meds - 6) + 0.08 * np.abs(sodium - 139)
             + 0.35 * alone + condition_effect)
    y = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    # Recorded only after discharge. Stored to demonstrate leakage, never used as a model feature.
    calls = rng.poisson(1.0 + 3.0 * y)
    days = np.sort(rng.integers(0, 273, n))  # Jan 1 through Sep 30, 2026
    dates = pd.Timestamp("2026-01-01") + pd.to_timedelta(days, unit="D")
    sodium_missing = sodium.copy()
    sodium_missing[rng.random(n) < 0.08] = np.nan

    rows = []
    for i in range(n):
        d = str(diag[i])
        dept, _, med, warning = CONDITIONS[d]
        follow = 7 if d in ("Heart failure", "Oncology") or prior[i] >= 2 else 14
        sodium_text = "not recorded" if np.isnan(sodium_missing[i]) else f"{sodium_missing[i]:.1f} mmol/L"
        note = (
            f"Discharge summary for SIM-ENC-{i + 1:04d}: {d} after a {los[i]} day stay in {dept}. "
            f"Discharge medications: {med}, reconciled medication list. "
            f"Labs at discharge: sodium {sodium_text}. "
            f"Follow-up: appointment within {follow} days with {dept}. "
            f"Warning signs: call the clinic for {warning}. "
            f"Coordinator callback phone: 555-010-{i % 10000:04d}."
        )
        rows.append({
            "encounter_id": f"SIM-ENC-{i + 1:04d}",
            "patient_id": f"SIM-PAT-{i + 1:04d}",
            "discharge_date": dates[i].strftime("%Y-%m-%d"),
            "department": dept,
            "diagnosis": d,
            "age": int(age[i]),
            "length_of_stay": int(los[i]),
            "prior_admissions_12m": int(prior[i]),
            "comorbidity_count": int(comorb[i]),
            "medication_count": int(meds[i]),
            "sodium": float(sodium_missing[i]),
            "lives_alone": int(alone[i]),
            "post_discharge_calls_30d": int(calls[i]),
            "readmitted_30d": int(y[i]),
            "note_text": note,
            "simulated": 1,
        })
    return pd.DataFrame(rows, columns=COLUMNS)


def validate_cohort(df: pd.DataFrame, as_of: pd.Timestamp = AS_OF_DATE) -> pd.DataFrame:
    """Reject data that breaks the contract. Return the same frame when it passes."""
    errors: list[str] = []
    missing = [c for c in COLUMNS if c not in df.columns]
    extra = [c for c in df.columns if c not in COLUMNS]
    if missing or extra:
        raise ContractError(f"schema mismatch: missing={missing}, unexpected={extra}")
    if df.empty:
        raise ContractError("cohort is empty")
    for c in COLUMNS:
        if c != "sodium" and df[c].isna().any():
            errors.append(f"{c} contains missing values")
    for c, pattern in [("encounter_id", r"SIM-ENC-\d{4,}"), ("patient_id", r"SIM-PAT-\d{4,}")]:
        s = df[c].astype(str)
        if not s.str.fullmatch(pattern).all():
            errors.append(f"{c} must use simulated identifiers")
        if s.duplicated().any():
            errors.append(f"{c} must be unique in this one-encounter-per-patient cohort")
    for c, (lo, hi) in INTEGER_RANGES.items():
        v = pd.to_numeric(df[c], errors="coerce")
        bad = v.isna() | ~np.isfinite(v) | (v < lo) | (v > hi) | (v % 1 != 0)
        if bad.any():
            errors.append(f"{c} must be an integer from {lo} to {hi}")
    v = df["sodium"]
    if not pd.api.types.is_numeric_dtype(v):
        errors.append("sodium must be numeric or missing")
    else:
        present = v.dropna()
        if ((~np.isfinite(present)) | (present < SODIUM_RANGE[0]) | (present > SODIUM_RANGE[1])).any():
            errors.append(f"sodium must be from {SODIUM_RANGE[0]} to {SODIUM_RANGE[1]}")
    if not (df["simulated"] == 1).all():
        errors.append("only simulated=1 rows are allowed")
    expected_dept = df["diagnosis"].map({k: x[0] for k, x in CONDITIONS.items()})
    if expected_dept.isna().any() or (expected_dept != df["department"]).any():
        errors.append("diagnosis and department combination is not allowed")
    dates = pd.to_datetime(df["discharge_date"], errors="coerce", format="%Y-%m-%d")
    if dates.isna().any():
        errors.append("discharge_date must be YYYY-MM-DD")
    elif (dates + pd.Timedelta(days=30) > as_of).any():
        errors.append("every discharge needs a complete 30 day follow-up window")
    if not df["note_text"].map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        errors.append("note_text must be non-empty text")
    if errors:
        raise ContractError("; ".join(errors))
    return df


def load_cohort(path: Path = DATA_PATH) -> pd.DataFrame:
    if not Path(path).exists():
        return validate_cohort(generate_cohort())
    return validate_cohort(pd.read_csv(path))
