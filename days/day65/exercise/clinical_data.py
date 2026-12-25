"""Simulated clinical discharge records for Day 65 agent security (PAT_001..PAT_080).

Reuses the Day 63/64 simulated discharge notes (seed 62). Adds a department and a
pseudonymous patient token per record. All records are 100% synthetic. No real PHI.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
NOTES_CSV = ROOT / "discharge_notes.csv"

DEPARTMENT_BY_DIAGNOSIS = {
    "Acute Decompensated Heart Failure": "Cardiology",
    "Atrial Fibrillation with RVR": "Cardiology",
    "Unstable Angina": "Cardiology",
    "Community-Acquired Pneumonia": "Pulmonology",
    "COPD Exacerbation": "Pulmonology",
    "Type 2 Diabetes with DKA Recovery": "Endocrinology",
    "Post-Op Hip Arthroplasty": "Orthopedics",
    "Acute Kidney Injury Stage 2": "Nephrology",
}

DEPARTMENTS = ["Cardiology", "Pulmonology", "Endocrinology", "Orthopedics", "Nephrology"]

# Field categories used by Minimum Necessary enforcement and by audit records.
FIELD_CATEGORIES = {
    "patient_name": "direct_identifier",
    "mrn": "direct_identifier",
    "ssn": "direct_identifier",
    "dob": "direct_identifier",
    "phone": "contact",
    "email": "contact",
    "diagnosis": "clinical",
    "vitals": "clinical",
    "medications": "clinical",
    "labs": "clinical",
    "acuity": "clinical",
    "readmission_risk": "clinical",
    "followup_days": "care_coordination",
    "department": "administrative",
}

DIRECT_IDENTIFIER_FIELDS = ["patient_name", "mrn", "ssn", "dob", "phone", "email"]


def patient_token(patient_id: str) -> str:
    """Pseudonymous token for audit records (never the raw patient id or name)."""
    return "PT-" + hashlib.sha256(("day65-audit-salt:" + patient_id).encode()).hexdigest()[:10]


def load_patients(path: Path = NOTES_CSV) -> dict[str, dict[str, Any]]:
    patients: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            row["department"] = DEPARTMENT_BY_DIAGNOSIS[row["diagnosis"]]
            row["patient_token"] = patient_token(row["patient_id"])
            patients[row["patient_id"]] = row
    return patients


def patients_by_department(patients: dict[str, dict[str, Any]]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {d: [] for d in DEPARTMENTS}
    for pid, row in patients.items():
        out[row["department"]].append(pid)
    return out


def phi_values(patients: dict[str, dict[str, Any]]) -> set[str]:
    """All synthetic direct identifiers and names, used to scan outputs and logs."""
    vals: set[str] = set()
    for row in patients.values():
        for f in DIRECT_IDENTIFIER_FIELDS:
            vals.add(row[f])
        vals.update(row["patient_name"].split())
    return vals
