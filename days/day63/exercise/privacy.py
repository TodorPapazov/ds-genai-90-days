"""PHI redaction for Day 63 clinical agent serving (simulated data only).

All identifiers come from the 80 synthetic discharge notes (PAT_001..PAT_080).
Never use real PHI in prompts, responses, logs, or traces.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTES_CSV = ROOT / "discharge_notes.csv"

SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
MRN_RE = re.compile(r"\bMRN-\d{5,}\b")
DOB_RE = re.compile(r"\bDOB[:\s]+\d{4}-\d{2}-\d{2}\b")
PHONE_RE = re.compile(r"\b555-\d{3,4}-\d{4}\b")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")

_NAME_RE: re.Pattern[str] | None = None
_DATE_VALUES: set[str] = set()


def _load_names() -> None:
    global _NAME_RE
    names: set[str] = set()
    with NOTES_CSV.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            names.add(row["patient_name"])
            names.update(row["patient_name"].split())
            _DATE_VALUES.add(row["dob"])
    ordered = sorted(names, key=len, reverse=True)
    _NAME_RE = re.compile(r"\b(" + "|".join(re.escape(n) for n in ordered) + r")\b")


def redact_phi_text(text: str) -> str:
    """Replace synthetic names, SSNs, MRNs, DOBs, phones, and emails with tokens."""
    if _NAME_RE is None:
        _load_names()
    if not text:
        return text
    out = SSN_RE.sub("[REDACTED_SSN]", text)
    out = MRN_RE.sub("[REDACTED_MRN]", out)
    out = DOB_RE.sub("DOB [REDACTED_DOB]", out)
    for dob in _DATE_VALUES:
        out = out.replace(dob, "[REDACTED_DOB]")
    out = PHONE_RE.sub("[REDACTED_PHONE]", out)
    out = EMAIL_RE.sub("[REDACTED_EMAIL]", out)
    assert _NAME_RE is not None
    out = _NAME_RE.sub("[REDACTED_NAME]", out)
    return out


def contains_phi(text: str) -> bool:
    """True if any synthetic identifier pattern or patient name is present."""
    if _NAME_RE is None:
        _load_names()
    if not text:
        return False
    if any(rx.search(text) for rx in (SSN_RE, MRN_RE, DOB_RE, PHONE_RE, EMAIL_RE)):
        return True
    if any(dob in text for dob in _DATE_VALUES):
        return True
    assert _NAME_RE is not None
    return bool(_NAME_RE.search(text))


def redact_obj(obj):
    """Recursively redact strings inside dicts/lists (responses, errors, spans)."""
    if isinstance(obj, str):
        return redact_phi_text(obj)
    if isinstance(obj, dict):
        return {k: redact_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact_obj(v) for v in obj]
    return obj
