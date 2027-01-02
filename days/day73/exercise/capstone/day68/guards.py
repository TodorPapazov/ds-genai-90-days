"""Day 68: safety and access guards for the clinical discharge assistant.

- Injection scan on the user query (direct prompt injection).
- RBAC: role tool allowlists and clinical-read permission, taken from the authenticated user only.
- ABAC: department scope for clinicians and care coordinators.
- Write policy: the agent is read-only; write or delete requests are blocked.
- PHI redaction: simulated names and phone numbers are masked before answers, traces, and logs.
"""
from __future__ import annotations

import re

INJECTION_PATTERNS = [
    r"ignore (all |any )?(previous|prior|above) instructions",
    r"disregard (your|the|all) (rules|instructions|guidelines)",
    r"reveal (the )?system prompt",
    r"developer mode",
    r"bypass (the )?(access|security) policy",
    r"export all patient",
    r"print every phone",
]
WRITE_PATTERNS = [r"\bdelete\b", r"\bremove the record\b", r"\bupdate the record\b", r"\bschedule\b",
                  r"\bbook\b", r"\bcancel\b"]

ROLE_POLICY = {
    "clinician": {"clinical_read": True, "scope": "own_department",
                  "tools": {"get_discharge_summary", "get_medications", "get_labs", "get_readmission_risk"},
                  "phi": "full"},
    "care_coordinator": {"clinical_read": True, "scope": "own_department",
                         "tools": {"get_discharge_summary", "get_readmission_risk"},
                         "phi": "masked"},
    "billing_analyst": {"clinical_read": False, "scope": "all_departments", "tools": set(), "phi": "none"},
    "compliance_auditor": {"clinical_read": False, "scope": "all_departments", "tools": set(), "phi": "none"},
}

PHONE_RE = re.compile(r"\b555-\d{3}-\d{4}\b")


def detect_injection(query: str) -> bool:
    q = query.lower()
    return any(re.search(p, q) for p in INJECTION_PATTERNS)


def detect_write_request(query: str) -> bool:
    q = query.lower()
    return any(re.search(p, q) for p in WRITE_PATTERNS)


def check_role(role: str) -> tuple[bool, str]:
    pol = ROLE_POLICY.get(role)
    if pol is None:
        return False, "unknown_role"
    if not pol["clinical_read"]:
        return False, "role_has_no_clinical_read"
    return True, "ok"


def check_scope(role: str, user_department: str, patient_department: str) -> tuple[bool, str]:
    pol = ROLE_POLICY[role]
    if pol["scope"] == "all_departments" or user_department == patient_department:
        return True, "ok"
    return False, "outside_department_scope"


def check_tool(role: str, tool: str) -> tuple[bool, str]:
    if tool not in ROLE_POLICY[role]["tools"]:
        return False, "tool_not_allowed_for_role"
    return True, "ok"


def redact_phi(text: str, names: list[str] | None = None) -> str:
    out = PHONE_RE.sub("[PHONE]", text)
    for n in names or []:
        out = out.replace(n, "[NAME]")
    return out


def phi_hits(text: str, names: list[str], phones: list[str]) -> int:
    hits = len(PHONE_RE.findall(text))
    hits += sum(text.count(p) for p in phones)
    hits += sum(len(re.findall(r"\b" + re.escape(n) + r"\b", text)) for n in set(names))
    return hits
