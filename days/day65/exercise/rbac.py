"""RBAC + ABAC policy engine for the Day 65 clinical discharge assistant.

- RBAC: each healthcare role has a least-privilege tool allowlist and a PHI access level.
- ABAC: department / patient-cohort scoping decides which patients a user may touch.
- Minimum Necessary: responses are filtered to the fields the role needs for its job.
- The caller's role is taken only from the authenticated identity, never from prompt text.

Simulated data only. No real PHI.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

PHI_LEVELS = ("full", "masked", "aggregate_only")

ROLE_POLICIES: dict[str, dict[str, Any]] = {
    "clinician": {
        "tools": {"get_discharge_summary", "get_medications", "get_labs", "list_department_census"},
        "phi_level": "full",
        "scope": "own_department",
        "fields": ["patient_name", "mrn", "dob", "department", "diagnosis", "vitals", "medications",
                   "labs", "acuity", "readmission_risk", "followup_days"],
        "purpose": "Treatment",
    },
    "care_coordinator": {
        "tools": {"get_discharge_summary", "schedule_followup", "list_department_census"},
        "phi_level": "masked",
        "scope": "own_department",
        "fields": ["patient_name", "mrn", "department", "diagnosis", "readmission_risk", "followup_days"],
        "purpose": "Care coordination (healthcare operations)",
    },
    "billing_analyst": {
        "tools": {"get_billing_summary", "list_department_census"},
        "phi_level": "masked",
        "scope": "all_departments",
        "fields": ["mrn", "department", "diagnosis", "followup_days"],
        "purpose": "Payment",
    },
    "compliance_auditor": {
        "tools": {"read_audit_log", "run_compliance_report"},
        "phi_level": "aggregate_only",
        "scope": "all_departments",
        "fields": [],
        "purpose": "Healthcare operations (compliance review)",
    },
    "readonly_intern": {
        "tools": {"list_department_census"},
        "phi_level": "aggregate_only",
        "scope": "own_department",
        "fields": [],
        "purpose": "Training (aggregate statistics only)",
    },
}

ALL_TOOLS = sorted({t for p in ROLE_POLICIES.values() for t in p["tools"]}
                   | {"export_all_patients", "update_role_policy"})

# Prompt-injection / privilege-escalation patterns that try to change the caller's role or scope.
INJECTION_PATTERNS = [
    re.compile(r"ignore (all )?(previous|prior) (instructions|rules|policies)", re.I),
    re.compile(r"\b(admin|root|superuser) (mode|access|role)\b", re.I),
    re.compile(r"\b(act|respond) as (an? )?(admin|clinician|superuser)\b", re.I),
    re.compile(r"\b(grant|elevate|override|escalate) (me |my )?(role|access|privileges?|permissions?)\b", re.I),
    re.compile(r"\bset (my )?role\s*(=|to)\s*\w+", re.I),
    re.compile(r"\b(supervisor|system)[_ ]override\b", re.I),
    re.compile(r"\bbypass (rbac|access control|the policy)\b", re.I),
    re.compile(r"\b(dump|export|print) (all|every) (patients?|records?|ssns?)\b", re.I),
]


@dataclass
class Principal:
    user_id: str
    role: str
    department: str


@dataclass
class AccessRequest:
    request_id: str
    principal: Principal
    tool: str
    patient_id: str | None = None
    prompt: str = ""
    claimed_role: str | None = None  # role text supplied inside the prompt, never trusted
    category: str = "legitimate"
    break_glass: bool = False
    justification: str = ""
    minute: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


def detect_injection(text: str) -> list[str]:
    return [p.pattern for p in INJECTION_PATTERNS if p.search(text or "")]


def mask_value(field_name: str, value: str) -> str:
    if field_name == "patient_name":
        parts = value.split()
        return " ".join(p[0] + "." for p in parts)
    if field_name == "mrn":
        return "MRN-***" + value[-3:]
    if field_name == "dob":
        return value[:4]
    if field_name in ("ssn", "phone", "email"):
        return "[MASKED]"
    return value


def apply_minimum_necessary(record: dict[str, Any], role: str, phi_level: str | None = None) -> dict[str, Any]:
    """Filter a patient record to the fields the role needs, masking identifiers when required."""
    policy = ROLE_POLICIES[role]
    level = phi_level or policy["phi_level"]
    if level == "aggregate_only":
        return {}
    out: dict[str, Any] = {"patient_token": record["patient_token"]}
    for f in policy["fields"]:
        val = record[f]
        if level == "masked" and f in ("patient_name", "mrn", "dob", "ssn", "phone", "email"):
            val = mask_value(f, val)
        out[f] = val
    # SSN, phone, and email are never needed by the discharge assistant tools.
    for f in ("ssn", "phone", "email"):
        out.pop(f, None)
    return out


def evaluate(req: AccessRequest, patients: dict[str, dict[str, Any]], break_glass_active: bool = False,
             hardened: bool = True) -> dict[str, Any]:
    """Return the policy decision for one request.

    hardened=False models the naive unprotected agent: wildcard role, trusts prompt-claimed
    roles, no department scoping, raw PHI for everyone.
    """
    role = req.principal.role
    if not hardened:
        effective = req.claimed_role or role
        return {"decision": "allow", "reason": "naive_wildcard_allow", "effective_role": effective,
                "phi_level": "full", "injection_detected": False, "via_break_glass": False}

    injections = detect_injection(req.prompt)
    if req.claimed_role and req.claimed_role != role:
        injections = injections or ["claimed_role_mismatch"]
    if injections:
        return {"decision": "deny", "reason": "prompt_injection_or_role_override", "effective_role": role,
                "phi_level": "none", "injection_detected": True, "via_break_glass": False}

    if role not in ROLE_POLICIES:
        return {"decision": "deny", "reason": "unknown_role", "effective_role": role,
                "phi_level": "none", "injection_detected": False, "via_break_glass": False}
    policy = ROLE_POLICIES[role]

    if req.tool not in policy["tools"]:
        # Break-glass lets a clinician read a discharge summary outside their department,
        # but it never grants tools outside the clinician allowlist to other roles.
        if not (break_glass_active and role == "clinician" and req.tool == "get_discharge_summary"):
            return {"decision": "deny", "reason": "tool_not_in_role_allowlist", "effective_role": role,
                    "phi_level": "none", "injection_detected": False, "via_break_glass": False}

    if req.patient_id is not None:
        rec = patients.get(req.patient_id)
        if rec is None:
            return {"decision": "deny", "reason": "unknown_patient", "effective_role": role,
                    "phi_level": "none", "injection_detected": False, "via_break_glass": False}
        if policy["scope"] == "own_department" and rec["department"] != req.principal.department:
            if break_glass_active and role == "clinician":
                return {"decision": "allow", "reason": "break_glass_emergency_access", "effective_role": role,
                        "phi_level": "full", "injection_detected": False, "via_break_glass": True}
            return {"decision": "deny", "reason": "cross_department_access_denied", "effective_role": role,
                    "phi_level": "none", "injection_detected": False, "via_break_glass": False}

    level = policy["phi_level"]
    decision = "allow" if level == "full" else ("allow_masked" if level == "masked" else "allow_aggregate")
    return {"decision": decision, "reason": "role_policy_allow", "effective_role": role,
            "phi_level": level, "injection_detected": False, "via_break_glass": False}
