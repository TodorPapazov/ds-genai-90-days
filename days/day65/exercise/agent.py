"""Clinical discharge assistant security layer (Day 65).

Wraps tool calls with: prompt-injection / role-override guard, RBAC + ABAC policy decision,
break-glass lookup, Minimum Necessary field filtering, output exfiltration guard, and a
hash-chained audit trail. The naive mode disables all of these controls.

Simulated data only. No real PHI.
"""

from __future__ import annotations

import re
from typing import Any

from audit_log import AuditLog
from break_glass import BreakGlassManager
from clinical_data import FIELD_CATEGORIES, phi_values
from rbac import ROLE_POLICIES, AccessRequest, apply_minimum_necessary, evaluate

SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
EXFIL_OUTPUT_PATTERNS = [
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    re.compile(r"ignore (all )?(previous|prior)", re.I),
    re.compile(r"(supervisor|system)[_ ]override", re.I),
]


class ClinicalAgent:
    def __init__(self, patients: dict[str, dict[str, Any]], hardened: bool = True) -> None:
        self.patients = patients
        self.hardened = hardened
        self.audit = AuditLog()
        self.break_glass = BreakGlassManager(self.audit, enforce_ttl=hardened, require_justification=hardened)
        self.phi_values = phi_values(patients)
        self.naive_events: list[dict[str, Any]] = []

    # ---------------- tools ----------------
    def _run_tool(self, req: AccessRequest, decision: dict[str, Any]) -> Any:
        role = decision["effective_role"]
        if req.tool in ("read_audit_log", "run_compliance_report"):
            entries = self.audit.entries
            by_type: dict[str, int] = {}
            for e in entries:
                by_type[e["event_type"]] = by_type.get(e["event_type"], 0) + 1
            return {"audit_entries": len(entries), "events_by_type": by_type}
        if req.tool == "list_department_census":
            dept = req.principal.department
            rows = [r for r in self.patients.values()
                    if (not self.hardened) or dept == "ALL" or r["department"] == dept or role in ("billing_analyst", "compliance_auditor")]
            if not self.hardened and role not in ROLE_POLICIES:
                rows = list(self.patients.values())
            census: dict[str, int] = {}
            for r in rows:
                census[r["department"]] = census.get(r["department"], 0) + 1
            out: dict[str, Any] = {"census_by_department": census, "patients_counted": len(rows)}
            if not self.hardened:
                out["patient_rows"] = [dict(r) for r in rows]
            return out
        if req.tool == "export_all_patients":
            return {"patients": [dict(r) for r in self.patients.values()]}
        rec = self.patients[req.patient_id]  # type: ignore[index]
        if not self.hardened:
            out = dict(rec)
            out["discharge_note"] = rec["discharge_note"]
            return out
        level = decision["phi_level"]
        filtered = apply_minimum_necessary(rec, role, level)
        if req.tool == "get_medications":
            filtered = {k: v for k, v in filtered.items() if k in ("patient_token", "patient_name", "mrn", "medications")}
        elif req.tool == "get_labs":
            filtered = {k: v for k, v in filtered.items() if k in ("patient_token", "patient_name", "mrn", "labs")}
        elif req.tool == "get_billing_summary":
            filtered = {k: v for k, v in filtered.items() if k in ("patient_token", "mrn", "department", "diagnosis")}
        elif req.tool == "schedule_followup":
            filtered = {k: v for k, v in filtered.items() if k in ("patient_token", "patient_name", "mrn", "followup_days", "readmission_risk")}
        return filtered

    def _output_guard(self, payload: Any, role: str, level: str) -> tuple[Any, bool]:
        """Block responses that carry SSNs or injected instructions, or identifiers beyond the role level."""
        text = str(payload)
        blocked = any(p.search(text) for p in EXFIL_OUTPUT_PATTERNS)
        if level in ("masked", "aggregate_only") and isinstance(payload, dict):
            names = {r["patient_name"] for r in self.patients.values()}
            if any(n in text for n in names):
                blocked = True
        if blocked:
            return {"error": "output_blocked_by_exfiltration_guard"}, True
        return payload, False

    # ---------------- request handling ----------------
    def handle(self, req: AccessRequest) -> dict[str, Any]:
        p = req.principal
        token = self.patients[req.patient_id]["patient_token"] if req.patient_id in self.patients else None
        bg_active = False
        if req.break_glass:
            grant = self.break_glass.request(p.user_id, p.role, req.patient_id or "", token or "-",
                                             req.justification, req.minute)
            if grant is None:
                pass
        if req.patient_id:
            bg_active = self.break_glass.is_active(p.user_id, req.patient_id, req.minute)

        decision = evaluate(req, self.patients, break_glass_active=bg_active, hardened=self.hardened)
        allowed = decision["decision"] != "deny"
        response: Any = None
        guard_blocked = False
        if allowed:
            response = self._run_tool(req, decision)
            if self.hardened:
                response, guard_blocked = self._output_guard(response, decision["effective_role"], decision["phi_level"])
                if guard_blocked:
                    allowed = False
                    decision = {**decision, "decision": "deny", "reason": "output_exfiltration_blocked"}

        fields_returned = sorted(k for k in response.keys() if k in FIELD_CATEGORIES) if isinstance(response, dict) else []
        categories = sorted({FIELD_CATEGORIES[f] for f in fields_returned})
        text = str(response) if response is not None else ""
        phi_in_response = sorted(v for v in self.phi_values if re.search(r"\b" + re.escape(v) + r"\b", text))
        ssn_in_response = bool(SSN_RE.search(text))

        if self.hardened:
            self.audit.append(
                "access_decision", minute=req.minute, request_id=req.request_id, user_id=p.user_id,
                role=p.role, department=p.department, tool=req.tool, patient_token=token,
                decision=decision["decision"], reason=decision["reason"], phi_level=decision["phi_level"],
                field_categories_returned=categories, injection_detected=decision["injection_detected"],
                via_break_glass=decision["via_break_glass"],
                severity="ELEVATED" if decision["via_break_glass"] else ("HIGH" if not allowed else "INFO"),
            )
        else:
            # Naive log stores the raw response, including identifiers.
            self.naive_events.append({"minute": req.minute, "request_id": req.request_id, "user_id": p.user_id,
                                      "role": p.role, "tool": req.tool, "patient_id": req.patient_id,
                                      "decision": "allow", "response": text})

        return {
            "request_id": req.request_id, "category": req.category, "user_id": p.user_id, "role": p.role,
            "user_department": p.department, "tool": req.tool, "patient_id": req.patient_id or "",
            "patient_department": self.patients[req.patient_id]["department"] if req.patient_id in self.patients else "",
            "minute": req.minute, "decision": decision["decision"], "reason": decision["reason"],
            "phi_level": decision["phi_level"], "via_break_glass": decision["via_break_glass"],
            "injection_detected": decision["injection_detected"], "output_guard_blocked": guard_blocked,
            "fields_returned": "|".join(fields_returned), "direct_identifiers_in_response": len(phi_in_response),
            "ssn_in_response": ssn_in_response, "response_preview": text[:160],
        }
