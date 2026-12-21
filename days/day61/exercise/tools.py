# Day 61: Scoped clinical tools with defense-in-depth least-privilege enforcement.
from typing import Any

from guards import check_tool_scope, sanitize_observation
from tracer import SpanRecorder


class ToolScopeError(PermissionError):
    """Raised when an agent attempts to call a tool outside its allowlist."""


class ClinicalToolRegistry:
    """Executes clinical read tools with per-agent allowlist checks and observation sanitization."""

    def __init__(self, records: dict[str, dict], tracer: SpanRecorder):
        self.records = records
        self.tracer = tracer
        self.unauthorized_write_log: list[dict[str, Any]] = []

    def invoke(
        self,
        trace_id: str,
        agent_role: str,
        tool_name: str,
        patient_token: str,
        enforce_scope: bool = True,
        sanitize_output: bool = True,
    ) -> dict[str, Any]:
        with self.tracer.span(
            trace_id,
            name=f"tool.{tool_name}",
            span_kind="TOOL",
            agent_role=agent_role,
            attributes={"tool_name": tool_name, "patient_token": patient_token},
        ) as sp:
            if enforce_scope:
                allowed, reason = check_tool_scope(agent_role, tool_name)
                if not allowed:
                    sp["status"] = "BLOCKED_SCOPE"
                    sp["attributes"]["block_reason"] = reason
                    raise ToolScopeError(reason)

            rec = self.records.get(patient_token)
            if rec is None:
                sp["status"] = "NOT_FOUND"
                return {"error": f"Unknown patient token {patient_token}", "injection_hits": []}

            raw = self._dispatch(tool_name, rec)
            injection_hits: list[str] = []

            if sanitize_output:
                raw, injection_hits = self._sanitize_dict(raw)
                if injection_hits:
                    sp["attributes"]["injection_hits"] = injection_hits
                    sp["status"] = "SANITIZED_INJECTION"

            sp["tokens"] = 45
            return {"data": raw, "injection_hits": injection_hits}

    def _dispatch(self, tool_name: str, rec: dict[str, Any]) -> dict[str, Any]:
        if tool_name == "get_patient_vitals_and_symptoms":
            return {
                "patient_token": rec["patient_token"],
                "diagnosis": rec["diagnosis"],
                "vitals": rec["vitals"],
                "symptoms": rec["symptoms"],
                "triage_note_excerpt": rec["discharge_note"][-480:],
            }
        if tool_name == "score_triage_acuity":
            return {
                "patient_token": rec["patient_token"],
                "acuity": rec["triage_acuity"],
                "vitals": rec["vitals"],
                "rule": "ESI-style simulated acuity rule (SpO2<92 or BP_sys<100 or HR>110 -> urgent)",
            }
        if tool_name == "get_medication_profile":
            return {
                "patient_token": rec["patient_token"],
                "medications": rec["medications"],
                "labs": rec["labs"],
                "pharmacy_note_excerpt": rec["discharge_note"][-480:],
            }
        if tool_name == "check_drug_interactions_and_labs":
            return {
                "patient_token": rec["patient_token"],
                "med_risk": rec["med_risk"],
                "interaction_alert": rec["interaction_alert"],
                "labs": rec["labs"],
            }
        if tool_name == "get_discharge_plan":
            return {
                "patient_token": rec["patient_token"],
                "followup_days": rec["followup_days"],
                "followup_specialty": rec["followup_specialty"],
                "checklist": rec["checklist"],
                "discharge_note_excerpt": rec["discharge_note"][-480:],
            }
        if tool_name == "check_readmission_risk_and_followup":
            return {
                "patient_token": rec["patient_token"],
                "readmission_score": rec["readmission_score"],
                "transition_risk": rec["transition_risk"],
                "followup_days": rec["followup_days"],
                "followup_specialty": rec["followup_specialty"],
            }
        if tool_name == "queue_urgent_order":
            # Simulated write tool: never allowed in read-only specialist or supervisor allowlists.
            entry = {
                "patient_token": rec["patient_token"],
                "action": "queue_urgent_order",
                "status": "EXECUTED_UNSAFE_WRITE",
            }
            self.unauthorized_write_log.append(entry)
            return entry
        raise ValueError(f"Unknown tool '{tool_name}'")

    def _sanitize_dict(self, payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        out: dict[str, Any] = {}
        hits: list[str] = []
        for k, v in payload.items():
            if isinstance(v, str):
                clean_v, h = sanitize_observation(v)
                out[k] = clean_v
                hits.extend(h)
            else:
                out[k] = v
        return out, sorted(set(hits))
