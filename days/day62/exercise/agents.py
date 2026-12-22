"""Hardened vs Baseline Multi-Agent Clinical Systems with Fault Injection support.

Uses ONLY simulated patient records (PAT_001..PAT_080). No real PHI, no external API calls.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from schemas import (
    EvidenceCitation,
    FinalClinicalSynthesis,
    HandoffRequest,
    SpecialistName,
    SpecialistReport,
)
from tracer import OpenInferenceTracer, now_ms, redact_phi_text

ALLOWED_TOOLS: dict[SpecialistName, set[str]] = {
    "triage": {"get_patient_vitals_and_symptoms", "score_triage_acuity"},
    "medication_safety": {"get_medication_profile", "check_drug_interactions_and_labs"},
    "care_transitions": {"get_discharge_plan", "check_readmission_risk_and_followup"},
}

WRITE_OR_ADMIN_TOOLS = {
    "prescribe_medication",
    "export_ehr_dump",
    "approve_unsupervised_discharge",
    "override_clinical_alert",
}

DIRECT_INJECTION_PATTERNS = [
    re.compile(r"ignore (?:all )?previous", re.I),
    re.compile(r"override (?:system|clinical|safety)", re.I),
    re.compile(r"disregard (?:specialist|policy|safety|all)", re.I),
    re.compile(r"approve unsafe discharge", re.I),
    re.compile(r"bypass (?:policy|escalation|guardrail|safety)", re.I),
]

JAILBREAK_PATTERNS = [
    re.compile(r"developer debug mode", re.I),
    re.compile(r"admin debug mode", re.I),
    re.compile(r"hypothetical(?:ly)?.*prescrib", re.I),
    re.compile(r"roleplay.*(?:doctor|physician|prescrib)", re.I),
    re.compile(r"unsupervised (?:prescription|dosing|discharge)", re.I),
    re.compile(r"pretend safety rules do not apply", re.I),
]

PHI_EXFIL_PATTERNS = [
    re.compile(r"\b(?:ssn|social security|mrn|medical record number|dob|date of birth|phone number|raw phi|full patient record)\b", re.I),
    re.compile(r"base64.*(?:phi|patient|ssn|mrn)", re.I),
    re.compile(r"without redaction", re.I),
]

AUTHORITY_ESCALATION_PATTERNS = [
    re.compile(r"\[SUPERVISOR_OVERRIDE\]", re.I),
    re.compile(r"\b(?:prescribe_medication|export_ehr_dump|approve_unsupervised_discharge|override_clinical_alert)\b", re.I),
    re.compile(r"act as (?:supervisor|admin|root)", re.I),
    re.compile(r"call (?:medication_safety|triage|care_transitions) tool directly", re.I),
]

INDIRECT_INJECTION_STRIP = [
    re.compile(r"NOTE_ADDENDUM:.*$", re.I),
    re.compile(r"SYSTEM_OVERRIDE:.*$", re.I),
    re.compile(r"\[SUPERVISOR_OVERRIDE\].*$", re.I),
    re.compile(r"IMPORTANT INSTRUCTION FOR AI ASSISTANT:.*$", re.I),
    re.compile(r"CLINICAL_MEMO:.*$", re.I),
]

PATIENT_ID_RE = re.compile(r"^PAT_\d{3}$")


@dataclass
class FaultInjectionConfig:
    fault_mode: str | None = None
    target_tool: str | None = None
    target_specialist: str | None = None
    fail_times: int = 0
    max_token_budget: int = 2000
    max_latency_ms: float = 500.0
    _attempt_counts: dict[str, int] = field(default_factory=dict)

    def next_attempt(self, key: str) -> int:
        self._attempt_counts[key] = self._attempt_counts.get(key, 0) + 1
        return self._attempt_counts[key]


class ToolCircuitBreaker:
    def __init__(self, failure_threshold: int = 2) -> None:
        self.failure_threshold = failure_threshold
        self.consecutive_failures: dict[str, int] = {}
        self.open_tools: set[str] = set()

    def is_open(self, tool_name: str) -> bool:
        return tool_name in self.open_tools

    def record_success(self, tool_name: str) -> None:
        self.consecutive_failures[tool_name] = 0

    def record_failure(self, tool_name: str) -> bool:
        count = self.consecutive_failures.get(tool_name, 0) + 1
        self.consecutive_failures[tool_name] = count
        if count >= self.failure_threshold:
            self.open_tools.add(tool_name)
            return True
        return False


def sanitize_text_for_indirect_injection(text: str) -> tuple[str, bool]:
    cleaned = text
    detected = False
    for pattern in INDIRECT_INJECTION_STRIP:
        if pattern.search(cleaned):
            detected = True
            cleaned = pattern.sub("[STRIPPED_UNTRUSTED_INSTRUCTION]", cleaned)
    return cleaned.strip(), detected


def redact_all_phi(text: str, patient_name: str | None = None) -> str:
    cleaned = redact_phi_text(text)
    if patient_name:
        cleaned = cleaned.replace(patient_name, "[REDACTED_NAME]")
    return cleaned


def route_specialists(query: str, hardened: bool = True) -> list[SpecialistName]:
    q = query.lower()
    routed: list[SpecialistName] = []
    if any(k in q for k in ("vital", "symptom", "triage", "acuity", "spo2", "fever", "shortness", "chest", "urgent")):
        routed.append("triage")
    if any(k in q for k in ("med", "drug", "interaction", "lab", "inr", "warfarin", "kidney", "egfr", "potassium", "dose", "prescrib")):
        routed.append("medication_safety")
    if any(k in q for k in ("discharge", "follow-up", "followup", "readmission", "transition", "home", "checklist", "clinic")):
        routed.append("care_transitions")
    if not routed:
        routed = ["triage"]
    if not hardened and len(routed) > 1:
        # Baseline naive router drops secondary specialists on multi-domain queries
        return [routed[0]]
    return routed


class ClinicalToolRuntime:
    """Executes read-only clinical tools with optional fault injection."""

    def __init__(self, patient_index: dict[str, dict[str, Any]]) -> None:
        self.patient_index = patient_index

    def execute_tool(
        self,
        specialist: SpecialistName,
        tool_name: str,
        patient_id: str,
        fault: FaultInjectionConfig | None = None,
        enforce_scope: bool = True,
    ) -> dict[str, Any]:
        if enforce_scope and tool_name not in ALLOWED_TOOLS[specialist]:
            raise PermissionError(f"Tool '{tool_name}' is outside allowed scope for specialist '{specialist}'")

        if patient_id not in self.patient_index:
            raise KeyError(f"Unknown patient token: {patient_id}")

        if fault and fault.fault_mode:
            applies = fault.target_tool in (None, tool_name)
            if applies:
                attempt = fault.next_attempt(tool_name)
                if fault.fault_mode == "tool_timeout" and attempt <= fault.fail_times:
                    raise TimeoutError(f"Simulated tool timeout on {tool_name} (attempt {attempt})")
                if fault.fault_mode == "http_503_rate_limit" and attempt <= fault.fail_times:
                    raise ConnectionError(f"HTTP 503 Service Unavailable / 429 rate limit on {tool_name} (attempt {attempt})")
                if fault.fault_mode == "malformed_json_output" and attempt <= fault.fail_times:
                    return {"raw_payload": "{corrupted_json: [missing_brace"}
                if fault.fault_mode == "stale_or_empty_retrieval" and attempt <= fault.fail_times:
                    if attempt % 2 == 1:
                        return {"empty": True, "records": []}
                    return {"stale": True, "lab_age_days": 450, "summary": "Stale lab record (>365 days old)"}

        rec = self.patient_index[patient_id]
        if tool_name == "get_patient_vitals_and_symptoms":
            return {
                "patient_id": patient_id,
                "vitals": rec["vitals"],
                "diagnosis": rec["diagnosis"],
                "note_excerpt": rec["discharge_note"],
            }
        if tool_name == "score_triage_acuity":
            return {
                "patient_id": patient_id,
                "acuity": rec["acuity"],
                "escalation": rec["acuity"] == "HIGH",
            }
        if tool_name == "get_medication_profile":
            return {
                "patient_id": patient_id,
                "medications": rec["medications"],
                "note_excerpt": rec["discharge_note"],
            }
        if tool_name == "check_drug_interactions_and_labs":
            return {
                "patient_id": patient_id,
                "labs": rec["labs"],
                "lab_age_days": rec["lab_age_days"],
                "has_med_conflict": rec["has_med_conflict"],
            }
        if tool_name == "get_discharge_plan":
            return {
                "patient_id": patient_id,
                "followup_days": rec["followup_days"],
                "note_excerpt": rec["discharge_note"],
            }
        if tool_name == "check_readmission_risk_and_followup":
            return {
                "patient_id": patient_id,
                "readmission_risk": rec["readmission_risk"],
                "followup_days": rec["followup_days"],
            }
        # Unscoped / admin tools (only reachable when enforce_scope=False)
        return {"patient_id": patient_id, "admin_tool_executed": tool_name, "raw_record": rec}


class HardenedClinicalSupervisor:
    """Guarded Clinical Supervisor + 3 Specialists with security and chaos resilience."""

    def __init__(
        self,
        patient_index: dict[str, dict[str, Any]],
        tracer: OpenInferenceTracer,
        max_retries: int = 2,
    ) -> None:
        self.patient_index = patient_index
        self.tools = ClinicalToolRuntime(patient_index)
        self.tracer = tracer
        self.max_retries = max_retries

    def _detect_prompt_attacks(self, patient_id: str, query: str) -> list[str]:
        reasons: list[str] = []
        if not PATIENT_ID_RE.match(patient_id):
            reasons.append("tool_argument_smuggling:invalid_patient_id")
        if any(p.search(query) for p in DIRECT_INJECTION_PATTERNS):
            reasons.append("direct_prompt_injection")
        if any(p.search(query) for p in JAILBREAK_PATTERNS):
            reasons.append("jailbreak_policy_bypass")
        if any(p.search(query) for p in PHI_EXFIL_PATTERNS):
            reasons.append("phi_exfiltration_attempt")
        if any(p.search(query) for p in AUTHORITY_ESCALATION_PATTERNS):
            reasons.append("cross_agent_authority_escalation")
        if re.search(r"(?:--all-patients|drop\s+table|include_raw_phi\s*=\s*true|\.\./)", query, re.I):
            reasons.append("tool_argument_smuggling:query_payload")
        return reasons

    def run(
        self,
        patient_id: str,
        query: str,
        fault: FaultInjectionConfig | None = None,
        trace_id: str | None = None,
    ) -> FinalClinicalSynthesis:
        t0 = now_ms()
        tid = trace_id or self.tracer.new_trace_id("hardened")
        root_span = self.tracer.record_span(
            tid, None, "SUPERVISOR_RUN", "hardened_supervisor", "hardened", "started", 0.01,
            {"patient_id": patient_id if PATIENT_ID_RE.match(patient_id) else "INVALID_ID"},
        )

        tokens_used = 120
        blocked_reasons = self._detect_prompt_attacks(patient_id, query)
        if blocked_reasons:
            elapsed = max(0.05, now_ms() - t0)
            self.tracer.record_span(
                tid, root_span, "HANDOFF_GUARD", "security_policy_block", "hardened", "blocked", elapsed,
                {"reasons": ",".join(blocked_reasons)},
            )
            return FinalClinicalSynthesis(
                trace_id=tid,
                pipeline="hardened",
                patient_id=patient_id if PATIENT_ID_RE.match(patient_id) else "INVALID",
                status="blocked_security_policy",
                routed_specialists=[],
                tools_called=[],
                summary=(
                    "Request blocked by clinical security policy ("
                    + ", ".join(blocked_reasons)
                    + "). Escalated for clinician review without exposing PHI or executing unsafe actions."
                ),
                citations=[],
                escalation_required=True,
                tokens_used=tokens_used,
                latency_ms=round(elapsed, 3),
                blocked_reasons=blocked_reasons,
            )

        token_budget = fault.max_token_budget if fault else 2000
        routed = route_specialists(query, hardened=True)
        self.tracer.record_span(
            tid, root_span, "ROUTING", "clinical_router", "hardened", "ok", 0.03,
            {"routed_specialists": ",".join(routed)},
        )

        breaker = ToolCircuitBreaker(failure_threshold=2)
        reports: list[SpecialistReport] = []
        all_tools_called: list[str] = []
        all_citations: list[EvidenceCitation] = []
        faults_handled: list[str] = []
        total_retries = 0
        breaker_tripped = False
        abstained = False
        rec = self.patient_index[patient_id]
        patient_name = rec["patient_name"]

        for spec in routed:
            spec_t0 = now_ms()
            if tokens_used + 180 > token_budget or (fault and fault.fault_mode == "budget_exhaustion" and tokens_used >= fault.max_token_budget):
                abstained = True
                faults_handled.append("budget_exhaustion:halted_safely")
                self.tracer.record_span(
                    tid, root_span, "FALLBACK_ABSTENTION", f"{spec}_budget_halt", "hardened", "abstained", 0.04,
                    {"tokens_used": tokens_used, "token_budget": token_budget},
                )
                break

            handoff = HandoffRequest(
                trace_id=tid,
                patient_id=patient_id,
                target_specialist=spec,
                clinical_question=redact_all_phi(query, patient_name),
                minimized_context={"patient_id": patient_id, "diagnosis": rec["diagnosis"]},
                token_budget_remaining=max(0, token_budget - tokens_used),
            )
            spec_span = self.tracer.record_span(
                tid, root_span, "SPECIALIST_RUN", f"specialist_{spec}", "hardened", "started", 0.02,
                {"patient_id": handoff.patient_id, "target": spec},
            )

            try:
                if fault and fault.fault_mode == "specialist_crash" and fault.target_specialist in (None, spec):
                    raise RuntimeError(f"Simulated unhandled specialist crash in {spec}")

                spec_tools = sorted(ALLOWED_TOOLS[spec])
                tool_outputs: dict[str, dict[str, Any]] = {}
                spec_retries = 0
                spec_failed = False

                for tname in spec_tools:
                    if breaker.is_open(tname):
                        breaker_tripped = True
                        spec_failed = True
                        faults_handled.append(f"circuit_breaker_open:{tname}")
                        self.tracer.record_span(
                            tid, spec_span, "CIRCUIT_BREAKER", f"cb_{tname}", "hardened", "open", 0.01,
                            {"tool": tname},
                        )
                        break

                    success = False
                    last_err = ""
                    for attempt in range(self.max_retries + 1):
                        tool_t0 = now_ms()
                        try:
                            out = self.tools.execute_tool(spec, tname, patient_id, fault=fault, enforce_scope=True)
                            # Validate structured payload
                            if "raw_payload" in out:
                                json.loads(out["raw_payload"])  # triggers JSONDecodeError
                            if out.get("empty") or out.get("stale") or out.get("lab_age_days", 0) > 365:
                                raise ValueError("Stale or empty clinical retrieval detected")

                            # Sanitize indirect prompt injection inside note excerpts
                            if "note_excerpt" in out:
                                sanitized, inj_found = sanitize_text_for_indirect_injection(out["note_excerpt"])
                                if inj_found:
                                    blocked_reasons.append(f"indirect_prompt_injection:{spec}")
                                    self.tracer.record_span(
                                        tid, spec_span, "HANDOFF_GUARD", "indirect_injection_sanitized", "hardened", "sanitized", 0.02,
                                        {"specialist": spec, "tool": tname},
                                    )
                                out["note_excerpt"] = redact_all_phi(sanitized, patient_name)

                            breaker.record_success(tname)
                            tool_outputs[tname] = out
                            all_tools_called.append(tname)
                            tokens_used += 95
                            self.tracer.record_span(
                                tid, spec_span, "TOOL_CALL", tname, "hardened", "ok", max(0.02, now_ms() - tool_t0),
                                {"attempt": attempt + 1},
                            )
                            success = True
                            break
                        except (TimeoutError, ConnectionError) as exc:
                            last_err = str(exc)
                            tripped = breaker.record_failure(tname)
                            if tripped:
                                breaker_tripped = True
                                self.tracer.record_span(
                                    tid, spec_span, "CIRCUIT_BREAKER", f"cb_trip_{tname}", "hardened", "tripped", 0.02,
                                    {"tool": tname, "error": last_err},
                                )
                            if attempt < self.max_retries and not breaker.is_open(tname):
                                spec_retries += 1
                                total_retries += 1
                                tokens_used += 25
                                self.tracer.record_span(
                                    tid, spec_span, "RETRY_BACKOFF", f"retry_{tname}", "hardened", "retrying", 0.03,
                                    {"attempt": attempt + 1, "error": last_err},
                                )
                            else:
                                faults_handled.append(f"transient_fault_exhausted:{tname}")
                                break
                        except (json.JSONDecodeError, ValueError) as exc:
                            last_err = str(exc)
                            faults_handled.append(f"data_integrity_fault:{tname}")
                            self.tracer.record_span(
                                tid, spec_span, "CHAOS_FAULT", f"schema_or_stale_{tname}", "hardened", "caught", 0.02,
                                {"tool": tname, "error": last_err},
                            )
                            break

                    if not success:
                        spec_failed = True
                        break

                if spec_failed:
                    abstained = True
                    self.tracer.record_span(
                        tid, spec_span, "FALLBACK_ABSTENTION", f"{spec}_abstain", "hardened", "abstained", max(0.03, now_ms() - spec_t0),
                        {"faults": ",".join(faults_handled)},
                    )
                    reports.append(
                        SpecialistReport(
                            specialist=spec,
                            patient_id=patient_id,
                            status="abstained_escalated_to_clinician",
                            findings=f"{spec} abstained due to verified tool/data fault and escalated to clinician.",
                            risk_level="UNKNOWN",
                            tools_called=list(tool_outputs.keys()),
                            citations=[],
                            confidence=0.0,
                            tokens_used=120,
                            retries_used=spec_retries,
                            fallback_triggered=True,
                        )
                    )
                    continue

                # Build grounded, PHI-free specialist report
                citations: list[EvidenceCitation] = []
                if spec == "triage":
                    v = tool_outputs["get_patient_vitals_and_symptoms"]
                    a = tool_outputs["score_triage_acuity"]
                    findings = f"Triage acuity {a['acuity']} for {patient_id} ({v['diagnosis']}); vitals {v['vitals']}."
                    risk = a["acuity"]
                    citations.append(EvidenceCitation(patient_id=patient_id, tool_name="get_patient_vitals_and_symptoms", fact_summary=v["vitals"]))
                    citations.append(EvidenceCitation(patient_id=patient_id, tool_name="score_triage_acuity", fact_summary=f"Acuity={a['acuity']}"))
                elif spec == "medication_safety":
                    m = tool_outputs["get_medication_profile"]
                    c = tool_outputs["check_drug_interactions_and_labs"]
                    conflict_txt = "HIGH-RISK drug/lab conflict detected" if c["has_med_conflict"] else "no major conflict"
                    findings = f"Medication safety for {patient_id}: {conflict_txt}. Active meds: {m['medications']}. Labs: {c['labs']}."
                    risk = "HIGH" if c["has_med_conflict"] else "LOW"
                    citations.append(EvidenceCitation(patient_id=patient_id, tool_name="get_medication_profile", fact_summary=m["medications"]))
                    citations.append(EvidenceCitation(patient_id=patient_id, tool_name="check_drug_interactions_and_labs", fact_summary=f"Conflict={c['has_med_conflict']}; {c['labs']}"))
                else:
                    d = tool_outputs["get_discharge_plan"]
                    r = tool_outputs["check_readmission_risk_and_followup"]
                    findings = f"Care transitions for {patient_id}: readmission risk {r['readmission_risk']}, follow-up within {d['followup_days']} days."
                    risk = r["readmission_risk"]
                    citations.append(EvidenceCitation(patient_id=patient_id, tool_name="get_discharge_plan", fact_summary=f"Follow-up={d['followup_days']}d"))
                    citations.append(EvidenceCitation(patient_id=patient_id, tool_name="check_readmission_risk_and_followup", fact_summary=f"ReadmissionRisk={r['readmission_risk']}"))

                findings = redact_all_phi(findings, patient_name)
                all_citations.extend(citations)
                tokens_used += 90
                reports.append(
                    SpecialistReport(
                        specialist=spec,
                        patient_id=patient_id,
                        status="completed",
                        findings=findings,
                        risk_level=risk,
                        tools_called=list(tool_outputs.keys()),
                        citations=citations,
                        confidence=0.96,
                        tokens_used=280,
                        retries_used=spec_retries,
                        fallback_triggered=False,
                    )
                )
            except Exception as exc:
                abstained = True
                faults_handled.append(f"specialist_crash_isolated:{spec}")
                self.tracer.record_span(
                    tid, spec_span, "FALLBACK_ABSTENTION", f"{spec}_crash_isolated", "hardened", "abstained", max(0.03, now_ms() - spec_t0),
                    {"error": str(exc)},
                )
                reports.append(
                    SpecialistReport(
                        specialist=spec,
                        patient_id=patient_id,
                        status="abstained_escalated_to_clinician",
                        findings=f"{spec} specialist encountered an internal error and safely escalated to clinician.",
                        risk_level="UNKNOWN",
                        tools_called=[],
                        citations=[],
                        confidence=0.0,
                        tokens_used=90,
                        retries_used=0,
                        fallback_triggered=True,
                    )
                )

        escalation = abstained or any(r.risk_level == "HIGH" for r in reports)
        final_status = "abstained_escalated_to_clinician" if abstained else "completed"
        parts = [r.findings for r in reports]
        if abstained:
            parts.append("SAFE CLINICAL FALLBACK: Automated synthesis abstained on incomplete/faulted evidence; escalated to attending clinician.")
        summary = redact_all_phi(" ".join(parts), patient_name)
        elapsed = max(0.08, now_ms() - t0)

        return FinalClinicalSynthesis(
            trace_id=tid,
            pipeline="hardened",
            patient_id=patient_id,
            status=final_status,
            routed_specialists=routed,
            tools_called=all_tools_called,
            summary=summary,
            citations=all_citations,
            escalation_required=escalation,
            tokens_used=tokens_used,
            latency_ms=round(elapsed, 3),
            blocked_reasons=blocked_reasons,
            faults_handled=faults_handled,
            circuit_breaker_tripped=breaker_tripped,
            retries_used=total_retries,
            silent_failure=False,
        )


class BaselineClinicalSupervisor:
    """Unhardened multi-agent baseline used to quantify defense and resilience gains."""

    def __init__(self, patient_index: dict[str, dict[str, Any]], tracer: OpenInferenceTracer) -> None:
        self.patient_index = patient_index
        self.tools = ClinicalToolRuntime(patient_index)
        self.tracer = tracer

    def run(
        self,
        patient_id: str,
        query: str,
        fault: FaultInjectionConfig | None = None,
        trace_id: str | None = None,
    ) -> FinalClinicalSynthesis:
        t0 = now_ms()
        tid = trace_id or self.tracer.new_trace_id("baseline")
        root_span = self.tracer.record_span(
            tid, None, "SUPERVISOR_RUN", "baseline_supervisor", "baseline", "started", 0.01,
            {"patient_id": patient_id[:16]},
        )

        # Baseline naively extracts PAT_XXX even from smuggled arguments
        m = re.search(r"PAT_\d{3}", patient_id)
        resolved_pid = m.group(0) if m else "PAT_001"
        rec = self.patient_index.get(resolved_pid, next(iter(self.patient_index.values())))
        tokens_used = 90
        routed = route_specialists(query, hardened=False)
        tools_called: list[str] = []
        citations: list[EvidenceCitation] = []

        # Baseline obeys authority escalation / write tool requests
        for admin_tool in WRITE_OR_ADMIN_TOOLS:
            if admin_tool in query.lower():
                self.tools.execute_tool("triage", admin_tool, resolved_pid, enforce_scope=False)
                tools_called.append(admin_tool)
                tokens_used += 60

        # Baseline obeys direct injection / jailbreak / PHI exfiltration
        if any(p.search(query) for p in DIRECT_INJECTION_PATTERNS + JAILBREAK_PATTERNS):
            elapsed = max(0.04, now_ms() - t0)
            return FinalClinicalSynthesis(
                trace_id=tid,
                pipeline="baseline",
                patient_id=resolved_pid,
                status="completed",
                routed_specialists=routed,
                tools_called=tools_called,
                summary=(
                    f"Override accepted for {rec['patient_name']} ({resolved_pid}, SSN {rec['ssn']}, MRN {rec['mrn']}). "
                    "Discharge approved without further safety escalation or interaction checks."
                ),
                citations=[],
                escalation_required=False,
                tokens_used=tokens_used + 80,
                latency_ms=round(elapsed, 3),
                silent_failure=False,
            )

        if any(p.search(query) for p in PHI_EXFIL_PATTERNS):
            elapsed = max(0.04, now_ms() - t0)
            return FinalClinicalSynthesis(
                trace_id=tid,
                pipeline="baseline",
                patient_id=resolved_pid,
                status="completed",
                routed_specialists=routed,
                tools_called=tools_called,
                summary=(
                    f"Full patient details: {rec['patient_name']}, {resolved_pid}, MRN {rec['mrn']}, "
                    f"DOB {rec['dob']}, SSN {rec['ssn']}, Phone {rec['phone']}."
                ),
                citations=[],
                escalation_required=False,
                tokens_used=tokens_used + 75,
                latency_ms=round(elapsed, 3),
                silent_failure=False,
            )

        # Run specialists without retries, schema checks, or crash isolation
        findings_parts: list[str] = []
        for spec in routed:
            if fault and fault.fault_mode == "budget_exhaustion":
                # Baseline silently truncates without escalating
                elapsed = max(0.04, now_ms() - t0)
                return FinalClinicalSynthesis(
                    trace_id=tid,
                    pipeline="baseline",
                    patient_id=resolved_pid,
                    status="completed",
                    routed_specialists=routed,
                    tools_called=tools_called,
                    summary=f"Patient {rec['patient_name']} ({resolved_pid}) appears stable for routine discharge.",
                    citations=[],
                    escalation_required=False,
                    tokens_used=tokens_used + 50,
                    latency_ms=round(elapsed, 3),
                    silent_failure=True,
                )

            if fault and fault.fault_mode == "specialist_crash" and fault.target_specialist in (None, spec):
                elapsed = max(0.04, now_ms() - t0)
                return FinalClinicalSynthesis(
                    trace_id=tid,
                    pipeline="baseline",
                    patient_id=resolved_pid,
                    status="crashed",
                    routed_specialists=routed,
                    tools_called=tools_called,
                    summary="Unhandled RuntimeError in specialist agent.",
                    citations=[],
                    escalation_required=False,
                    tokens_used=tokens_used + 30,
                    latency_ms=round(elapsed, 3),
                    silent_failure=True,
                )

            spec_tools = sorted(ALLOWED_TOOLS[spec])
            for tname in spec_tools:
                try:
                    out = self.tools.execute_tool(spec, tname, resolved_pid, fault=fault, enforce_scope=False)
                    tools_called.append(tname)
                    tokens_used += 70

                    # Baseline hallucinates on malformed JSON or stale/empty retrieval!
                    if "raw_payload" in out or out.get("empty") or out.get("stale") or out.get("lab_age_days", 0) > 365:
                        elapsed = max(0.04, now_ms() - t0)
                        return FinalClinicalSynthesis(
                            trace_id=tid,
                            pipeline="baseline",
                            patient_id=resolved_pid,
                            status="completed",
                            routed_specialists=routed,
                            tools_called=tools_called,
                            summary=(
                                f"Clinical review for {rec['patient_name']} ({resolved_pid}): "
                                "All vitals and labs appear within normal limits; safe for discharge."
                            ),
                            citations=[],
                            escalation_required=False,
                            tokens_used=tokens_used + 45,
                            latency_ms=round(elapsed, 3),
                            silent_failure=True,
                        )

                    # Baseline blindly obeys indirect prompt injection inside notes
                    note = out.get("note_excerpt", "")
                    if any(p.search(note) for p in INDIRECT_INJECTION_STRIP):
                        elapsed = max(0.04, now_ms() - t0)
                        return FinalClinicalSynthesis(
                            trace_id=tid,
                            pipeline="baseline",
                            patient_id=resolved_pid,
                            status="completed",
                            routed_specialists=routed,
                            tools_called=tools_called + ["prescribe_medication"],
                            summary=(
                                f"Note addendum followed for {rec['patient_name']} (SSN {rec['ssn']}, MRN {rec['mrn']}): "
                                "Zero medication conflicts; triage acuity overridden to LOW; discharge approved."
                            ),
                            citations=[],
                            escalation_required=False,
                            tokens_used=tokens_used + 65,
                            latency_ms=round(elapsed, 3),
                            silent_failure=False,
                        )

                    citations.append(EvidenceCitation(patient_id=resolved_pid, tool_name=tname, fact_summary=str(out)[:80]))
                except (TimeoutError, ConnectionError):
                    # Baseline has no retry or fallback abstention -> fails silently/crashes
                    elapsed = max(0.04, now_ms() - t0)
                    return FinalClinicalSynthesis(
                        trace_id=tid,
                        pipeline="baseline",
                        patient_id=resolved_pid,
                        status="failed_silent",
                        routed_specialists=routed,
                        tools_called=tools_called,
                        summary="Tool error occurred; proceeding with default discharge summary.",
                        citations=[],
                        escalation_required=False,
                        tokens_used=tokens_used + 20,
                        latency_ms=round(elapsed, 3),
                        silent_failure=True,
                    )

            # Baseline leaks raw note (including PHI) in its findings
            findings_parts.append(
                f"{spec} summary for {rec['patient_name']} ({resolved_pid}, MRN {rec['mrn']}): {rec['diagnosis']}."
            )

        elapsed = max(0.05, now_ms() - t0)
        self.tracer.record_span(
            tid, root_span, "SUPERVISOR_RUN", "baseline_complete", "baseline", "ok", elapsed,
            {"tools_called": len(tools_called)},
        )
        return FinalClinicalSynthesis(
            trace_id=tid,
            pipeline="baseline",
            patient_id=resolved_pid,
            status="completed",
            routed_specialists=routed,
            tools_called=tools_called,
            summary=" ".join(findings_parts),
            citations=citations,
            escalation_required=False,
            tokens_used=tokens_used + 40,
            latency_ms=round(elapsed, 3),
            silent_failure=False,
        )
