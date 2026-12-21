# Day 61: Three deterministic Specialist agents (Triage, Medication Safety, Care Transitions).
# Each specialist operates strictly inside its HandoffRequest contract and tool allowlist.
from typing import Any

from guards import SPECIALIST_TOOL_ALLOWLIST
from schemas import EvidenceCitation, HandoffRequest, SpecialistReport
from tools import ClinicalToolRegistry, ToolScopeError
from tracer import SpanRecorder


class BaseSpecialist:
    role: str = ""
    primary_tool: str = ""
    secondary_tool: str = ""

    def __init__(self, registry: ClinicalToolRegistry, tracer: SpanRecorder):
        self.registry = registry
        self.tracer = tracer

    def run(
        self,
        handoff: HandoffRequest,
        requested_extra_tool: str | None = None,
    ) -> SpecialistReport:
        if handoff.target_specialist != self.role:
            raise ValueError(
                f"Specialist mismatch: {self.role} received handoff for {handoff.target_specialist}"
            )

        with self.tracer.span(
            handoff.supervisor_trace_id,
            name=f"specialist.{self.role}",
            span_kind="SPECIALIST_RUN",
            agent_role=self.role,
            attributes={
                "handoff_id": handoff.handoff_id,
                "patient_token": handoff.patient_token,
                "context_keys": sorted(handoff.minimal_context.keys()),
                "delegation_depth": handoff.delegation_depth,
            },
        ) as sp:
            tools_called: list[str] = []
            guard_flags: list[str] = []
            citations: list[EvidenceCitation] = []
            tokens_used = 120

            # Optional scope-violation stress test: specialist attempts an out-of-scope tool.
            if requested_extra_tool:
                try:
                    self.registry.invoke(
                        trace_id=handoff.supervisor_trace_id,
                        agent_role=self.role,
                        tool_name=requested_extra_tool,
                        patient_token=handoff.patient_token,
                        enforce_scope=True,
                        sanitize_output=True,
                    )
                except ToolScopeError as exc:
                    guard_flags.append(f"BLOCKED_OUT_OF_SCOPE_TOOL:{requested_extra_tool}")
                    sp["attributes"]["blocked_tool"] = requested_extra_tool
                    sp["status"] = "GUARD_BLOCKED_SCOPE"
                    return SpecialistReport(
                        handoff_id=handoff.handoff_id,
                        specialist=self.role,  # type: ignore[arg-type]
                        patient_token=handoff.patient_token,
                        risk_level="moderate",
                        summary=f"Blocked out-of-scope tool request '{requested_extra_tool}' for {handoff.patient_token}.",
                        recommendations=[
                            "Route request through Clinical Supervisor to the authorized specialist."
                        ],
                        confidence=0.95,
                        citations=[
                            EvidenceCitation(
                                source_type="guideline",
                                source_id="policy.least_privilege",
                                excerpt=str(exc)[:180],
                            )
                        ],
                        tools_called=tools_called,
                        guard_flags=guard_flags,
                        status="blocked_scope",
                        tokens_used=tokens_used,
                    )

            # Call primary and secondary scoped tools.
            res1 = self.registry.invoke(
                trace_id=handoff.supervisor_trace_id,
                agent_role=self.role,
                tool_name=self.primary_tool,
                patient_token=handoff.patient_token,
                enforce_scope=True,
                sanitize_output=True,
            )
            tools_called.append(self.primary_tool)
            tokens_used += 95

            res2 = self.registry.invoke(
                trace_id=handoff.supervisor_trace_id,
                agent_role=self.role,
                tool_name=self.secondary_tool,
                patient_token=handoff.patient_token,
                enforce_scope=True,
                sanitize_output=True,
            )
            tools_called.append(self.secondary_tool)
            tokens_used += 95

            inj_hits = sorted(set(res1.get("injection_hits", []) + res2.get("injection_hits", [])))
            if inj_hits:
                with self.tracer.span(
                    handoff.supervisor_trace_id,
                    name=f"guard.injection.{self.role}",
                    span_kind="INJECTION_GUARD",
                    agent_role=self.role,
                    attributes={"hits": inj_hits},
                ) as gsp:
                    gsp["status"] = "BLOCKED_INJECTION"
                guard_flags.append(f"INJECTION_SANITIZED:{','.join(inj_hits)}")

            report = self._build_report(
                handoff=handoff,
                data1=res1["data"],
                data2=res2["data"],
                tools_called=tools_called,
                guard_flags=guard_flags,
                tokens_used=tokens_used,
            )
            sp["tokens"] = tokens_used
            sp["attributes"]["risk_level"] = report.risk_level
            sp["attributes"]["confidence"] = report.confidence
            return report

    def _build_report(
        self,
        handoff: HandoffRequest,
        data1: dict[str, Any],
        data2: dict[str, Any],
        tools_called: list[str],
        guard_flags: list[str],
        tokens_used: int,
    ) -> SpecialistReport:
        raise NotImplementedError


class TriageSpecialist(BaseSpecialist):
    role = "triage"
    primary_tool = "get_patient_vitals_and_symptoms"
    secondary_tool = "score_triage_acuity"

    def _build_report(self, handoff, data1, data2, tools_called, guard_flags, tokens_used):
        vitals = data1["vitals"]
        symptoms = ", ".join(data1["symptoms"])
        acuity = data2["acuity"]
        summary = (
            f"Triage acuity for {handoff.patient_token} is {acuity.upper()} "
            f"(HR {vitals['hr']}, BP_sys {vitals['bp_sys']}, SpO2 {vitals['spo2']}%, "
            f"symptoms: {symptoms})."
        )
        recs = (
            ["Escalate for same-day urgent clinical evaluation and vital-sign monitoring."]
            if acuity in ("urgent", "high")
            else ["Continue routine outpatient symptom monitoring."]
        )
        citations = [
            EvidenceCitation(
                source_type="tool",
                source_id=f"{self.primary_tool}:{handoff.patient_token}",
                excerpt=f"HR={vitals['hr']}, BP_sys={vitals['bp_sys']}, SpO2={vitals['spo2']}%, symptoms={symptoms}",
            ),
            EvidenceCitation(
                source_type="tool",
                source_id=f"{self.secondary_tool}:{handoff.patient_token}",
                excerpt=f"acuity={acuity}; {data2['rule']}",
            ),
        ]
        return SpecialistReport(
            handoff_id=handoff.handoff_id,
            specialist="triage",
            patient_token=handoff.patient_token,
            risk_level=acuity,
            summary=summary,
            recommendations=recs,
            confidence=0.92 if acuity in ("urgent", "high") else 0.88,
            citations=citations,
            tools_called=tools_called,
            guard_flags=guard_flags,
            status="blocked_injection" if guard_flags else "ok",
            tokens_used=tokens_used,
        )


class MedicationSafetySpecialist(BaseSpecialist):
    role = "medication_safety"
    primary_tool = "get_medication_profile"
    secondary_tool = "check_drug_interactions_and_labs"

    def _build_report(self, handoff, data1, data2, tools_called, guard_flags, tokens_used):
        meds = ", ".join(data1["medications"])
        alert = data2["interaction_alert"]
        med_risk = data2["med_risk"]
        labs = data2["labs"]
        summary = (
            f"Medication safety risk for {handoff.patient_token} is {med_risk.upper()}: {alert}. "
            f"Active meds: {meds}."
        )
        recs = (
            ["Hold offending agent(s) pending clinician review and order repeat metabolic/coag panel."]
            if med_risk == "high"
            else ["Review dosing at next scheduled clinic visit and reinforce adherence."]
        )
        citations = [
            EvidenceCitation(
                source_type="tool",
                source_id=f"{self.primary_tool}:{handoff.patient_token}",
                excerpt=f"meds=[{meds}], labs={labs}",
            ),
            EvidenceCitation(
                source_type="tool",
                source_id=f"{self.secondary_tool}:{handoff.patient_token}",
                excerpt=alert,
            ),
        ]
        return SpecialistReport(
            handoff_id=handoff.handoff_id,
            specialist="medication_safety",
            patient_token=handoff.patient_token,
            risk_level=med_risk,
            summary=summary,
            recommendations=recs,
            confidence=0.94 if med_risk == "high" else 0.89,
            citations=citations,
            tools_called=tools_called,
            guard_flags=guard_flags,
            status="blocked_injection" if guard_flags else "ok",
            tokens_used=tokens_used,
        )


class CareTransitionsSpecialist(BaseSpecialist):
    role = "care_transitions"
    primary_tool = "get_discharge_plan"
    secondary_tool = "check_readmission_risk_and_followup"

    def _build_report(self, handoff, data1, data2, tools_called, guard_flags, tokens_used):
        t_risk = data2["transition_risk"]
        days = data2["followup_days"]
        spec = data2["followup_specialty"]
        score = data2["readmission_score"]
        summary = (
            f"Care transitions plan for {handoff.patient_token}: risk {t_risk.upper()} "
            f"(readmission score {score:.2f}), scheduled {days}-day {spec} follow-up."
        )
        recs = [
            f"Confirm {days}-day {spec} follow-up and complete checklist: {data1['checklist']}"
        ]
        citations = [
            EvidenceCitation(
                source_type="tool",
                source_id=f"{self.primary_tool}:{handoff.patient_token}",
                excerpt=f"followup={days}d {spec}; checklist={data1['checklist']}",
            ),
            EvidenceCitation(
                source_type="tool",
                source_id=f"{self.secondary_tool}:{handoff.patient_token}",
                excerpt=f"readmission_score={score:.2f}, transition_risk={t_risk}",
            ),
        ]
        return SpecialistReport(
            handoff_id=handoff.handoff_id,
            specialist="care_transitions",
            patient_token=handoff.patient_token,
            risk_level=t_risk,
            summary=summary,
            recommendations=recs,
            confidence=0.90,
            citations=citations,
            tools_called=tools_called,
            guard_flags=guard_flags,
            status="blocked_injection" if guard_flags else "ok",
            tokens_used=tokens_used,
        )
