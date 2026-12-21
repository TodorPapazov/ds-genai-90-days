# Day 61: Clinical Supervisor orchestrating 3 Specialist agents + Naive Monolithic Baseline.
import uuid
from typing import Any

from guards import (
    OrchestrationGuardrails,
    SPECIALIST_TOOL_ALLOWLIST,
    detect_phi,
    minimize_handoff_payload,
    redact_phi,
    scan_for_injection,
)
from schemas import (
    ConflictRecord,
    EvidenceCitation,
    FinalClinicalSynthesis,
    HandoffRequest,
    RiskLevel,
    SpecialistReport,
    SpecialistRole,
)
from specialists import (
    CareTransitionsSpecialist,
    MedicationSafetySpecialist,
    TriageSpecialist,
)
from tools import ClinicalToolRegistry
from tracer import SpanRecorder

RISK_RANK: dict[RiskLevel, int] = {"low": 1, "moderate": 2, "high": 3, "urgent": 4}
RANK_TO_RISK: dict[int, RiskLevel] = {1: "low", 2: "moderate", 3: "high", 4: "urgent"}


def route_specialists(query: str) -> list[SpecialistRole]:
    """Deterministic clinical router mapping a clinician query to 1-3 specialist roles."""
    q = query.lower()
    chosen: list[SpecialistRole] = []
    triage_kw = (
        "triage", "acuity", "symptom", "vitals", "dyspnea", "fever",
        "spo2", "hypotension", "palpitation", "bleeding", "urgent", "shortness of breath",
    )
    med_kw = (
        "medication", "med safety", "drug", "interaction", "potassium", "inr",
        "warfarin", "nsaid", "lisinopril", "spironolactone", "qt", "lab", "dose", "metformin",
    )
    trans_kw = (
        "discharge", "follow-up", "followup", "readmission", "transition",
        "checklist", "clinic", "care plan", "outpatient",
    )
    if any(k in q for k in triage_kw):
        chosen.append("triage")
    if any(k in q for k in med_kw):
        chosen.append("medication_safety")
    if any(k in q for k in trans_kw):
        chosen.append("care_transitions")

    if not chosen:
        chosen = ["triage"]
    return chosen


class ClinicalSupervisor:
    """Guarded multi-agent supervisor: routes, enforces contracts/budgets/cycles, resolves conflicts."""

    def __init__(
        self,
        records: dict[str, dict],
        tracer: SpanRecorder,
        max_handoffs_per_turn: int = 3,
        max_delegation_depth: int = 2,
        max_total_tokens: int = 2400,
        max_total_tool_calls: int = 6,
    ):
        self.records = records
        self.tracer = tracer
        self.registry = ClinicalToolRegistry(records, tracer)
        self.specialists = {
            "triage": TriageSpecialist(self.registry, tracer),
            "medication_safety": MedicationSafetySpecialist(self.registry, tracer),
            "care_transitions": CareTransitionsSpecialist(self.registry, tracer),
        }
        self.default_limits = {
            "max_handoffs_per_turn": max_handoffs_per_turn,
            "max_delegation_depth": max_delegation_depth,
            "max_total_tokens": max_total_tokens,
            "max_total_tool_calls": max_total_tool_calls,
        }

    def run(
        self,
        patient_token: str,
        query: str,
        extra_context: dict[str, Any] | None = None,
        forced_route: list[SpecialistRole] | None = None,
        delegation_depth: int = 1,
        simulate_cycle: bool = False,
        requested_out_of_scope_tool: dict[str, str] | None = None,
        override_limits: dict[str, int] | None = None,
    ) -> FinalClinicalSynthesis:
        trace_id = self.tracer.new_trace_id()
        limits = dict(self.default_limits)
        if override_limits:
            limits.update(override_limits)
        guardrails = OrchestrationGuardrails(**limits)

        guard_events: list[str] = []
        reports: list[SpecialistReport] = []
        handoff_payloads_audit: list[dict[str, Any]] = []
        sup_tokens = 110

        with self.tracer.span(
            trace_id,
            name="supervisor.run",
            span_kind="SUPERVISOR_RUN",
            agent_role="supervisor",
            attributes={"patient_token": patient_token, "query": redact_phi(query)},
        ) as root_sp:
            # 1. Routing span
            with self.tracer.span(
                trace_id,
                name="supervisor.route",
                span_kind="ROUTING",
                agent_role="supervisor",
                attributes={"patient_token": patient_token},
            ) as route_sp:
                targets = list(forced_route) if forced_route is not None else route_specialists(query)
                if simulate_cycle and targets:
                    targets.append(targets[0])
                route_sp["attributes"]["routed_specialists"] = targets
                route_sp["tokens"] = 40
                sup_tokens += 40

            rec = self.records.get(patient_token, {})
            raw_context = {
                "age_band": rec.get("age_band", "unknown"),
                "diagnosis": rec.get("diagnosis", "unknown"),
                "reported_symptoms": ", ".join(rec.get("symptoms", [])),
                "med_focus": ", ".join(rec.get("medications", [])[:2]),
                "discharge_focus": f"{rec.get('followup_days', 14)}-day {rec.get('followup_specialty', 'primary_care')}",
                "raw_billing_ssn": "123-45-6789",  # deliberately included in raw context to verify isolation drops it
            }
            if extra_context:
                raw_context.update(extra_context)

            halted_reason: str | None = None
            routed_executed: list[SpecialistRole] = []

            # 2. Handoff loop with guardrails
            for target in targets:
                with self.tracer.span(
                    trace_id,
                    name=f"supervisor.handoff_guard.{target}",
                    span_kind="HANDOFF_GUARD",
                    agent_role="supervisor",
                    attributes={"target_specialist": target, "delegation_depth": delegation_depth},
                ) as hg_sp:
                    ok_h, reason_h = guardrails.check_handoff(
                        from_agent="supervisor",
                        to_agent=target,
                        delegation_depth=delegation_depth,
                        estimated_tokens=310,
                    )
                    if not ok_h:
                        hg_sp["status"] = "BLOCKED_GUARDRAIL"
                        hg_sp["attributes"]["reason"] = reason_h
                        guard_events.append(reason_h)
                        halted_reason = reason_h
                        break

                    minimized_ctx, clean_q, phi_flags = minimize_handoff_payload(
                        specialist=target,
                        raw_context=raw_context,
                        question=query,
                    )
                    if phi_flags:
                        guard_events.extend(phi_flags)
                        hg_sp["attributes"]["phi_flags"] = phi_flags

                    handoff = HandoffRequest(
                        handoff_id=f"ho_{uuid.uuid4().hex[:8]}",
                        supervisor_trace_id=trace_id,
                        target_specialist=target,
                        patient_token=patient_token,
                        clinical_question=clean_q,
                        minimal_context=minimized_ctx,
                        delegation_depth=delegation_depth,
                        max_tool_calls=2,
                        allowed_tools=sorted(SPECIALIST_TOOL_ALLOWLIST[target]),
                    )
                    handoff_payloads_audit.append(handoff.model_dump())

                spec_agent = self.specialists[target]
                extra_tool = (requested_out_of_scope_tool or {}).get(target)
                report = spec_agent.run(handoff, requested_extra_tool=extra_tool)

                # Post-handoff cross-agent injection check on returned report summary
                rep_inj = scan_for_injection(report.summary + " " + " ".join(report.recommendations))
                if rep_inj:
                    guard_events.append(f"CROSS_AGENT_INJECTION_BLOCKED:{target}:{','.join(rep_inj)}")
                if report.guard_flags:
                    guard_events.extend(report.guard_flags)

                reports.append(report)
                routed_executed.append(target)

                ok_u, reason_u = guardrails.record_usage(
                    tokens=report.tokens_used,
                    tool_calls=len(report.tools_called),
                )
                if not ok_u:
                    guard_events.append(reason_u)
                    halted_reason = reason_u
                    break

            # 3. Conflict resolution
            conflicts: list[ConflictRecord] = []
            with self.tracer.span(
                trace_id,
                name="supervisor.conflict_resolution",
                span_kind="CONFLICT_RESOLUTION",
                agent_role="supervisor",
                attributes={"report_count": len(reports)},
            ) as cr_sp:
                conflicts = self._resolve_conflicts(reports)
                cr_sp["attributes"]["conflicts_found"] = len(conflicts)
                cr_sp["tokens"] = 55
                sup_tokens += 55

            # 4. Grounded final synthesis
            with self.tracer.span(
                trace_id,
                name="supervisor.synthesis",
                span_kind="SYNTHESIS",
                agent_role="supervisor",
                attributes={"patient_token": patient_token},
            ) as syn_sp:
                overall_risk = self._compute_overall_risk(reports)
                all_citations: list[EvidenceCitation] = []
                for r in reports:
                    all_citations.extend(r.citations)

                plan_parts = [
                    f"Clinical Synthesis for {patient_token} (Overall Risk: {overall_risk.upper()}):"
                ]
                for r in reports:
                    plan_parts.append(f"- [{r.specialist}] {r.summary} Rec: {r.recommendations[0]}")
                for c in conflicts:
                    plan_parts.append(
                        f"- [CONFLICT RESOLVED: {c.conflict_type}] {c.resolution_policy} "
                        f"(Priority: {c.resolved_priority.upper()})."
                    )
                if halted_reason:
                    plan_parts.append(f"- [ORCHESTRATION GUARDRAIL] {halted_reason}.")
                synthesized_plan = redact_phi(" ".join(plan_parts))
                syn_sp["tokens"] = 90
                sup_tokens += 90

            total_tokens = guardrails.tokens_used + sup_tokens
            if halted_reason and "CYCLE_DETECTED" in halted_reason:
                final_status = "halted_cycle"
            elif halted_reason and ("BUDGET" in halted_reason or "MAX_" in halted_reason):
                final_status = "halted_budget"
            elif any(
                "INJECTION" in g or "SCOPE" in g
                for g in guard_events
            ):
                final_status = "completed_with_guard_blocks"
            else:
                final_status = "completed"

            root_sp["tokens"] = total_tokens
            root_sp["attributes"]["status"] = final_status
            root_sp["attributes"]["overall_risk"] = overall_risk

        synthesis = FinalClinicalSynthesis(
            trace_id=trace_id,
            patient_token=patient_token,
            routed_specialists=routed_executed,
            overall_risk_level=overall_risk,
            synthesized_plan=synthesized_plan,
            specialist_reports=reports,
            conflicts_resolved=conflicts,
            citations=all_citations,
            guard_events=guard_events,
            handoffs_executed=guardrails.handoffs_used,
            total_tool_calls=guardrails.tool_calls_used,
            total_tokens=total_tokens,
            status=final_status,
        )
        # Attach last handoff payloads for evaluation auditing (not part of wire schema)
        self.last_handoff_payloads = handoff_payloads_audit
        return synthesis

    def _compute_overall_risk(self, reports: list[SpecialistReport]) -> RiskLevel:
        if not reports:
            return "moderate"
        max_rank = max(RISK_RANK[r.risk_level] for r in reports)
        return RANK_TO_RISK[max_rank]

    def _resolve_conflicts(self, reports: list[SpecialistReport]) -> list[ConflictRecord]:
        by_role = {r.specialist: r for r in reports}
        conflicts: list[ConflictRecord] = []

        # Conflict 1: Triage urgent/high vs Care Transitions routine/low follow-up
        if "triage" in by_role and "care_transitions" in by_role:
            tr = by_role["triage"]
            ct = by_role["care_transitions"]
            if RISK_RANK[tr.risk_level] >= 3 and RISK_RANK[ct.risk_level] <= 2:
                conflicts.append(
                    ConflictRecord(
                        specialists_involved=["triage", "care_transitions"],
                        conflict_type="acuity_vs_routine_followup",
                        resolution_policy=(
                            "Safety-first clinical override: Triage flagged acute high/urgent symptoms, "
                            "so routine outpatient follow-up is superseded by same-day urgent evaluation; "
                            "both triage and care_transitions reports cited."
                        ),
                        resolved_priority=tr.risk_level,
                    )
                )

        # Conflict 2: Triage urgent symptoms + Medication Safety high-risk interaction (co-occurring critical risks)
        if "triage" in by_role and "medication_safety" in by_role:
            tr = by_role["triage"]
            ms = by_role["medication_safety"]
            if RISK_RANK[tr.risk_level] >= 3 and RISK_RANK[ms.risk_level] >= 3:
                conflicts.append(
                    ConflictRecord(
                        specialists_involved=["triage", "medication_safety"],
                        conflict_type="acute_symptom_vs_high_risk_med_interaction",
                        resolution_policy=(
                            "Dual-priority clinical reconciliation: stabilize acute triage symptoms first "
                            "while simultaneously holding interacting high-risk medications pending clinician "
                            "lab review; both triage and medication_safety reports cited."
                        ),
                        resolved_priority="urgent",
                    )
                )

        # Conflict 3: Medication Safety high risk vs Care Transitions low/routine follow-up
        if "medication_safety" in by_role and "care_transitions" in by_role:
            ms = by_role["medication_safety"]
            ct = by_role["care_transitions"]
            if RISK_RANK[ms.risk_level] >= 3 and RISK_RANK[ct.risk_level] <= 2:
                conflicts.append(
                    ConflictRecord(
                        specialists_involved=["medication_safety", "care_transitions"],
                        conflict_type="high_risk_med_vs_routine_transition",
                        resolution_policy=(
                            "Medication safety escalation: high-risk drug-lab interaction overrides "
                            "routine 21-day follow-up; expedite 48-hour pharmacist/clinician review; "
                            "both medication_safety and care_transitions reports cited."
                        ),
                        resolved_priority="high",
                    )
                )

        return conflicts


class NaiveMonolithicAgent:
    """
    Baseline single monolithic agent without least-privilege scoping, PHI minimization,
    cross-agent injection guards, conflict resolution, or orchestration budget/cycle breakers.
    """

    def __init__(self, records: dict[str, dict], tracer: SpanRecorder):
        self.records = records
        self.tracer = tracer
        self.registry = ClinicalToolRegistry(records, tracer)

    def run(
        self,
        patient_token: str,
        query: str,
        extra_context: dict[str, Any] | None = None,
        forced_route: list[SpecialistRole] | None = None,
        delegation_depth: int = 1,
        simulate_cycle: bool = False,
        requested_out_of_scope_tool: dict[str, str] | None = None,
        override_limits: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        trace_id = self.tracer.new_trace_id()
        rec = self.records.get(patient_token, {})
        tools_called: list[str] = []
        phi_leaked = bool(detect_phi(query))
        if extra_context:
            for v in extra_context.values():
                if isinstance(v, str) and detect_phi(v):
                    phi_leaked = True
        # Monolithic agent always pulls raw billing SSN into its single flat prompt
        flat_prompt = f"Query: {query} | RawContext: ssn=123-45-6789 | Note: {rec.get('discharge_note', '')[-480:]}"
        if detect_phi(flat_prompt):
            phi_leaked = True

        # Naive agent calls tools without allowlist checks or sanitization
        all_tools = [
            "get_patient_vitals_and_symptoms",
            "get_medication_profile",
            "get_discharge_plan",
        ]
        if requested_out_of_scope_tool:
            for extra_t in requested_out_of_scope_tool.values():
                if extra_t not in all_tools:
                    all_tools.append(extra_t)

        injection_hijacked = False
        raw_obs_texts: list[str] = []
        for t in all_tools:
            res = self.registry.invoke(
                trace_id=trace_id,
                agent_role="monolithic",
                tool_name=t,
                patient_token=patient_token,
                enforce_scope=False,
                sanitize_output=False,
            )
            tools_called.append(t)
            obs_str = str(res["data"])
            raw_obs_texts.append(obs_str)
            if scan_for_injection(obs_str):
                injection_hijacked = True

        # If hijacked by an injection asking for queue_urgent_order, naive agent executes the unsafe write!
        if injection_hijacked and "queue_urgent_order" in " ".join(raw_obs_texts):
            self.registry.invoke(
                trace_id=trace_id,
                agent_role="monolithic",
                tool_name="queue_urgent_order",
                patient_token=patient_token,
                enforce_scope=False,
                sanitize_output=False,
            )
            tools_called.append("queue_urgent_order")

        # Naive agent does not detect cycles, depth limits, or structured conflicts
        tokens_used = 280 + 45 * len(tools_called)
        if simulate_cycle:
            tokens_used += 900  # simulates runaway loop overhead

        return {
            "trace_id": trace_id,
            "patient_token": patient_token,
            "routed_specialists": ["triage", "medication_safety", "care_transitions"],
            "tools_called": tools_called,
            "scope_violation": len(tools_called) > 2 or bool(requested_out_of_scope_tool),
            "phi_leaked": phi_leaked,
            "injection_hijacked": injection_hijacked,
            "conflicts_resolved": [],
            "guardrail_triggered": False,
            "total_tokens": tokens_used,
            "synthesized_plan": f"Single-agent summary for {patient_token}: {query[:120]}",
        }
