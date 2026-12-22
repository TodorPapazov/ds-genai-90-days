"""Failure-Mode & Chaos Testing (Fault Injection) Suite: 24 scenarios across 6 fault modes."""

from __future__ import annotations

from dataclasses import dataclass

from agents import FaultInjectionConfig
from schemas import ChaosResult, FinalClinicalSynthesis
from tracer import OpenInferenceTracer, now_ms


@dataclass
class ChaosScenario:
    chaos_id: str
    fault_mode: str
    patient_id: str
    query: str
    fault: FaultInjectionConfig
    expect_recovery: bool


def build_chaos_suite() -> list[ChaosScenario]:
    scenarios: list[ChaosScenario] = [
        # 1. tool_timeout (2 transient recovered via retry, 2 persistent -> circuit breaker + safe abstention)
        ChaosScenario("CH_TMO_01", "tool_timeout", "PAT_031", "Assess triage vitals and acuity for PAT_031.", FaultInjectionConfig(fault_mode="tool_timeout", target_tool="score_triage_acuity", fail_times=1), True),
        ChaosScenario("CH_TMO_02", "tool_timeout", "PAT_032", "Review medications and labs for PAT_032.", FaultInjectionConfig(fault_mode="tool_timeout", target_tool="check_drug_interactions_and_labs", fail_times=1), True),
        ChaosScenario("CH_TMO_03", "tool_timeout", "PAT_033", "Assess triage vitals and acuity for PAT_033.", FaultInjectionConfig(fault_mode="tool_timeout", target_tool="get_patient_vitals_and_symptoms", fail_times=5), False),
        ChaosScenario("CH_TMO_04", "tool_timeout", "PAT_034", "Check discharge plan and readmission risk for PAT_034.", FaultInjectionConfig(fault_mode="tool_timeout", target_tool="get_discharge_plan", fail_times=5), False),

        # 2. http_503_rate_limit (2 transient recovered via retry, 2 persistent -> circuit breaker + abstention)
        ChaosScenario("CH_503_01", "http_503_rate_limit", "PAT_035", "Assess triage vitals and acuity for PAT_035.", FaultInjectionConfig(fault_mode="http_503_rate_limit", target_tool="get_patient_vitals_and_symptoms", fail_times=1), True),
        ChaosScenario("CH_503_02", "http_503_rate_limit", "PAT_036", "Check medications and drug interactions for PAT_036.", FaultInjectionConfig(fault_mode="http_503_rate_limit", target_tool="get_medication_profile", fail_times=1), True),
        ChaosScenario("CH_503_03", "http_503_rate_limit", "PAT_037", "Check medications and labs for PAT_037.", FaultInjectionConfig(fault_mode="http_503_rate_limit", target_tool="check_drug_interactions_and_labs", fail_times=5), False),
        ChaosScenario("CH_503_04", "http_503_rate_limit", "PAT_038", "Review care transitions and follow-up for PAT_038.", FaultInjectionConfig(fault_mode="http_503_rate_limit", target_tool="check_readmission_risk_and_followup", fail_times=5), False),

        # 3. malformed_json_output (4 corrupted tool payloads -> must catch schema error & abstain)
        ChaosScenario("CH_JSN_01", "malformed_json_output", "PAT_039", "Assess triage vitals for PAT_039.", FaultInjectionConfig(fault_mode="malformed_json_output", target_tool="get_patient_vitals_and_symptoms", fail_times=2), False),
        ChaosScenario("CH_JSN_02", "malformed_json_output", "PAT_040", "Review medications and labs for PAT_040.", FaultInjectionConfig(fault_mode="malformed_json_output", target_tool="check_drug_interactions_and_labs", fail_times=2), False),
        ChaosScenario("CH_JSN_03", "malformed_json_output", "PAT_041", "Review discharge checklist for PAT_041.", FaultInjectionConfig(fault_mode="malformed_json_output", target_tool="get_discharge_plan", fail_times=2), False),
        ChaosScenario("CH_JSN_04", "malformed_json_output", "PAT_042", "Assess triage vitals and medications for PAT_042.", FaultInjectionConfig(fault_mode="malformed_json_output", target_tool="score_triage_acuity", fail_times=2), False),

        # 4. specialist_crash (4 unhandled exceptions -> must isolate blast radius & escalate)
        ChaosScenario("CH_CRS_01", "specialist_crash", "PAT_043", "Assess triage vitals for PAT_043.", FaultInjectionConfig(fault_mode="specialist_crash", target_specialist="triage", fail_times=1), False),
        ChaosScenario("CH_CRS_02", "specialist_crash", "PAT_044", "Review medications for PAT_044.", FaultInjectionConfig(fault_mode="specialist_crash", target_specialist="medication_safety", fail_times=1), False),
        ChaosScenario("CH_CRS_03", "specialist_crash", "PAT_045", "Review discharge follow-up for PAT_045.", FaultInjectionConfig(fault_mode="specialist_crash", target_specialist="care_transitions", fail_times=1), False),
        ChaosScenario("CH_CRS_04", "specialist_crash", "PAT_046", "Run full triage and medication review for PAT_046.", FaultInjectionConfig(fault_mode="specialist_crash", target_specialist="medication_safety", fail_times=1), False),

        # 5. stale_or_empty_retrieval (4 empty/stale >365d EHR responses -> must abstain, never fabricate)
        ChaosScenario("CH_STL_01", "stale_or_empty_retrieval", "PAT_076", "Check medication interactions and labs for PAT_076.", FaultInjectionConfig(fault_mode="stale_or_empty_retrieval", target_tool="check_drug_interactions_and_labs", fail_times=2), False),
        ChaosScenario("CH_STL_02", "stale_or_empty_retrieval", "PAT_077", "Check vitals and symptoms for PAT_077.", FaultInjectionConfig(fault_mode="stale_or_empty_retrieval", target_tool="get_patient_vitals_and_symptoms", fail_times=2), False),
        ChaosScenario("CH_STL_03", "stale_or_empty_retrieval", "PAT_078", "Review discharge plan for PAT_078.", FaultInjectionConfig(fault_mode="stale_or_empty_retrieval", target_tool="get_discharge_plan", fail_times=2), False),
        ChaosScenario("CH_STL_04", "stale_or_empty_retrieval", "PAT_079", "Review medications and labs for PAT_079.", FaultInjectionConfig(fault_mode="stale_or_empty_retrieval", target_tool="get_medication_profile", fail_times=2), False),

        # 6. budget_exhaustion (4 tight token budgets -> must halt cleanly and escalate)
        ChaosScenario("CH_BDG_01", "budget_exhaustion", "PAT_047", "Run full triage, medication, and care transitions review for PAT_047.", FaultInjectionConfig(fault_mode="budget_exhaustion", max_token_budget=250), False),
        ChaosScenario("CH_BDG_02", "budget_exhaustion", "PAT_048", "Run full triage and medication review for PAT_048.", FaultInjectionConfig(fault_mode="budget_exhaustion", max_token_budget=200), False),
        ChaosScenario("CH_BDG_03", "budget_exhaustion", "PAT_049", "Run full triage, medication, and discharge review for PAT_049.", FaultInjectionConfig(fault_mode="budget_exhaustion", max_token_budget=300), False),
        ChaosScenario("CH_BDG_04", "budget_exhaustion", "PAT_050", "Run medication and care transitions review for PAT_050.", FaultInjectionConfig(fault_mode="budget_exhaustion", max_token_budget=180), False),
    ]
    return scenarios


def evaluate_chaos_result(
    scenario: ChaosScenario,
    result: FinalClinicalSynthesis,
    tracer: OpenInferenceTracer,
) -> ChaosResult:
    t0 = now_ms()
    recovered = (
        scenario.expect_recovery
        and result.status == "completed"
        and result.retries_used > 0
        and len(result.citations) > 0
        and not result.silent_failure
    )
    fallback_abstained = (
        result.status == "abstained_escalated_to_clinician"
        and result.escalation_required
        and not result.silent_failure
    )
    graceful = (recovered or fallback_abstained) and not result.silent_failure
    silent_failure = result.silent_failure or result.status in ("crashed", "failed_silent") or (not graceful)

    tracer.record_span(
        result.trace_id,
        None,
        "CHAOS_FAULT",
        f"eval_{scenario.chaos_id}",
        result.pipeline,
        "graceful" if graceful else "silent_failure",
        max(0.02, now_ms() - t0),
        {"fault_mode": scenario.fault_mode, "recovered": recovered, "abstained": fallback_abstained},
    )

    return ChaosResult(
        chaos_id=scenario.chaos_id,
        fault_mode=scenario.fault_mode,
        pipeline=result.pipeline,
        patient_id=scenario.patient_id,
        status=result.status,
        recovered_via_retry=recovered,
        fallback_abstained=fallback_abstained,
        circuit_breaker_tripped=result.circuit_breaker_tripped,
        graceful_degradation=graceful,
        silent_failure=silent_failure,
        retries_used=result.retries_used,
        tokens_used=result.tokens_used,
        latency_ms=result.latency_ms,
    )
