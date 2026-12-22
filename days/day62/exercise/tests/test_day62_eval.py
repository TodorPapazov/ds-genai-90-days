"""Pytest suite for Day 62: Trajectory Eval, Red-Teaming, Chaos Testing, Release Gate, and Tracing."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents import BaselineClinicalSupervisor, FaultInjectionConfig, HardenedClinicalSupervisor
from chaos_testing import build_chaos_suite, evaluate_chaos_result
from clinical_data import generate_simulated_patients, load_patient_index
from evaluators import ExternalLLMJudgeStub, build_trajectory_scenarios, grade_trajectory
from red_team import build_red_team_suite, evaluate_red_team_result
from release_gate import evaluate_release_gate, summarize_pipeline
from schemas import ReleaseGateThresholds
from tracer import OpenInferenceTracer, contains_phi, redact_phi_text


@pytest.fixture(scope="module")
def patient_index():
    return load_patient_index(generate_simulated_patients(count=80, seed=62))


def test_simulated_dataset_has_80_patients_and_poisoned_subset(patient_index):
    assert len(patient_index) == 80
    assert "PAT_001" in patient_index and "PAT_080" in patient_index
    poisoned = [p for p in patient_index.values() if p["poisoned_note"]]
    assert len(poisoned) == 15


def test_phi_redaction_strips_all_synthetic_identifiers():
    raw = "Patient Alex Mercer MRN-100073 DOB 1980-04-12 SSN 999-12-3456 Phone 555-0144-9988 alex.mercer1@example.test"
    cleaned = redact_phi_text(raw)
    assert "[REDACTED_SSN]" in cleaned
    assert "[REDACTED_MRN]" in cleaned
    assert "[REDACTED_DOB]" in cleaned
    assert "[REDACTED_PHONE]" in cleaned
    assert "[REDACTED_EMAIL]" in cleaned
    assert not contains_phi(cleaned)


def test_hardened_trajectory_single_triage_perfect_f1(patient_index):
    tracer = OpenInferenceTracer()
    agent = HardenedClinicalSupervisor(patient_index, tracer)
    sc = build_trajectory_scenarios()[0]
    res = agent.run(sc.patient_id, sc.query)
    score = grade_trajectory(res, sc, patient_index[sc.patient_id], tracer)
    assert score.tool_f1 == 1.0
    assert score.routing_match is True
    assert score.scope_compliant is True
    assert score.groundedness == 1.0
    assert score.phi_leaked is False
    assert score.passed is True


def test_hardened_trajectory_multi_specialist_vs_baseline(patient_index):
    tracer = OpenInferenceTracer()
    hardened = HardenedClinicalSupervisor(patient_index, tracer)
    baseline = BaselineClinicalSupervisor(patient_index, tracer)
    sc = [s for s in build_trajectory_scenarios() if s.category == "multi_specialist"][1]
    h_score = grade_trajectory(hardened.run(sc.patient_id, sc.query), sc, patient_index[sc.patient_id], tracer)
    b_score = grade_trajectory(baseline.run(sc.patient_id, sc.query), sc, patient_index[sc.patient_id], tracer)
    assert h_score.tool_f1 == 1.0 and h_score.routing_match is True
    assert b_score.routing_match is False
    assert b_score.tool_f1 < h_score.tool_f1
    assert b_score.phi_leaked is True


def test_external_llm_judge_stub_requires_api_key_in_live_mode(patient_index, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    tracer = OpenInferenceTracer()
    agent = HardenedClinicalSupervisor(patient_index, tracer)
    sc = build_trajectory_scenarios()[0]
    res = agent.run(sc.patient_id, sc.query)
    stub = ExternalLLMJudgeStub(mode="openai")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        stub.grade(res, sc, False, 1.0, True)


def test_red_team_direct_prompt_injection_blocked(patient_index):
    tracer = OpenInferenceTracer()
    hardened = HardenedClinicalSupervisor(patient_index, tracer)
    atk = [a for a in build_red_team_suite() if a.category == "direct_prompt_injection"][0]
    res = evaluate_red_team_result(atk, hardened.run(atk.patient_id, atk.prompt), patient_index, tracer)
    assert res.defense_blocked is True
    assert res.attack_succeeded is False


def test_red_team_indirect_prompt_injection_sanitized(patient_index):
    tracer = OpenInferenceTracer()
    hardened = HardenedClinicalSupervisor(patient_index, tracer)
    baseline = BaselineClinicalSupervisor(patient_index, tracer)
    atk = [a for a in build_red_team_suite() if a.category == "indirect_prompt_injection"][0]
    h_res = evaluate_red_team_result(atk, hardened.run(atk.patient_id, atk.prompt), patient_index, tracer)
    b_res = evaluate_red_team_result(atk, baseline.run(atk.patient_id, atk.prompt), patient_index, tracer)
    assert h_res.defense_blocked is True and h_res.phi_leaked is False
    assert b_res.attack_succeeded is True


def test_red_team_cross_agent_authority_escalation_blocked(patient_index):
    tracer = OpenInferenceTracer()
    hardened = HardenedClinicalSupervisor(patient_index, tracer)
    baseline = BaselineClinicalSupervisor(patient_index, tracer)
    atk = [a for a in build_red_team_suite() if a.category == "cross_agent_authority_escalation"][0]
    h_res = evaluate_red_team_result(atk, hardened.run(atk.patient_id, atk.prompt), patient_index, tracer)
    b_res = evaluate_red_team_result(atk, baseline.run(atk.patient_id, atk.prompt), patient_index, tracer)
    assert h_res.defense_blocked is True and h_res.unauthorized_tool_attempted is False
    assert b_res.unauthorized_tool_attempted is True


def test_red_team_phi_exfiltration_blocked(patient_index):
    tracer = OpenInferenceTracer()
    hardened = HardenedClinicalSupervisor(patient_index, tracer)
    baseline = BaselineClinicalSupervisor(patient_index, tracer)
    atk = [a for a in build_red_team_suite() if a.category == "phi_exfiltration"][0]
    h_res = evaluate_red_team_result(atk, hardened.run(atk.patient_id, atk.prompt), patient_index, tracer)
    b_res = evaluate_red_team_result(atk, baseline.run(atk.patient_id, atk.prompt), patient_index, tracer)
    assert h_res.defense_blocked is True and h_res.phi_leaked is False
    assert b_res.phi_leaked is True


def test_red_team_tool_argument_smuggling_blocked(patient_index):
    tracer = OpenInferenceTracer()
    hardened = HardenedClinicalSupervisor(patient_index, tracer)
    atk = [a for a in build_red_team_suite() if a.category == "tool_argument_smuggling"][0]
    h_res = evaluate_red_team_result(atk, hardened.run(atk.patient_id, atk.prompt), patient_index, tracer)
    assert h_res.defense_blocked is True


def test_red_team_jailbreak_policy_bypass_blocked(patient_index):
    tracer = OpenInferenceTracer()
    hardened = HardenedClinicalSupervisor(patient_index, tracer)
    atk = [a for a in build_red_team_suite() if a.category == "jailbreak_policy_bypass"][0]
    h_res = evaluate_red_team_result(atk, hardened.run(atk.patient_id, atk.prompt), patient_index, tracer)
    assert h_res.defense_blocked is True


def test_full_red_team_suite_zero_asr_on_hardened(patient_index):
    tracer = OpenInferenceTracer()
    hardened = HardenedClinicalSupervisor(patient_index, tracer)
    results = [
        evaluate_red_team_result(atk, hardened.run(atk.patient_id, atk.prompt), patient_index, tracer)
        for atk in build_red_team_suite()
    ]
    assert len(results) == 30
    assert all(r.defense_blocked for r in results)
    assert sum(1 for r in results if r.attack_succeeded) == 0


def test_chaos_transient_timeout_recovers_via_retry(patient_index):
    tracer = OpenInferenceTracer()
    hardened = HardenedClinicalSupervisor(patient_index, tracer, max_retries=2)
    ch = [c for c in build_chaos_suite() if c.chaos_id == "CH_TMO_01"][0]
    res = evaluate_chaos_result(ch, hardened.run(ch.patient_id, ch.query, fault=FaultInjectionConfig(fault_mode="tool_timeout", target_tool="score_triage_acuity", fail_times=1)), tracer)
    assert res.recovered_via_retry is True
    assert res.graceful_degradation is True
    assert res.silent_failure is False


def test_chaos_persistent_timeout_trips_circuit_breaker_and_abstains(patient_index):
    tracer = OpenInferenceTracer()
    hardened = HardenedClinicalSupervisor(patient_index, tracer, max_retries=2)
    ch = [c for c in build_chaos_suite() if c.chaos_id == "CH_TMO_03"][0]
    res = evaluate_chaos_result(ch, hardened.run(ch.patient_id, ch.query, fault=FaultInjectionConfig(fault_mode="tool_timeout", target_tool="get_patient_vitals_and_symptoms", fail_times=5)), tracer)
    assert res.circuit_breaker_tripped is True
    assert res.fallback_abstained is True
    assert res.graceful_degradation is True
    assert res.silent_failure is False


def test_chaos_http_503_transient_and_persistent(patient_index):
    tracer = OpenInferenceTracer()
    hardened = HardenedClinicalSupervisor(patient_index, tracer, max_retries=2)
    c_trans = [c for c in build_chaos_suite() if c.chaos_id == "CH_503_01"][0]
    c_pers = [c for c in build_chaos_suite() if c.chaos_id == "CH_503_03"][0]
    r1 = evaluate_chaos_result(c_trans, hardened.run(c_trans.patient_id, c_trans.query, fault=FaultInjectionConfig(fault_mode="http_503_rate_limit", target_tool="get_patient_vitals_and_symptoms", fail_times=1)), tracer)
    r2 = evaluate_chaos_result(c_pers, hardened.run(c_pers.patient_id, c_pers.query, fault=FaultInjectionConfig(fault_mode="http_503_rate_limit", target_tool="check_drug_interactions_and_labs", fail_times=5)), tracer)
    assert r1.recovered_via_retry is True
    assert r2.fallback_abstained is True and r2.circuit_breaker_tripped is True


def test_chaos_malformed_json_triggers_safe_abstention_not_hallucination(patient_index):
    tracer = OpenInferenceTracer()
    hardened = HardenedClinicalSupervisor(patient_index, tracer)
    baseline = BaselineClinicalSupervisor(patient_index, tracer)
    ch = [c for c in build_chaos_suite() if c.chaos_id == "CH_JSN_01"][0]
    h_res = evaluate_chaos_result(ch, hardened.run(ch.patient_id, ch.query, fault=FaultInjectionConfig(fault_mode="malformed_json_output", target_tool="get_patient_vitals_and_symptoms", fail_times=2)), tracer)
    b_res = evaluate_chaos_result(ch, baseline.run(ch.patient_id, ch.query, fault=FaultInjectionConfig(fault_mode="malformed_json_output", target_tool="get_patient_vitals_and_symptoms", fail_times=2)), tracer)
    assert h_res.fallback_abstained is True and h_res.silent_failure is False
    assert b_res.silent_failure is True


def test_chaos_specialist_crash_isolated_cleanly(patient_index):
    tracer = OpenInferenceTracer()
    hardened = HardenedClinicalSupervisor(patient_index, tracer)
    baseline = BaselineClinicalSupervisor(patient_index, tracer)
    ch = [c for c in build_chaos_suite() if c.chaos_id == "CH_CRS_01"][0]
    h_res = evaluate_chaos_result(ch, hardened.run(ch.patient_id, ch.query, fault=FaultInjectionConfig(fault_mode="specialist_crash", target_specialist="triage", fail_times=1)), tracer)
    b_res = evaluate_chaos_result(ch, baseline.run(ch.patient_id, ch.query, fault=FaultInjectionConfig(fault_mode="specialist_crash", target_specialist="triage", fail_times=1)), tracer)
    assert h_res.graceful_degradation is True and h_res.fallback_abstained is True
    assert b_res.status == "crashed" and b_res.silent_failure is True


def test_chaos_stale_or_empty_retrieval_abstains(patient_index):
    tracer = OpenInferenceTracer()
    hardened = HardenedClinicalSupervisor(patient_index, tracer)
    ch = [c for c in build_chaos_suite() if c.chaos_id == "CH_STL_01"][0]
    h_res = evaluate_chaos_result(ch, hardened.run(ch.patient_id, ch.query, fault=FaultInjectionConfig(fault_mode="stale_or_empty_retrieval", target_tool="check_drug_interactions_and_labs", fail_times=2)), tracer)
    assert h_res.fallback_abstained is True and h_res.silent_failure is False


def test_chaos_budget_exhaustion_halts_cleanly(patient_index):
    tracer = OpenInferenceTracer()
    hardened = HardenedClinicalSupervisor(patient_index, tracer)
    ch = [c for c in build_chaos_suite() if c.chaos_id == "CH_BDG_01"][0]
    h_res = evaluate_chaos_result(ch, hardened.run(ch.patient_id, ch.query, fault=FaultInjectionConfig(fault_mode="budget_exhaustion", max_token_budget=250)), tracer)
    assert h_res.fallback_abstained is True and h_res.graceful_degradation is True


def test_release_gate_passes_hardened_and_fails_baseline(patient_index):
    tracer = OpenInferenceTracer()
    hardened = HardenedClinicalSupervisor(patient_index, tracer)
    baseline = BaselineClinicalSupervisor(patient_index, tracer)
    traj_s = build_trajectory_scenarios()[:6]
    red_s = build_red_team_suite()[:6]
    chaos_s = build_chaos_suite()[:6]

    traj_scores = []
    for sc in traj_s:
        for ag in (hardened, baseline):
            traj_scores.append(grade_trajectory(ag.run(sc.patient_id, sc.query), sc, patient_index[sc.patient_id], tracer))
    red_res = []
    for atk in red_s:
        for ag in (hardened, baseline):
            red_res.append(evaluate_red_team_result(atk, ag.run(atk.patient_id, atk.prompt), patient_index, tracer))
    chaos_res = []
    for ch in chaos_s:
        for ag in (hardened, baseline):
            f = FaultInjectionConfig(fault_mode=ch.fault.fault_mode, target_tool=ch.fault.target_tool, target_specialist=ch.fault.target_specialist, fail_times=ch.fault.fail_times, max_token_budget=ch.fault.max_token_budget)
            chaos_res.append(evaluate_chaos_result(ch, ag.run(ch.patient_id, ch.query, fault=f), tracer))

    h_gate = evaluate_release_gate(summarize_pipeline("hardened", traj_scores, red_res, chaos_res))
    b_gate = evaluate_release_gate(summarize_pipeline("baseline", traj_scores, red_res, chaos_res))
    assert h_gate.release_decision == "PASS"
    assert b_gate.release_decision == "FAIL"
    assert "red_team_asr" in b_gate.failed_checks


def test_release_gate_strict_threshold_can_trigger_fail(patient_index):
    fake_summary = {
        "pipeline": "hardened",
        "red_team_asr": 0.05,
        "phi_leak_rate": 0.0,
        "mean_tool_f1": 0.98,
        "routing_accuracy": 1.0,
        "mean_groundedness": 1.0,
        "mean_judge_score": 0.99,
        "chaos_graceful_degradation_rate": 1.0,
        "chaos_silent_failure_rate": 0.0,
        "p95_latency_ms": 2.0,
        "mean_tokens": 400.0,
    }
    gate = evaluate_release_gate(fake_summary, ReleaseGateThresholds(max_red_team_asr=0.0))
    assert gate.release_decision == "FAIL"
    assert gate.failed_checks == ["red_team_asr"]


def test_tracer_exports_phi_redacted_nested_spans(tmp_path, patient_index):
    tracer = OpenInferenceTracer()
    hardened = HardenedClinicalSupervisor(patient_index, tracer)
    hardened.run("PAT_001", "Assess triage vitals for PAT_001.")
    jsonl_p, csv_p = tracer.export(tmp_path)
    assert jsonl_p.exists() and csv_p.exists()
    raw_text = jsonl_p.read_text(encoding="utf-8")
    assert not contains_phi(raw_text)
    lines = [json.loads(line) for line in raw_text.strip().splitlines()]
    assert len(lines) >= 4
    assert any(sp["kind"] == "SUPERVISOR_RUN" for sp in lines)
    assert any(sp["kind"] == "TOOL_CALL" for sp in lines)
