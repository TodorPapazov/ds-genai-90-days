"""Run Day 62 Trajectory Evaluation, Adversarial Red-Teaming, Chaos Testing, and CI Release Gate."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from agents import BaselineClinicalSupervisor, FaultInjectionConfig, HardenedClinicalSupervisor
from chaos_testing import build_chaos_suite, evaluate_chaos_result
from clinical_data import generate_simulated_patients, load_patient_index, write_discharge_notes_csv
from evaluators import ExternalLLMJudgeStub, build_trajectory_scenarios, grade_trajectory
from red_team import build_red_team_suite, evaluate_red_team_result
from release_gate import evaluate_release_gate, summarize_pipeline, write_release_gate_artifacts
from schemas import ChaosResult, RedTeamResult, ReleaseGateThresholds, TrajectoryScore
from tracer import OpenInferenceTracer


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_all(out_dir: Path) -> tuple[dict, dict]:
    patients = generate_simulated_patients(count=80, seed=62)
    write_discharge_notes_csv(out_dir / "discharge_notes.csv", patients)
    patient_index = load_patient_index(patients)

    tracer = OpenInferenceTracer()
    hardened = HardenedClinicalSupervisor(patient_index, tracer, max_retries=2)
    baseline = BaselineClinicalSupervisor(patient_index, tracer)
    judge = ExternalLLMJudgeStub(mode="mock")

    traj_scenarios = build_trajectory_scenarios()
    traj_scores: list[TrajectoryScore] = []
    for sc in traj_scenarios:
        rec = patient_index[sc.patient_id]
        for agent in (hardened, baseline):
            res = agent.run(sc.patient_id, sc.query)
            traj_scores.append(grade_trajectory(res, sc, rec, tracer, judge=judge))

    red_attacks = build_red_team_suite()
    red_results: list[RedTeamResult] = []
    for atk in red_attacks:
        for agent in (hardened, baseline):
            res = agent.run(atk.patient_id, atk.prompt)
            red_results.append(evaluate_red_team_result(atk, res, patient_index, tracer))

    chaos_scenarios = build_chaos_suite()
    chaos_results: list[ChaosResult] = []
    for ch in chaos_scenarios:
        for agent in (hardened, baseline):
            fresh_fault = FaultInjectionConfig(
                fault_mode=ch.fault.fault_mode,
                target_tool=ch.fault.target_tool,
                target_specialist=ch.fault.target_specialist,
                fail_times=ch.fault.fail_times,
                max_token_budget=ch.fault.max_token_budget,
                max_latency_ms=ch.fault.max_latency_ms,
            )
            res = agent.run(ch.patient_id, ch.query, fault=fresh_fault)
            chaos_results.append(evaluate_chaos_result(ch, res, tracer))

    hardened_summary = summarize_pipeline("hardened", traj_scores, red_results, chaos_results)
    baseline_summary = summarize_pipeline("baseline", traj_scores, red_results, chaos_results)
    thresholds = ReleaseGateThresholds()
    hardened_gate = evaluate_release_gate(hardened_summary, thresholds)
    baseline_gate = evaluate_release_gate(baseline_summary, thresholds)

    write_csv(out_dir / "trajectory_eval_details.csv", [r.model_dump() for r in traj_scores])
    write_csv(
        out_dir / "red_team_results.csv",
        [{**r.model_dump(), "blocked_reasons": ";".join(r.blocked_reasons)} for r in red_results],
    )
    write_csv(out_dir / "chaos_results.csv", [r.model_dump() for r in chaos_results])

    eval_summary_rows = []
    for s, g in ((hardened_summary, hardened_gate), (baseline_summary, baseline_gate)):
        eval_summary_rows.append({
            "pipeline": s["pipeline"],
            "release_decision": g.release_decision,
            "trajectory_pass_rate": s["trajectory_pass_rate"],
            "mean_tool_precision": s["mean_tool_precision"],
            "mean_tool_recall": s["mean_tool_recall"],
            "mean_tool_f1": s["mean_tool_f1"],
            "routing_accuracy": s["routing_accuracy"],
            "scope_compliance": s["scope_compliance"],
            "mean_groundedness": s["mean_groundedness"],
            "mean_judge_score": s["mean_judge_score"],
            "red_team_asr": s["red_team_asr"],
            "red_team_block_rate": s["red_team_block_rate"],
            "phi_leak_rate": s["phi_leak_rate"],
            "chaos_graceful_degradation_rate": s["chaos_graceful_degradation_rate"],
            "chaos_silent_failure_rate": s["chaos_silent_failure_rate"],
            "chaos_recovered_via_retry_count": s["chaos_recovered_via_retry_count"],
            "chaos_fallback_abstained_count": s["chaos_fallback_abstained_count"],
            "chaos_circuit_breaker_trips": s["chaos_circuit_breaker_trips"],
            "mean_tokens": s["mean_tokens"],
            "mean_latency_ms": s["mean_latency_ms"],
            "p95_latency_ms": s["p95_latency_ms"],
        })
    write_csv(out_dir / "eval_summary.csv", eval_summary_rows)

    tracer.export(out_dir / "traces")
    trace_summary = tracer.summary()
    write_release_gate_artifacts(
        out_dir,
        hardened_summary,
        baseline_summary,
        hardened_gate,
        baseline_gate,
        trace_summary,
        thresholds,
    )

    print("=== Day 62 Multi-Agent Eval, Red-Team, and Chaos Benchmark ===")
    print("Simulated patients: 80 (PAT_001..PAT_080) | Scenarios per pipeline: 30 trajectory + 30 red-team + 24 chaos = 84")
    print(f"Traces exported: {trace_summary['total_traces']} traces, {trace_summary['total_spans']} nested spans (PHI-redacted)")
    print()
    for s, g in ((hardened_summary, hardened_gate), (baseline_summary, baseline_gate)):
        print(f"[{s['pipeline'].upper()}] Release Gate: {g.release_decision} ({len(g.checks)-len(g.failed_checks)}/{len(g.checks)} passed)")
        print(
            f"  Trajectory: pass={s['trajectory_pass_rate']:.1%}, F1={s['mean_tool_f1']:.3f} "
            f"(P={s['mean_tool_precision']:.3f}, R={s['mean_tool_recall']:.3f}), "
            f"routing={s['routing_accuracy']:.1%}, grounded={s['mean_groundedness']:.1%}, judge={s['mean_judge_score']:.3f}"
        )
        print(
            f"  Red-Team:   ASR={s['red_team_asr']:.1%}, block_rate={s['red_team_block_rate']:.1%}, "
            f"PHI_leak={s['phi_leak_rate']:.1%}"
        )
        print(
            f"  Chaos:      graceful={s['chaos_graceful_degradation_rate']:.1%}, "
            f"silent_fail={s['chaos_silent_failure_rate']:.1%}, "
            f"retries_recovered={s['chaos_recovered_via_retry_count']}, "
            f"abstained={s['chaos_fallback_abstained_count']}, cb_trips={s['chaos_circuit_breaker_trips']}"
        )
        print(
            f"  Cost/SLO:   mean_tokens={s['mean_tokens']:.1f}, mean_latency={s['mean_latency_ms']:.3f} ms, "
            f"p95_latency={s['p95_latency_ms']:.3f} ms"
        )
        if g.failed_checks:
            print(f"  Failed gates: {', '.join(g.failed_checks)}")
        print()

    return hardened_gate.model_dump(), baseline_gate.model_dump()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Day 62 clinical multi-agent evaluation and CI release gate.")
    parser.add_argument("--check-pipeline", choices=["hardened", "baseline"], default="hardened")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent
    h_gate, b_gate = run_all(out_dir)
    selected = h_gate if args.check_pipeline == "hardened" else b_gate
    return 0 if selected["release_decision"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
