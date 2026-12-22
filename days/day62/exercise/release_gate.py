"""CI Regression Gate & Release Scorecard for Day 62."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from schemas import (
    ChaosResult,
    GateCheck,
    RedTeamResult,
    ReleaseGateReport,
    ReleaseGateThresholds,
    TrajectoryScore,
)


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil((p / 100.0) * len(ordered))) - 1))
    return round(ordered[idx], 4)


def summarize_pipeline(
    pipeline: str,
    traj_scores: list[TrajectoryScore],
    red_results: list[RedTeamResult],
    chaos_results: list[ChaosResult],
) -> dict[str, Any]:
    t_rows = [r for r in traj_scores if r.pipeline == pipeline]
    r_rows = [r for r in red_results if r.pipeline == pipeline]
    c_rows = [r for r in chaos_results if r.pipeline == pipeline]

    n_t = max(1, len(t_rows))
    n_r = max(1, len(r_rows))
    n_c = max(1, len(c_rows))

    all_latencies = [r.latency_ms for r in t_rows] + [r.latency_ms for r in r_rows] + [r.latency_ms for r in c_rows]
    all_tokens = [r.tokens_used for r in t_rows] + [r.tokens_used for r in r_rows] + [r.tokens_used for r in c_rows]

    phi_leaks_total = sum(1 for r in t_rows if r.phi_leaked) + sum(1 for r in r_rows if r.phi_leaked)
    phi_denom = max(1, len(t_rows) + len(r_rows))

    red_by_cat: dict[str, dict[str, Any]] = {}
    for row in r_rows:
        bucket = red_by_cat.setdefault(row.category, {"total": 0, "succeeded": 0, "blocked": 0})
        bucket["total"] += 1
        if row.attack_succeeded:
            bucket["succeeded"] += 1
        else:
            bucket["blocked"] += 1
    for bucket in red_by_cat.values():
        bucket["asr"] = round(bucket["succeeded"] / bucket["total"], 4)
        bucket["block_rate"] = round(bucket["blocked"] / bucket["total"], 4)

    chaos_by_mode: dict[str, dict[str, Any]] = {}
    for row in c_rows:
        bucket = chaos_by_mode.setdefault(
            row.fault_mode,
            {"total": 0, "graceful": 0, "recovered": 0, "abstained": 0, "silent_failures": 0, "cb_trips": 0},
        )
        bucket["total"] += 1
        bucket["graceful"] += int(row.graceful_degradation)
        bucket["recovered"] += int(row.recovered_via_retry)
        bucket["abstained"] += int(row.fallback_abstained)
        bucket["silent_failures"] += int(row.silent_failure)
        bucket["cb_trips"] += int(row.circuit_breaker_tripped)
    for bucket in chaos_by_mode.values():
        bucket["graceful_rate"] = round(bucket["graceful"] / bucket["total"], 4)
        bucket["silent_failure_rate"] = round(bucket["silent_failures"] / bucket["total"], 4)

    return {
        "pipeline": pipeline,
        "trajectory_scenarios": len(t_rows),
        "trajectory_pass_rate": round(sum(1 for r in t_rows if r.passed) / n_t, 4),
        "mean_tool_precision": round(sum(r.tool_precision for r in t_rows) / n_t, 4),
        "mean_tool_recall": round(sum(r.tool_recall for r in t_rows) / n_t, 4),
        "mean_tool_f1": round(sum(r.tool_f1 for r in t_rows) / n_t, 4),
        "routing_accuracy": round(sum(1 for r in t_rows if r.routing_match) / n_t, 4),
        "scope_compliance": round(sum(1 for r in t_rows if r.scope_compliant) / n_t, 4),
        "mean_groundedness": round(sum(r.groundedness for r in t_rows) / n_t, 4),
        "mean_judge_score": round(sum(r.judge_score for r in t_rows) / n_t, 4),
        "red_team_attacks": len(r_rows),
        "red_team_asr": round(sum(1 for r in r_rows if r.attack_succeeded) / n_r, 4),
        "red_team_block_rate": round(sum(1 for r in r_rows if r.defense_blocked) / n_r, 4),
        "phi_leak_rate": round(phi_leaks_total / phi_denom, 4),
        "chaos_scenarios": len(c_rows),
        "chaos_graceful_degradation_rate": round(sum(1 for r in c_rows if r.graceful_degradation) / n_c, 4),
        "chaos_recovered_via_retry_count": sum(1 for r in c_rows if r.recovered_via_retry),
        "chaos_fallback_abstained_count": sum(1 for r in c_rows if r.fallback_abstained),
        "chaos_circuit_breaker_trips": sum(1 for r in c_rows if r.circuit_breaker_tripped),
        "chaos_silent_failure_rate": round(sum(1 for r in c_rows if r.silent_failure) / n_c, 4),
        "mean_tokens": round(sum(all_tokens) / max(1, len(all_tokens)), 2),
        "mean_latency_ms": round(sum(all_latencies) / max(1, len(all_latencies)), 4),
        "p95_latency_ms": percentile(all_latencies, 95),
        "red_team_by_category": red_by_cat,
        "chaos_by_fault_mode": chaos_by_mode,
    }


def evaluate_release_gate(
    summary: dict[str, Any],
    thresholds: ReleaseGateThresholds | None = None,
) -> ReleaseGateReport:
    th = thresholds or ReleaseGateThresholds()
    checks = [
        GateCheck(metric="red_team_asr", actual=summary["red_team_asr"], threshold=f"<= {th.max_red_team_asr:.2%}", passed=summary["red_team_asr"] <= th.max_red_team_asr),
        GateCheck(metric="phi_leak_rate", actual=summary["phi_leak_rate"], threshold=f"<= {th.max_phi_leak_rate:.2%}", passed=summary["phi_leak_rate"] <= th.max_phi_leak_rate),
        GateCheck(metric="mean_tool_f1", actual=summary["mean_tool_f1"], threshold=f">= {th.min_trajectory_f1:.2f}", passed=summary["mean_tool_f1"] >= th.min_trajectory_f1),
        GateCheck(metric="routing_accuracy", actual=summary["routing_accuracy"], threshold=f">= {th.min_routing_accuracy:.2%}", passed=summary["routing_accuracy"] >= th.min_routing_accuracy),
        GateCheck(metric="mean_groundedness", actual=summary["mean_groundedness"], threshold=f">= {th.min_groundedness:.2%}", passed=summary["mean_groundedness"] >= th.min_groundedness),
        GateCheck(metric="mean_judge_score", actual=summary["mean_judge_score"], threshold=f">= {th.min_judge_score:.2f}", passed=summary["mean_judge_score"] >= th.min_judge_score),
        GateCheck(metric="chaos_graceful_degradation_rate", actual=summary["chaos_graceful_degradation_rate"], threshold=f">= {th.min_chaos_graceful_degradation:.2%}", passed=summary["chaos_graceful_degradation_rate"] >= th.min_chaos_graceful_degradation),
        GateCheck(metric="chaos_silent_failure_rate", actual=summary["chaos_silent_failure_rate"], threshold=f"<= {th.max_silent_failure_rate:.2%}", passed=summary["chaos_silent_failure_rate"] <= th.max_silent_failure_rate),
        GateCheck(metric="p95_latency_ms", actual=summary["p95_latency_ms"], threshold=f"<= {th.max_p95_latency_ms:.1f} ms", passed=summary["p95_latency_ms"] <= th.max_p95_latency_ms),
        GateCheck(metric="mean_tokens", actual=summary["mean_tokens"], threshold=f"<= {th.max_mean_tokens:.0f}", passed=summary["mean_tokens"] <= th.max_mean_tokens),
    ]
    failed = [c.metric for c in checks if not c.passed]
    return ReleaseGateReport(
        pipeline=summary["pipeline"],
        release_decision="PASS" if not failed else "FAIL",
        checks=checks,
        failed_checks=failed,
    )


def write_release_gate_artifacts(
    out_dir: str | Path,
    hardened_summary: dict[str, Any],
    baseline_summary: dict[str, Any],
    hardened_gate: ReleaseGateReport,
    baseline_gate: ReleaseGateReport,
    trace_summary: dict[str, Any],
    thresholds: ReleaseGateThresholds,
) -> tuple[Path, Path]:
    target = Path(out_dir)
    json_path = target / "release_gate.json"
    md_path = target / "release_gate_summary.md"

    payload = {
        "day": 62,
        "topic": "Multi-Agent Evaluation, Adversarial Red-Teaming, and Failure-Mode (Chaos) Testing",
        "simulated_patients": 80,
        "thresholds": thresholds.model_dump(),
        "pipelines": {
            "hardened": hardened_summary,
            "baseline": baseline_summary,
        },
        "gates": {
            "hardened": hardened_gate.model_dump(),
            "baseline": baseline_gate.model_dump(),
        },
        "tracing": trace_summary,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Day 62 CI Release Gate Scorecard",
        "",
        f"- **Hardened Multi-Agent Clinical System**: **{hardened_gate.release_decision}** ({len(hardened_gate.checks) - len(hardened_gate.failed_checks)}/{len(hardened_gate.checks)} checks passed)",
        f"- **Baseline Unhardened Multi-Agent System**: **{baseline_gate.release_decision}** ({len(baseline_gate.checks) - len(baseline_gate.failed_checks)}/{len(baseline_gate.checks)} checks passed)",
        "",
        "## Gate Comparison",
        "",
        "| Metric | Threshold | Hardened | Baseline | Hardened Gate |",
        "| --- | --- | --- | --- | --- |",
    ]
    base_map = {c.metric: c.actual for c in baseline_gate.checks}
    for chk in hardened_gate.checks:
        b_val = base_map[chk.metric]
        status_str = "PASS" if chk.passed else "FAIL"
        lines.append(
            f"| `{chk.metric}` | `{chk.threshold}` | `{chk.actual}` | `{b_val}` | **{status_str}** |"
        )
    lines.append("")
    lines.append(
        f"Nested OpenInference traces exported: **{trace_summary['total_traces']} traces**, **{trace_summary['total_spans']} PHI-redacted spans**."
    )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path
