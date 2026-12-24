"""Day 64: deterministic canary rollout controller and simulator.

Simulates production traffic to the containerized clinical agent API while a
candidate version is rolled out in stages (5% -> 25% -> 50% -> 100%). After each
stage the controller evaluates the canary's own requests against rollback gates:

  - canary error rate            <= 1.0%
  - canary p95 latency           <= 150 ms
  - canary readiness probe pass  >= 99.0%
  - canary PHI leaks in logs     == 0

If any gate fails, traffic is shifted back to the stable version (auto-rollback).
Traffic assignment, latency, errors, probe results, and PHI leaks are produced by
a seeded pseudo-random generator, so every run gives identical results.
Simulated healthcare traffic only (PAT_001..PAT_080), zero real PHI.
"""
from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

STAGES = [5, 25, 50, 100]
REQUESTS_PER_STAGE = 500
PROBES_PER_STAGE = 20
SEED = 64

GATES = {
    "error_rate_max": 0.01,
    "p95_latency_ms_max": 150.0,
    "readiness_pass_rate_min": 0.99,
    "phi_leaks_max": 0,
}

VERSIONS = {
    # name: (mean latency ms, sd, error probability, readiness success prob, log-PHI-leak prob)
    "v2.0-stable": dict(lat_mean=62.0, lat_sd=11.0, err=0.004, ready=1.0, phi=0.0),
    "v2.1-healthy": dict(lat_mean=55.0, lat_sd=9.0, err=0.003, ready=1.0, phi=0.0),
    "v2.2-buggy": dict(lat_mean=150.0, lat_sd=55.0, err=0.12, ready=0.70, phi=0.04),
}


@dataclass
class Request:
    scenario: str
    stage_index: int
    stage_weight: int
    seq: int
    version: str
    is_canary: bool
    latency_ms: float
    error: bool
    phi_leak: bool


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * pct
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] + (s[c] - s[f]) * (k - f)


def _draw(rng: random.Random, version: str) -> tuple[float, bool, bool]:
    p = VERSIONS[version]
    lat = max(5.0, rng.gauss(p["lat_mean"], p["lat_sd"]))
    err = rng.random() < p["err"]
    if err:
        lat += 120.0  # failing requests also time out slowly
    phi = rng.random() < p["phi"]
    return round(lat, 3), err, phi


def _readiness(rng: random.Random, version: str) -> tuple[int, int]:
    p = VERSIONS[version]["ready"]
    ok = sum(1 for _ in range(PROBES_PER_STAGE) if rng.random() < p)
    return ok, PROBES_PER_STAGE


def evaluate_gates(canary: list[Request], ready_ok: int, ready_total: int) -> dict:
    n = len(canary)
    err_rate = sum(r.error for r in canary) / n if n else 0.0
    p95 = percentile([r.latency_ms for r in canary], 0.95)
    ready_rate = ready_ok / ready_total if ready_total else 1.0
    leaks = sum(r.phi_leak for r in canary)
    checks = {
        "error_rate": err_rate <= GATES["error_rate_max"],
        "p95_latency": p95 <= GATES["p95_latency_ms_max"],
        "readiness_pass_rate": ready_rate >= GATES["readiness_pass_rate_min"],
        "phi_leaks": leaks <= GATES["phi_leaks_max"],
    }
    return {
        "canary_requests": n,
        "canary_errors": sum(r.error for r in canary),
        "canary_error_rate": round(err_rate, 4),
        "canary_p95_ms": round(p95, 3),
        "readiness_ok": ready_ok,
        "readiness_total": ready_total,
        "readiness_pass_rate": round(ready_rate, 4),
        "canary_phi_leaks": leaks,
        "checks": checks,
        "passed": all(checks.values()),
        "failed_gates": [k for k, v in checks.items() if not v],
    }


def simulate(scenario: str, candidate: str, strategy: str, seed: int = SEED) -> dict:
    """strategy: 'canary' (staged with gates) or 'direct' (switch 100% at once, no gates)."""
    rng = random.Random(seed)
    stable = "v2.0-stable"
    requests: list[Request] = []
    stages: list[dict] = []
    rolled_back = False
    promoted_full = False
    seq = 0

    if strategy == "direct":
        plan = [(i, 100) for i in range(1, len(STAGES) + 1)]  # same observation window, all on candidate
    else:
        plan = list(enumerate(STAGES, start=1))

    for idx, weight in plan:
        stage_reqs: list[Request] = []
        # Deterministic weighted routing: exactly 'weight' percent of the stage goes to the candidate.
        slots = [True] * (REQUESTS_PER_STAGE * weight // 100) + [False] * (REQUESTS_PER_STAGE - REQUESTS_PER_STAGE * weight // 100)
        rng.shuffle(slots)
        for to_canary in slots:
            seq += 1
            version = candidate if to_canary else stable
            lat, err, phi = _draw(rng, version)
            r = Request(scenario, idx, weight, seq, version, to_canary, lat, err, phi)
            stage_reqs.append(r)
        requests.extend(stage_reqs)
        canary = [r for r in stage_reqs if r.is_canary]
        if strategy == "canary":
            rok, rtot = _readiness(rng, candidate)
            ev = evaluate_gates(canary, rok, rtot)
        else:
            # Naive direct deploy: no readiness gating and no evaluation before 100% cutover.
            ev = evaluate_gates(canary, 0, 0)
            ev["readiness_pass_rate"] = None
        decision = "observe"
        if strategy == "canary":
            if not ev["passed"]:
                decision = "rollback"
                rolled_back = True
            elif weight == 100:
                decision = "promote_100"
                promoted_full = True
            else:
                decision = "promote_next"
        else:
            decision = "direct_100"
        stages.append({"scenario": scenario, "stage_index": idx, "canary_weight_pct": weight,
                       "decision": decision, **{k: v for k, v in ev.items() if k != "checks"},
                       "checks": ev["checks"]})
        if rolled_back:
            break

    # After an auto-rollback, the remaining planned stages run on the stable version only.
    if rolled_back:
        for idx in range(len(stages) + 1, len(STAGES) + 1):
            for _ in range(REQUESTS_PER_STAGE):
                seq += 1
                lat, err, phi = _draw(rng, stable)
                requests.append(Request(scenario, idx, 0, seq, stable, False, lat, err, phi))
            stages.append({"scenario": scenario, "stage_index": idx, "canary_weight_pct": 0,
                           "decision": "stable_after_rollback", "canary_requests": 0, "canary_errors": 0,
                           "canary_error_rate": None, "canary_p95_ms": None, "readiness_ok": None,
                           "readiness_total": None, "readiness_pass_rate": None, "canary_phi_leaks": 0,
                           "checks": {}, "passed": None, "failed_gates": []})

    total = len(requests)
    exposed = [r for r in requests if r.version == candidate]
    buggy = candidate == "v2.2-buggy"
    blast = exposed if buggy else []
    errors = sum(r.error for r in requests)
    phi_leaks = sum(r.phi_leak for r in requests)
    final_state = "rolled_back_to_v2.0" if rolled_back else ("serving_100pct_" + candidate)
    gate_ok = (promoted_full and not buggy) or (rolled_back and buggy)
    safe_release = promoted_full or rolled_back  # the pipeline only accepts a healthy 100% or a completed rollback
    summary = {
        "scenario": scenario,
        "strategy": strategy,
        "candidate": candidate,
        "total_requests": total,
        "stages_evaluated": sum(1 for s in stages if s["decision"] in ("rollback", "promote_next", "promote_100", "direct_100")),
        "canary_requests_total": len(exposed),
        "blast_radius_requests": len(blast),
        "blast_radius_pct": round(100.0 * len(blast) / total, 2),
        "blast_failed_requests": sum(r.error for r in blast),
        "total_errors": errors,
        "overall_error_rate": round(errors / total, 4),
        "overall_p95_ms": round(percentile([r.latency_ms for r in requests], 0.95), 3),
        "candidate_p95_ms": round(percentile([r.latency_ms for r in exposed], 0.95), 3) if exposed else None,
        "phi_leaks": phi_leaks,
        "final_state": final_state,
        "rollback_stage_weight_pct": next((s["canary_weight_pct"] for s in stages if s["decision"] == "rollback"), None),
        "release_gate": "PASS" if gate_ok else "FAIL",
        "safe_release_accepted": safe_release,
        "final_traffic_on_buggy_pct": 100 if (buggy and not rolled_back) else 0,
        "release_gate_reason": _reason(strategy, buggy, rolled_back, promoted_full),
    }
    return {"summary": summary, "stages": stages, "requests": requests}


def _reason(strategy, buggy, rolled_back, promoted_full):
    if strategy == "direct" and buggy:
        return "degraded release served 100% of traffic with no gate; rollback only after manual detection"
    if rolled_back and buggy:
        return "degraded candidate detected at first canary stage and auto-rolled back"
    if promoted_full and not buggy:
        return "healthy candidate passed every stage gate and was promoted to 100%"
    return "unexpected outcome"


SCENARIOS = [
    ("A_hardened_canary_healthy_v2.1", "v2.1-healthy", "canary"),
    ("B_hardened_canary_buggy_v2.2", "v2.2-buggy", "canary"),
    ("C_naive_direct_100_buggy_v2.2", "v2.2-buggy", "direct"),
]


def run_all() -> list[dict]:
    return [simulate(*s) for s in SCENARIOS]


if __name__ == "__main__":
    for res in run_all():
        print(json.dumps(res["summary"], indent=2))
