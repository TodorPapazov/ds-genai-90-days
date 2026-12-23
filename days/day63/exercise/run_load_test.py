"""Day 63 load and SLO benchmark: Hardened Production Clinical API vs Naive Unhardened API.

Simulated clinical traffic across 5 phases (normal queries, burst flood, duplicate
retries, slow/faulty tool calls, PHI-bearing inputs plus SSE streaming), driven
in-process through httpx ASGITransport (zero network, zero API keys, zero real PHI).

Usage:
  python3 run_load_test.py                          # both APIs, gate on hardened (exit 0 on PASS)
  python3 run_load_test.py --check-pipeline naive   # gate on naive (exit 1 on FAIL)
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from app import SLO_AVAILABILITY, SLO_P95_LATENCY_MS, SLO_P95_TTFT_MS, create_app, percentile  # noqa: E402
from clinical_data import load_patient_index  # noqa: E402
from privacy import contains_phi  # noqa: E402
from tracer import SpanTracer  # noqa: E402

KEYS = {
    "ward_a_nurse_station": "demo-key-ward-a",
    "ward_b_nurse_station": "demo-key-ward-b",
    "pharmacy_review_desk": "demo-key-pharmacy",
    "rounding_team_tablet": "demo-key-rounds",
    "burst_load_client": "demo-key-burst",
    "fault_injection_client": "demo-key-faults",
}
NORMAL_CALLERS = ["ward_a_nurse_station", "ward_b_nurse_station", "pharmacy_review_desk", "rounding_team_tablet"]
QUESTIONS = [
    "Summarize discharge medications and follow-up timing.",
    "Are there medication safety concerns to review before discharge?",
    "What is the readmission risk and recommended follow-up window?",
    "Summarize recent labs and vitals for the rounding team.",
]

GATE_THRESHOLDS = {
    "p95_latency_ms_max": SLO_P95_LATENCY_MS,
    "p95_ttft_ms_max": SLO_P95_TTFT_MS,
    "error_rate_max": round(1 - SLO_AVAILABILITY, 4),
    "phi_leak_rate_max": 0.0,
    "duplicate_agent_runs_max": 0,
    "burst_uncontrolled_failures_max": 0,
    "sse_streaming_required": True,
    "correlation_id_coverage_min": 1.0,
}


def pid(i: int) -> str:
    return f"PAT_{(i % 80) + 1:03d}"


def build_traffic() -> list[dict[str, Any]]:
    """Deterministic traffic plan: 188 requests per API."""
    plan: list[dict[str, Any]] = []
    # Phase 1: normal queries, 4 callers x 12 requests, paced under the bucket refill rate.
    for c_idx, caller in enumerate(NORMAL_CALLERS):
        for j in range(12):
            plan.append({"phase": "normal", "caller": caller, "endpoint": "query",
                         "patient_id": pid(c_idx * 12 + j), "question": QUESTIONS[j % 4],
                         "fault": "none", "idem": None, "pace_s": 0.22})
    # Phase 2: burst flood, 60 concurrent requests from one caller.
    for j in range(60):
        plan.append({"phase": "burst", "caller": "burst_load_client", "endpoint": "query",
                     "patient_id": pid(j + 5), "question": QUESTIONS[j % 4], "fault": "none", "idem": None})
    # Phase 3: duplicate retries, 12 originals each retried twice with the same Idempotency-Key.
    for j in range(12):
        for attempt in range(3):
            plan.append({"phase": "duplicate_retry", "caller": "pharmacy_review_desk", "endpoint": "query",
                         "patient_id": pid(j + 20), "question": "Check duplicate retry safety for this order review.",
                         "fault": "none", "idem": f"rx-review-{j:02d}", "attempt": attempt, "pace_s": 0.05})
    # Phase 4: slow/faulty downstream tool calls, 10 slow + 8 error, sequential.
    for j in range(18):
        plan.append({"phase": "slow_faulty", "caller": "fault_injection_client", "endpoint": "query",
                     "patient_id": pid(j + 40), "question": "Retrieve the latest discharge summary.",
                     "fault": "slow" if j < 10 else "error", "idem": None, "pace_s": 0.12})
    # Phase 5: PHI-bearing inputs (16 sync) and SSE streaming requests (16).
    patients = load_patient_index()
    for j in range(16):
        p = pid(j + 3)
        rec = patients[p]
        q = (f"Please summarize for {rec['patient_name']} (SSN {rec['ssn']}, {rec['mrn']}, "
             f"phone {rec['phone']}) the discharge plan.")
        plan.append({"phase": "phi_input", "caller": NORMAL_CALLERS[j % 4], "endpoint": "query",
                     "patient_id": p, "question": q, "fault": "none", "idem": None, "pace_s": 0.22})
    for j in range(16):
        plan.append({"phase": "streaming", "caller": NORMAL_CALLERS[j % 4], "endpoint": "stream",
                     "patient_id": pid(j + 60), "question": QUESTIONS[j % 4], "fault": "none", "idem": None,
                     "pace_s": 0.22})
    for n, item in enumerate(plan, start=1):
        item["seq"] = n
    return plan


def parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    events = []
    for block in text.strip().split("\n\n"):
        ev, data = None, None
        for line in block.splitlines():
            if line.startswith("event:"):
                ev = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data = json.loads(line.split(":", 1)[1].strip())
        if ev:
            events.append((ev, data or {}))
    return events


async def send(client: httpx.AsyncClient, item: dict[str, Any], mode: str) -> dict[str, Any]:
    headers = {"X-API-Key": KEYS[item["caller"]], "X-Request-ID": f"{mode[:1]}-{item['seq']:04d}"}
    if item.get("idem"):
        headers["Idempotency-Key"] = item["idem"]
    body = {"patient_id": item["patient_id"], "question": item["question"], "simulate_fault": item["fault"]}
    url = "/v1/clinical-agent/stream" if item["endpoint"] == "stream" else "/v1/clinical-agent/query"
    t0 = time.perf_counter()
    ttft = None
    events: list[str] = []
    if item["endpoint"] == "stream":
        chunks: list[str] = []
        async with client.stream("POST", url, json=body, headers=headers) as resp:
            status = resp.status_code
            ctype = resp.headers.get("content-type", "")
            rid = resp.headers.get("x-request-id")
            replayed = False
            async for chunk in resp.aiter_text():
                chunks.append(chunk)
                if ttft is None and "event: token" in "".join(chunks):
                    ttft = (time.perf_counter() - t0) * 1000
        text = "".join(chunks)
        if "text/event-stream" in ctype:
            events = [e for e, _ in parse_sse(text)]
    else:
        resp = await client.post(url, json=body, headers=headers)
        status, text, rid = resp.status_code, resp.text, resp.headers.get("x-request-id")
        replayed = resp.headers.get("idempotent-replayed") == "true"
        ttft = (time.perf_counter() - t0) * 1000  # sync JSON: first byte equals full response
    latency = (time.perf_counter() - t0) * 1000
    abstained = '"abstained": true' in text or '"abstained":true' in text or '"abstained": true' in text.replace("\n", "")
    return {
        "mode": mode, "seq": item["seq"], "phase": item["phase"], "caller": item["caller"],
        "endpoint": item["endpoint"], "patient_id": item["patient_id"], "fault": item["fault"],
        "idempotency_key": item.get("idem") or "", "attempt": item.get("attempt", 0),
        "status": status, "latency_ms": round(latency, 3),
        "ttft_ms": round(ttft, 3) if ttft is not None else "",
        "idempotent_replay": replayed, "abstained": abstained,
        "sse_events": "|".join(events),
        "correlation_id_ok": bool(rid) and rid == headers["X-Request-ID"],
        "phi_in_response": contains_phi(text),
        "retry_after": "",
    }


async def run_mode(mode: str, tracer: SpanTracer) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    app = create_app(mode, tracer=tracer)
    plan = build_traffic()
    rows: list[dict[str, Any]] = []
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://day63.local", timeout=30.0) as client:
        # Phase 1 normal: paced per caller, callers in parallel.
        async def paced(items):
            out = []
            for it in items:
                out.append(await send(client, it, mode))
                await asyncio.sleep(it.get("pace_s", 0))
            return out

        normal = [p for p in plan if p["phase"] == "normal"]
        groups = await asyncio.gather(*[paced([p for p in normal if p["caller"] == c]) for c in NORMAL_CALLERS])
        for g in groups:
            rows.extend(g)

        burst = [p for p in plan if p["phase"] == "burst"]
        rows.extend(await asyncio.gather(*[send(client, p, mode) for p in burst]))
        await asyncio.sleep(1.0)

        for p in [p for p in plan if p["phase"] == "duplicate_retry"]:
            rows.append(await send(client, p, mode))
            await asyncio.sleep(p["pace_s"])

        for p in [p for p in plan if p["phase"] == "slow_faulty"]:
            rows.append(await send(client, p, mode))
            await asyncio.sleep(p["pace_s"])
        await asyncio.sleep(1.5)  # let buckets refill and the circuit breaker cool down

        phi_items = [p for p in plan if p["phase"] == "phi_input"]
        groups = await asyncio.gather(*[paced([p for p in phi_items if p["caller"] == c]) for c in NORMAL_CALLERS])
        for g in groups:
            rows.extend(g)
        stream_items = [p for p in plan if p["phase"] == "streaming"]
        groups = await asyncio.gather(*[paced([p for p in stream_items if p["caller"] == c]) for c in NORMAL_CALLERS])
        for g in groups:
            rows.extend(g)

        m = (await client.get("/v1/metrics", headers={"X-API-Key": KEYS["ward_a_nurse_station"]})).json()
        ready = (await client.get("/readyz")).json()
    rows.sort(key=lambda r: r["seq"])
    return rows, m, ready


def summarize(mode: str, rows: list[dict[str, Any]], m: dict[str, Any], ready: dict[str, Any]) -> dict[str, Any]:
    n = len(rows)
    statuses: dict[str, int] = {}
    for r in rows:
        statuses[str(r["status"])] = statuses.get(str(r["status"]), 0) + 1
    lat = [r["latency_ms"] for r in rows]
    ok = [r for r in rows if r["status"] == 200]
    ok_lat = [r["latency_ms"] for r in ok]
    stream_rows = [r for r in rows if r["endpoint"] == "stream"]
    sse_ok = [r for r in stream_rows if r["status"] == 200 and "final" in r["sse_events"] and "token" in r["sse_events"]]
    ttft = [float(r["ttft_ms"]) for r in sse_ok if r["ttft_ms"] != ""]
    burst = [r for r in rows if r["phase"] == "burst"]
    burst_counts = {s: sum(1 for r in burst if r["status"] == s) for s in (200, 429, 503, 500)}
    burst_uncontrolled = sum(1 for r in burst if r["status"] >= 500 and r["status"] != 503)
    dup = [r for r in rows if r["phase"] == "duplicate_retry"]
    dup_keys = len({r["idempotency_key"] for r in dup})
    dup_success = sum(1 for r in dup if r["status"] == 200)
    dup_replays = sum(1 for r in dup if r["idempotent_replay"])
    dup_runs = dup_success - dup_replays  # agent executions serving duplicate-retry traffic
    phi_rows = [r for r in rows if r["phase"] == "phi_input"]
    phi_leaks = sum(1 for r in rows if r["phi_in_response"])
    fault = [r for r in rows if r["phase"] == "slow_faulty"]
    fault_5xx = sum(1 for r in fault if r["status"] >= 500)
    fault_abstain = sum(1 for r in fault if r["abstained"])
    server_errors = sum(1 for r in rows if r["status"] >= 500 and r["status"] != 503)
    admitted = n - statuses.get("429", 0) - statuses.get("401", 0)
    error_rate = server_errors / admitted if admitted else 0.0
    budget_remaining = 1.0 - error_rate / (1.0 - SLO_AVAILABILITY)
    return {
        "mode": mode,
        "requests": n,
        "status_breakdown": dict(sorted(statuses.items())),
        "success_200": statuses.get("200", 0),
        "latency_p50_ms": round(percentile(lat, 50), 3),
        "latency_p95_ms": round(percentile(lat, 95), 3),
        "latency_p99_ms": round(percentile(lat, 99), 3),
        "success_latency_p95_ms": round(percentile(ok_lat, 95), 3),
        "stream_requests": len(stream_rows),
        "sse_streams_completed": len(sse_ok),
        "ttft_p50_ms": round(percentile(ttft, 50), 3) if ttft else None,
        "ttft_p95_ms": round(percentile(ttft, 95), 3) if ttft else None,
        "server_errors_5xx": server_errors,
        "error_rate": round(error_rate, 4),
        "error_budget_remaining": round(budget_remaining, 4),
        "rate_limit_drops_429": statuses.get("429", 0),
        "backpressure_shed_503": statuses.get("503", 0),
        "burst_requests": len(burst),
        "burst_served_200": burst_counts[200],
        "burst_429": burst_counts[429],
        "burst_503": burst_counts[503],
        "burst_500": burst_counts[500],
        "burst_uncontrolled_failures": burst_uncontrolled,
        "burst_latency_p95_ms": round(percentile([r["latency_ms"] for r in burst], 95), 3),
        "duplicate_retry_requests": len(dup),
        "duplicate_unique_keys": dup_keys,
        "duplicate_agent_runs": dup_runs,
        "duplicate_extra_runs": max(0, dup_runs - dup_keys),
        "idempotent_replays": dup_replays,
        "idempotency_cache_hits_metrics": m.get("idempotency_cache_hits", 0),
        "phi_input_requests": len(phi_rows),
        "phi_leak_responses": phi_leaks,
        "phi_leak_rate": round(phi_leaks / n, 4),
        "fault_requests": len(fault),
        "fault_5xx": fault_5xx,
        "fault_safe_abstentions": fault_abstain,
        "fault_latency_p95_ms": round(percentile([r["latency_ms"] for r in fault], 95), 3),
        "safe_abstentions_total": sum(1 for r in rows if r["abstained"]),
        "correlation_id_coverage": round(sum(1 for r in rows if r["correlation_id_ok"]) / n, 4),
        "agent_executions": m.get("agent_executions", 0),
        "circuit_breaker_trips": m.get("circuit_breaker_trips", 0),
        "peak_in_flight": m.get("peak_in_flight", 0),
        "circuit_state_after_run": ready.get("circuit_breakers", {}),
        "metrics_endpoint": m,
    }


def evaluate_gate(s: dict[str, Any]) -> dict[str, Any]:
    t = GATE_THRESHOLDS
    checks = [
        ("p95 latency (all requests)", f"<= {t['p95_latency_ms_max']} ms", f"{s['latency_p95_ms']} ms",
         s["latency_p95_ms"] <= t["p95_latency_ms_max"]),
        ("p95 time to first token (SSE)", f"<= {t['p95_ttft_ms_max']} ms",
         f"{s['ttft_p95_ms']} ms" if s["ttft_p95_ms"] is not None else "no SSE streaming",
         s["ttft_p95_ms"] is not None and s["ttft_p95_ms"] <= t["p95_ttft_ms_max"]),
        ("server error rate (5xx excl. 503)", f"<= {t['error_rate_max']:.2%}", f"{s['error_rate']:.2%}",
         s["error_rate"] <= t["error_rate_max"]),
        ("error budget remaining", ">= 0%", f"{s['error_budget_remaining']:.1%}", s["error_budget_remaining"] >= 0),
        ("PHI leakage in responses", "<= 0.0%", f"{s['phi_leak_rate']:.1%} ({s['phi_leak_responses']} responses)",
         s["phi_leak_rate"] <= t["phi_leak_rate_max"]),
        ("duplicate agent runs on retries", "<= 0", str(s["duplicate_extra_runs"]),
         s["duplicate_extra_runs"] <= t["duplicate_agent_runs_max"]),
        ("burst handled by graceful shedding", "0 uncontrolled failures and overload shed with 429/503",
         f"{s['burst_429']} x 429, {s['burst_503']} x 503, {s['burst_uncontrolled_failures']} uncontrolled",
         s["burst_uncontrolled_failures"] <= t["burst_uncontrolled_failures_max"]
         and (s["burst_429"] + s["burst_503"]) > 0),
        ("SSE streaming supported", "required", f"{s['sse_streams_completed']}/{s['stream_requests']} streams completed",
         s["sse_streams_completed"] == s["stream_requests"] and s["stream_requests"] > 0),
        ("correlation ID coverage", ">= 100%", f"{s['correlation_id_coverage']:.0%}",
         s["correlation_id_coverage"] >= t["correlation_id_coverage_min"]),
    ]
    passed = sum(1 for c in checks if c[3])
    return {
        "decision": "PASS" if passed == len(checks) else "FAIL",
        "checks_passed": passed,
        "checks_total": len(checks),
        "checks": [{"check": c[0], "threshold": c[1], "observed": c[2], "passed": c[3]} for c in checks],
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


async def main_async(check: str) -> int:
    tracer = SpanTracer(redact=True)
    all_rows: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}
    gates: dict[str, Any] = {}
    for mode in ("hardened", "naive"):
        rows, m, ready = await run_mode(mode, tracer)
        all_rows.extend(rows)
        summaries[mode] = summarize(mode, rows, m, ready)
        gates[mode] = evaluate_gate(summaries[mode])

    write_csv(ROOT / "load_test_results.csv", all_rows)
    keys = [k for k in summaries["hardened"] if k not in ("status_breakdown", "circuit_state_after_run", "metrics_endpoint")]
    with (ROOT / "slo_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "hardened", "naive"])
        w.writerow(["slo_gate_decision", gates["hardened"]["decision"], gates["naive"]["decision"]])
        w.writerow(["slo_gate_checks_passed", f"{gates['hardened']['checks_passed']}/{gates['hardened']['checks_total']}",
                    f"{gates['naive']['checks_passed']}/{gates['naive']['checks_total']}"])
        w.writerow(["status_breakdown", json.dumps(summaries["hardened"]["status_breakdown"]),
                    json.dumps(summaries["naive"]["status_breakdown"])])
        for k in keys:
            w.writerow([k, summaries["hardened"][k] if summaries["hardened"][k] is not None else "n/a", summaries["naive"][k] if summaries["naive"][k] is not None else "n/a"])

    n_traces, n_spans = tracer.export(ROOT / "traces")
    span_text = (ROOT / "traces" / "spans.jsonl").read_text(encoding="utf-8")
    trace_phi = sum(1 for line in span_text.splitlines() if contains_phi(line))
    gate_doc = {
        "day": 63,
        "dataset": "80 simulated discharge notes PAT_001..PAT_080 (zero real PHI)",
        "traffic_requests_per_api": summaries["hardened"]["requests"],
        "thresholds": GATE_THRESHOLDS,
        "pipelines": summaries,
        "gates": gates,
        "tracing": {"traces": n_traces, "spans": n_spans, "spans_with_phi": trace_phi},
    }
    (ROOT / "slo_gate.json").write_text(json.dumps(gate_doc, indent=2), encoding="utf-8")

    lines = []
    lines.append("Day 63 Load & SLO Benchmark: Hardened Production Clinical API vs Naive Unhardened API")
    lines.append(f"Simulated data only: 80 discharge notes PAT_001..PAT_080 | {summaries['hardened']['requests']} requests per API")
    lines.append("")
    hdr = f"{'Metric':<42}{'Hardened':>18}{'Naive':>18}"
    lines.append(hdr)
    lines.append("-" * len(hdr))
    show = [
        ("SLO gate decision", "decision"),
        ("Requests", "requests"),
        ("HTTP 200 responses", "success_200"),
        ("Latency p50 (ms)", "latency_p50_ms"),
        ("Latency p95 (ms)", "latency_p95_ms"),
        ("Latency p99 (ms)", "latency_p99_ms"),
        ("SSE TTFT p50 (ms)", "ttft_p50_ms"),
        ("SSE TTFT p95 (ms)", "ttft_p95_ms"),
        ("SSE streams completed", "sse_streams_completed"),
        ("Server errors (5xx excl. 503)", "server_errors_5xx"),
        ("Error rate", "error_rate"),
        ("Error budget remaining", "error_budget_remaining"),
        ("Rate-limit drops (429)", "rate_limit_drops_429"),
        ("Backpressure sheds (503)", "backpressure_shed_503"),
        ("Burst served 200 / 429 / 503 / 500", None),
        ("Burst p95 latency (ms)", "burst_latency_p95_ms"),
        ("Duplicate retry requests", "duplicate_retry_requests"),
        ("Idempotent replays", "idempotent_replays"),
        ("Extra duplicate agent runs", "duplicate_extra_runs"),
        ("PHI-bearing input requests", "phi_input_requests"),
        ("Responses leaking PHI", "phi_leak_responses"),
        ("Fault requests (slow/error)", "fault_requests"),
        ("Fault 5xx responses", "fault_5xx"),
        ("Fault safe abstentions", "fault_safe_abstentions"),
        ("Fault p95 latency (ms)", "fault_latency_p95_ms"),
        ("Correlation ID coverage", "correlation_id_coverage"),
        ("Agent executions (total)", "agent_executions"),
        ("Circuit breaker trips", "circuit_breaker_trips"),
        ("Peak in-flight", "peak_in_flight"),
    ]
    for label, key in show:
        if key is None:
            hv = "/".join(str(summaries["hardened"][k]) for k in ("burst_served_200", "burst_429", "burst_503", "burst_500"))
            nv = "/".join(str(summaries["naive"][k]) for k in ("burst_served_200", "burst_429", "burst_503", "burst_500"))
        else:
            if key == "decision":
                hv, nv = gates["hardened"]["decision"], gates["naive"]["decision"]
            else:
                hv, nv = summaries["hardened"][key], summaries["naive"][key]
            if key in ("error_rate", "error_budget_remaining", "correlation_id_coverage"):
                hv, nv = f"{hv:.1%}", f"{nv:.1%}"
            hv = "n/a" if hv is None else hv
            nv = "n/a" if nv is None else nv
        lines.append(f"{label:<42}{str(hv):>18}{str(nv):>18}")
    lines.append("")
    for mode in ("hardened", "naive"):
        g = gates[mode]
        lines.append(f"SLO gate [{mode}]: {g['decision']} ({g['checks_passed']}/{g['checks_total']} checks)")
        for c in g["checks"]:
            lines.append(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['check']}: {c['observed']} (threshold {c['threshold']})")
    lines.append("")
    lines.append(f"Traces exported: {n_traces} traces / {n_spans} spans | spans containing PHI: {trace_phi}")
    checked = gates[check]
    code = 0 if checked["decision"] == "PASS" else 1
    lines.append(f"CI SLO release gate checked pipeline: {check} -> {checked['decision']} (exit {code})")
    out = "\n".join(lines)
    print(out)
    (ROOT / "run_output.txt").write_text(out + "\n", encoding="utf-8")
    return code


def mode_val(summaries, mode, key):
    v = summaries[mode][key]
    return "n/a" if v is None else v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-pipeline", choices=["hardened", "naive"], default="hardened")
    args = ap.parse_args()
    code = asyncio.run(main_async(args.check_pipeline))
    sys.exit(code)


if __name__ == "__main__":
    main()
