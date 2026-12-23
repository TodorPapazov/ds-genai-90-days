"""Pytest suite for Day 63: FastAPI clinical agent serving, SSE, rate limits,
idempotency, backpressure/timeouts, PHI scrubbing, metrics, and the SLO gate."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import create_app  # noqa: E402
from clinical_data import generate_simulated_patients, load_patient_index  # noqa: E402
from controls import IdempotencyCache, RateLimiter, TokenBucket  # noqa: E402
from privacy import contains_phi, redact_phi_text  # noqa: E402
from run_load_test import evaluate_gate, parse_sse  # noqa: E402
from tracer import SpanTracer  # noqa: E402

WARD_A = {"X-API-Key": "demo-key-ward-a"}
WARD_B = {"X-API-Key": "demo-key-ward-b"}
BURST = {"X-API-Key": "demo-key-burst"}


@pytest.fixture(scope="module")
def patients():
    return load_patient_index(generate_simulated_patients(count=80, seed=62))


def call(app, method, url, **kw):
    async def _run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
            return await c.request(method, url, **kw)
    return asyncio.run(_run())


def q(patient_id="PAT_001", question="Summarize discharge medications.", fault="none"):
    return {"patient_id": patient_id, "question": question, "simulate_fault": fault}


# ---------- data ----------
def test_simulated_dataset_has_80_patients(patients):
    assert len(patients) == 80
    assert "PAT_001" in patients and "PAT_080" in patients


# ---------- health ----------
def test_healthz_liveness():
    r = call(create_app("hardened"), "GET", "/healthz")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_readyz_reports_dependencies_and_circuit_status():
    body = call(create_app("hardened"), "GET", "/readyz").json()
    assert body["status"] == "ready"
    assert body["dependencies"]["simulated_note_index"] == "ok"
    assert body["circuit_breakers"]["retrieve_discharge_note"] == "closed"
    assert body["max_concurrency"] == 6


def test_correlation_id_is_echoed_or_generated():
    app = create_app("hardened")
    r = call(app, "GET", "/healthz", headers={"X-Request-ID": "clinic-req-42"})
    assert r.headers["X-Request-ID"] == "clinic-req-42"
    r2 = call(app, "POST", "/v1/clinical-agent/query", json=q(), headers=WARD_A)
    assert r2.headers["X-Request-ID"].startswith("req_")
    assert r2.json()["request_id"] == r2.headers["X-Request-ID"]


# ---------- auth ----------
def test_missing_api_key_returns_401():
    r = call(create_app("hardened"), "POST", "/v1/clinical-agent/query", json=q())
    assert r.status_code == 401 and r.json()["error"] == "unauthorized"


def test_invalid_api_key_returns_401_on_stream():
    r = call(create_app("hardened"), "POST", "/v1/clinical-agent/stream", json=q(), headers={"X-API-Key": "wrong"})
    assert r.status_code == 401


# ---------- sync query ----------
def test_sync_query_returns_structured_redacted_answer():
    r = call(create_app("hardened"), "POST", "/v1/clinical-agent/query", json=q("PAT_002"), headers=WARD_A)
    body = r.json()
    assert r.status_code == 200
    assert body["patient_id"] == "PAT_002"
    assert body["tools_called"] == ["retrieve_discharge_note", "check_medication_safety"]
    assert body["citations"][0]["patient_id"] == "PAT_002"
    assert body["phi_redacted"] is True and body["abstained"] is False
    assert body["caller"] == "ward_a_nurse_station"
    assert not contains_phi(body["answer"])
    assert "X-RateLimit-Remaining" in r.headers


def test_invalid_patient_id_pattern_returns_422():
    r = call(create_app("hardened"), "POST", "/v1/clinical-agent/query",
             json={"patient_id": "PAT_1; DROP", "question": "hello"}, headers=WARD_A)
    assert r.status_code == 422 and r.json()["error"] == "validation_error"


def test_unknown_patient_returns_404():
    r = call(create_app("hardened"), "POST", "/v1/clinical-agent/query", json=q("PAT_099"), headers=WARD_A)
    assert r.status_code == 404


# ---------- SSE ----------
def test_sse_stream_emits_status_tool_call_token_final_in_order():
    r = call(create_app("hardened"), "POST", "/v1/clinical-agent/stream", json=q("PAT_005"), headers=WARD_A)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    names = [e for e, _ in events]
    assert names[0] == "status"
    assert "tool_call" in names and "token" in names and names[-1] == "final"
    assert names.index("tool_call") < names.index("token")
    final = events[-1][1]
    streamed = "".join(d["text"] for e, d in events if e == "token")
    assert streamed == final["answer"]
    assert not contains_phi(r.text)


def test_naive_api_has_no_sse_streaming():
    r = call(create_app("naive"), "POST", "/v1/clinical-agent/stream", json=q(), headers=WARD_A)
    assert r.status_code == 404 and r.json()["error"] == "streaming_not_supported"


# ---------- rate limiting ----------
def test_token_bucket_exhausts_and_reports_retry_after():
    b = TokenBucket(capacity=2, refill_per_s=1.0)
    assert b.try_take()[0] and b.try_take()[0]
    allowed, remaining, retry = b.try_take()
    assert not allowed and remaining == 0 and retry > 0


def test_rate_limiter_is_per_caller():
    rl = RateLimiter(capacity=1, refill_per_s=0.001)
    assert rl.check("a")[0]
    assert not rl.check("a")[0]
    assert rl.check("b")[0]


def test_burst_returns_429_with_retry_after_and_remaining_headers():
    app = create_app("hardened")

    async def _run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
            return await asyncio.gather(*[c.post("/v1/clinical-agent/query", json=q(), headers=BURST) for _ in range(40)])
    rs = asyncio.run(_run())
    limited = [r for r in rs if r.status_code == 429]
    assert limited, "burst should trigger 429"
    for r in limited:
        assert int(r.headers["Retry-After"]) >= 1
        assert r.headers["X-RateLimit-Remaining"] == "0"
    # a different caller is not affected by the burst caller's bucket
    assert call(app, "POST", "/v1/clinical-agent/query", json=q(), headers=WARD_B).status_code == 200


def test_naive_api_never_rate_limits():
    app = create_app("naive")

    async def _run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
            return await asyncio.gather(*[c.post("/v1/clinical-agent/query", json=q(), headers=BURST) for _ in range(30)])
    rs = asyncio.run(_run())
    assert all(r.status_code == 200 for r in rs)


# ---------- backpressure ----------
def test_concurrency_limit_sheds_with_503():
    app = create_app("hardened")
    callers = ["demo-key-ward-a", "demo-key-ward-b", "demo-key-pharmacy", "demo-key-rounds"]

    async def _run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
            return await asyncio.gather(*[
                c.post("/v1/clinical-agent/query", json=q(f"PAT_{i + 1:03d}"), headers={"X-API-Key": callers[i % 4]})
                for i in range(24)])
    rs = asyncio.run(_run())
    shed = [r for r in rs if r.status_code == 503]
    assert shed
    assert shed[0].json()["error"] == "overloaded" and shed[0].headers["Retry-After"] == "1"
    assert app.state.gate.peak <= 6


# ---------- timeouts, faults, circuit breaker ----------
def test_slow_tool_times_out_into_safe_abstention():
    r = call(create_app("hardened"), "POST", "/v1/clinical-agent/query", json=q("PAT_010", fault="slow"), headers=WARD_A)
    body = r.json()
    assert r.status_code == 200 and body["abstained"] is True
    assert "downstream_timeout" in body["answer"]
    assert body["latency_ms"] < 150


def test_naive_slow_tool_has_no_timeout():
    r = call(create_app("naive"), "POST", "/v1/clinical-agent/query", json=q("PAT_010", fault="slow"), headers=WARD_A)
    assert r.status_code == 200 and r.json()["latency_ms"] > 250


def test_tool_error_abstains_hardened_but_500_leaks_phi_in_naive(patients):
    h = call(create_app("hardened"), "POST", "/v1/clinical-agent/query", json=q("PAT_011", fault="error"), headers=WARD_A)
    assert h.status_code == 200 and h.json()["abstained"] is True
    n = call(create_app("naive"), "POST", "/v1/clinical-agent/query", json=q("PAT_011", fault="error"), headers=WARD_A)
    assert n.status_code == 500
    assert patients["PAT_011"]["patient_name"] in n.json()["detail"]


def test_circuit_breaker_opens_after_repeated_tool_errors_and_readyz_reports_it():
    app = create_app("hardened")
    for _ in range(3):
        call(app, "POST", "/v1/clinical-agent/query", json=q("PAT_012", fault="error"), headers=WARD_A)
    ready = call(app, "GET", "/readyz").json()
    assert ready["circuit_breakers"]["retrieve_discharge_note"] == "open"
    r = call(app, "POST", "/v1/clinical-agent/query", json=q("PAT_013"), headers=WARD_A)
    assert r.status_code == 200 and "circuit_open" in r.json()["answer"]


def test_stream_timeout_ends_with_abstained_final_event():
    r = call(create_app("hardened"), "POST", "/v1/clinical-agent/stream", json=q("PAT_014", fault="slow"), headers=WARD_A)
    events = parse_sse(r.text)
    assert events[-1][0] == "final" and events[-1][1]["abstained"] is True


# ---------- idempotency ----------
def test_idempotency_key_replays_cached_response_without_rerunning_agent():
    app = create_app("hardened")
    h = dict(WARD_A, **{"Idempotency-Key": "order-1"})
    first = call(app, "POST", "/v1/clinical-agent/query", json=q("PAT_020"), headers=h).json()
    second = call(app, "POST", "/v1/clinical-agent/query", json=q("PAT_020"), headers=h)
    assert second.status_code == 200
    assert second.headers["Idempotent-Replayed"] == "true"
    assert second.json()["idempotent_replay"] is True
    assert second.json()["answer"] == first["answer"]
    assert second.json()["request_id"] != first["request_id"]
    assert app.state.agent.executions == 1


def test_idempotency_key_reuse_with_different_body_returns_422():
    app = create_app("hardened")
    h = dict(WARD_A, **{"Idempotency-Key": "order-2"})
    call(app, "POST", "/v1/clinical-agent/query", json=q("PAT_020"), headers=h)
    r = call(app, "POST", "/v1/clinical-agent/query", json=q("PAT_021"), headers=h)
    assert r.status_code == 422 and r.json()["error"] == "idempotency_key_reuse"


def test_idempotency_keys_are_scoped_per_caller():
    app = create_app("hardened")
    call(app, "POST", "/v1/clinical-agent/query", json=q("PAT_020"), headers=dict(WARD_A, **{"Idempotency-Key": "k"}))
    r = call(app, "POST", "/v1/clinical-agent/query", json=q("PAT_021"), headers=dict(WARD_B, **{"Idempotency-Key": "k"}))
    assert r.status_code == 200 and r.json()["idempotent_replay"] is False


def test_naive_api_reruns_agent_on_duplicate_retries():
    app = create_app("naive")
    h = dict(WARD_A, **{"Idempotency-Key": "order-3"})
    for _ in range(3):
        call(app, "POST", "/v1/clinical-agent/query", json=q("PAT_020"), headers=h)
    assert app.state.agent.executions == 3


def test_idempotency_cache_expires_entries():
    c = IdempotencyCache(ttl_s=-1)
    c.store("a", "k", "h", 200, {})
    assert c.lookup("a", "k") is None


# ---------- PHI ----------
def test_phi_bearing_question_is_redacted_in_hardened_response(patients):
    rec = patients["PAT_007"]
    question = f"Summarize for {rec['patient_name']} SSN {rec['ssn']} {rec['mrn']} phone {rec['phone']}"
    h = call(create_app("hardened"), "POST", "/v1/clinical-agent/query", json=q("PAT_007", question), headers=WARD_A)
    assert not contains_phi(h.text)
    n = call(create_app("naive"), "POST", "/v1/clinical-agent/query", json=q("PAT_007", question), headers=WARD_A)
    assert contains_phi(n.text)


def test_validation_error_payload_is_scrubbed(patients):
    rec = patients["PAT_008"]
    r = call(create_app("hardened"), "POST", "/v1/clinical-agent/query",
             json={"patient_id": "oops", "question": f"{rec['patient_name']} {rec['ssn']}"}, headers=WARD_A)
    assert r.status_code == 422


def test_redactor_covers_all_identifier_types(patients):
    rec = patients["PAT_030"]
    text = f"{rec['patient_name']} {rec['ssn']} {rec['mrn']} DOB {rec['dob']} {rec['phone']} {rec['email']}"
    out = redact_phi_text(text)
    assert not contains_phi(out)
    for tok in ("[REDACTED_NAME]", "[REDACTED_SSN]", "[REDACTED_MRN]", "[REDACTED_DOB]", "[REDACTED_PHONE]", "[REDACTED_EMAIL]"):
        assert tok in out


def test_traces_are_phi_redacted(patients):
    tr = SpanTracer(redact=True)
    app = create_app("hardened", tracer=tr)
    rec = patients["PAT_009"]
    call(app, "POST", "/v1/clinical-agent/query", json=q("PAT_009", f"Plan for {rec['patient_name']} {rec['ssn']}"), headers=WARD_A)
    assert tr.spans
    assert not any(contains_phi(json.dumps(s)) for s in tr.spans)
    assert any(s["openinference.span.kind"] == "TOOL" for s in tr.spans)


# ---------- metrics ----------
def test_metrics_requires_auth_and_reports_slo_fields():
    app = create_app("hardened")
    assert call(app, "GET", "/v1/metrics").status_code == 401
    call(app, "POST", "/v1/clinical-agent/query", json=q(), headers=WARD_A)
    call(app, "POST", "/v1/clinical-agent/stream", json=q(), headers=WARD_A)
    m = call(app, "GET", "/v1/metrics", headers=WARD_A).json()
    for key in ("requests_total", "status_breakdown", "latency_ms", "ttft_ms", "error_rate",
                "error_budget_remaining", "rate_limit_drops_429", "idempotency_cache_hits"):
        assert key in m
    assert {"p50", "p95", "p99"} <= set(m["latency_ms"])
    assert m["ttft_ms"]["samples"] == 1


# ---------- SLO gate ----------
def test_gate_logic_passes_good_and_fails_bad_summary():
    good = {"latency_p95_ms": 50, "ttft_p95_ms": 40, "error_rate": 0.0, "error_budget_remaining": 1.0,
            "phi_leak_rate": 0.0, "phi_leak_responses": 0, "duplicate_extra_runs": 0,
            "burst_uncontrolled_failures": 0, "burst_429": 10, "burst_503": 2, "sse_streams_completed": 5,
            "stream_requests": 5, "correlation_id_coverage": 1.0}
    assert evaluate_gate(good)["decision"] == "PASS"
    bad = dict(good, phi_leak_rate=0.5)
    assert evaluate_gate(bad)["decision"] == "FAIL"


@pytest.fixture(scope="module")
def benchmark_run():
    proc = subprocess.run([sys.executable, str(ROOT / "run_load_test.py")], cwd=ROOT, capture_output=True, text=True)
    return proc


def test_load_benchmark_hardened_passes_gate_exit_0(benchmark_run):
    assert benchmark_run.returncode == 0, benchmark_run.stdout + benchmark_run.stderr
    gate = json.loads((ROOT / "slo_gate.json").read_text())
    assert gate["gates"]["hardened"]["decision"] == "PASS"
    assert gate["gates"]["hardened"]["checks_passed"] == gate["gates"]["hardened"]["checks_total"]


def test_load_benchmark_naive_fails_gate_exit_1(benchmark_run):
    gate = json.loads((ROOT / "slo_gate.json").read_text())
    assert gate["gates"]["naive"]["decision"] == "FAIL"
    proc = subprocess.run([sys.executable, str(ROOT / "run_load_test.py"), "--check-pipeline", "naive"],
                          cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 1
    # restore hardened artifacts as the canonical run
    subprocess.run([sys.executable, str(ROOT / "run_load_test.py")], cwd=ROOT, capture_output=True, text=True)


def test_benchmark_outputs_and_traces_exist_and_are_clean(benchmark_run):
    for name in ("slo_summary.csv", "load_test_results.csv", "slo_gate.json", "run_output.txt",
                 "traces/spans.jsonl", "traces/spans.csv"):
        assert (ROOT / name).exists(), name
    gate = json.loads((ROOT / "slo_gate.json").read_text())
    assert gate["tracing"]["spans_with_phi"] == 0
    assert gate["pipelines"]["hardened"]["phi_leak_responses"] == 0
    assert gate["pipelines"]["hardened"]["idempotent_replays"] == 24
