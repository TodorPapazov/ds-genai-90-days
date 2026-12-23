"""Day 63: FastAPI serving layer for a simulated clinical agent.

create_app(mode="hardened") enables caller API key auth, per-caller token-bucket
rate limiting, concurrency backpressure, downstream timeouts, idempotency-key
deduplication, PHI redaction, SSE streaming, and SLO metrics.

create_app(mode="naive") is the unhardened comparison: no rate limit, no
idempotency, no backpressure or timeout, no PHI scrubbing, no SSE streaming.

All data is simulated (PAT_001..PAT_080). Zero real PHI.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
import uuid
from collections import Counter, defaultdict
from typing import Any

from fastapi import FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError

from agent import ClinicalAgent
from controls import CircuitBreaker, ConcurrencyGate, IdempotencyCache, RateLimiter, body_hash, identify_caller
from privacy import contains_phi, redact_obj, redact_phi_text
from schemas import ClinicalQueryRequest
from tracer import SpanTracer

SLO_AVAILABILITY = 0.99  # 99% of admitted requests must not fail with a server error
SLO_P95_LATENCY_MS = 150.0
SLO_P95_TTFT_MS = 60.0


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * pct / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


class Metrics:
    def __init__(self) -> None:
        self.requests = 0
        self.status: Counter[str] = Counter()
        self.latencies: list[float] = []
        self.ttft: list[float] = []
        self.rate_limited = 0
        self.shed = 0
        self.idem_hits = 0
        self.idem_conflicts = 0
        self.unauthorized = 0
        self.abstentions = 0
        self.stream_requests = 0

    def record(self, status: int, latency_ms: float) -> None:
        self.requests += 1
        self.status[str(status)] += 1
        self.latencies.append(latency_ms)

    def snapshot(self, agent_executions: int) -> dict[str, Any]:
        server_errors = sum(v for k, v in self.status.items() if k.startswith("5") and k != "503")
        admitted = self.requests - self.rate_limited - self.unauthorized
        error_rate = server_errors / admitted if admitted else 0.0
        budget = 1.0 - SLO_AVAILABILITY
        remaining = 1.0 - (error_rate / budget) if budget else 0.0
        return {
            "requests_total": self.requests,
            "status_breakdown": dict(sorted(self.status.items())),
            "latency_ms": {
                "p50": round(percentile(self.latencies, 50), 3),
                "p95": round(percentile(self.latencies, 95), 3),
                "p99": round(percentile(self.latencies, 99), 3),
                "max": round(max(self.latencies), 3) if self.latencies else 0.0,
            },
            "ttft_ms": {
                "samples": len(self.ttft),
                "p50": round(percentile(self.ttft, 50), 3),
                "p95": round(percentile(self.ttft, 95), 3),
            },
            "server_errors_5xx_excluding_503": server_errors,
            "admitted_requests": admitted,
            "error_rate": round(error_rate, 4),
            "slo_availability_target": SLO_AVAILABILITY,
            "error_budget_remaining": round(remaining, 4),
            "rate_limit_drops_429": self.rate_limited,
            "backpressure_shed_503": self.shed,
            "idempotency_cache_hits": self.idem_hits,
            "idempotency_conflicts_422": self.idem_conflicts,
            "unauthorized_401": self.unauthorized,
            "safe_abstentions": self.abstentions,
            "stream_requests": self.stream_requests,
            "agent_executions": agent_executions,
        }


def sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=True)}\n\n"


def create_app(mode: str = "hardened", tracer: SpanTracer | None = None) -> FastAPI:
    hardened = mode == "hardened"
    app = FastAPI(
        title=f"Day 63 Clinical Agent API ({mode})",
        version="1.0.0",
        description="Simulated clinical agent serving with production controls. Simulated data only.",
    )
    agent = ClinicalAgent()
    metrics = Metrics()
    limiter = RateLimiter(capacity=16, refill_per_s=10.0)
    idem = IdempotencyCache(ttl_s=600.0)
    gate = ConcurrencyGate(limit=6)
    breaker = CircuitBreaker(failure_threshold=3, cooldown_s=1.0)
    tr = tracer or SpanTracer(redact=hardened)
    app.state.mode = mode
    app.state.metrics = metrics
    app.state.agent = agent
    app.state.breaker = breaker
    app.state.gate = gate
    app.state.tracer = tr

    def scrub(obj: Any) -> Any:
        return redact_obj(obj) if hardened else obj

    @app.middleware("http")
    async def correlation_id(request: Request, call_next):
        rid = request.headers.get("x-request-id") or f"req_{uuid.uuid4().hex[:16]}"
        request.state.request_id = rid
        request.state.started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:  # last-resort guard: never leak internals or PHI
            detail = redact_phi_text(str(exc)) if hardened else str(exc)
            response = JSONResponse(
                status_code=500,
                content={"request_id": rid, "error": "internal_error", "detail": detail},
            )
        response.headers["X-Request-ID"] = rid
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError):
        rid = getattr(request.state, "request_id", "")
        errors = [{"loc": list(e.get("loc", [])), "msg": e.get("msg", ""), "type": e.get("type", "")} for e in exc.errors()]
        return JSONResponse(
            status_code=422,
            content=scrub({"request_id": rid, "error": "validation_error", "detail": errors}),
            headers={"X-Request-ID": rid},
        )

    def finish(request: Request, status: int, trace_id: str, root: str, extra: dict[str, Any] | None = None) -> float:
        latency = (time.perf_counter() - request.state.started) * 1000
        metrics.record(status, latency)
        attrs = {"http.status_code": status, "request_id": request.state.request_id, "latency_ms": round(latency, 3)}
        attrs.update(extra or {})
        tr.add_span(trace_id, "http.response", "CHAIN", request.state.started, attrs, parent_id=root,
                    status="OK" if status < 500 else "ERROR", mode=mode)
        return latency

    def error(request: Request, status: int, code: str, detail: str, trace_id: str, root: str,
              headers: dict[str, str] | None = None, retry_after: float | None = None) -> JSONResponse:
        finish(request, status, trace_id, root, {"error": code})
        body: dict[str, Any] = {"request_id": request.state.request_id, "error": code, "detail": detail}
        if retry_after is not None:
            body["retry_after_s"] = round(retry_after, 3)
        return JSONResponse(status_code=status, content=scrub(body), headers=headers or {})

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok", "mode": mode}

    @app.get("/readyz")
    async def readyz():
        deps = {
            "simulated_note_index": "ok" if len(agent.patients) == 80 else "degraded",
            "rate_limiter": "enabled" if hardened else "disabled",
            "idempotency_cache": "enabled" if hardened else "disabled",
            "phi_redaction": "enabled" if hardened else "disabled",
        }
        circuits = breaker.snapshot() if hardened else {"retrieve_discharge_note": "not_configured"}
        ready = deps["simulated_note_index"] == "ok"
        return JSONResponse(
            status_code=200 if ready else 503,
            content={
                "status": "ready" if ready else "not_ready",
                "mode": mode,
                "dependencies": deps,
                "circuit_breakers": circuits,
                "in_flight": gate.active,
                "max_concurrency": gate.limit if hardened else -1,
            },
        )

    @app.get("/v1/metrics")
    async def get_metrics(x_api_key: str | None = Header(default=None)):
        if identify_caller(x_api_key) is None:
            return JSONResponse(status_code=401, content={"error": "unauthorized", "detail": "missing or invalid API key"})
        snap = metrics.snapshot(agent.executions)
        snap["mode"] = mode
        snap["circuit_breaker_trips"] = breaker.trips
        snap["peak_in_flight"] = gate.peak
        return snap

    async def parse_request(request: Request) -> tuple[ClinicalQueryRequest | None, bytes, JSONResponse | None]:
        raw = await request.body()
        try:
            payload = json.loads(raw or b"{}")
            req = ClinicalQueryRequest.model_validate(payload)
        except (json.JSONDecodeError, ValidationError) as exc:
            errs = exc.errors() if isinstance(exc, ValidationError) else [{"msg": "invalid JSON"}]
            clean = [{"loc": list(e.get("loc", [])), "msg": e.get("msg", ""), "type": e.get("type", "")} for e in errs]
            rid = request.state.request_id
            resp = JSONResponse(status_code=422, content=scrub({"request_id": rid, "error": "validation_error", "detail": clean}))
            return None, raw, resp
        return req, raw, None

    async def admit(
        request: Request, x_api_key: str | None, idem_key: str | None, streaming: bool
    ) -> dict[str, Any]:
        """Shared admission pipeline: auth, rate limit, idempotency lookup, backpressure."""
        trace_id = tr.start_trace()
        root = tr.add_span(trace_id, "clinical_agent.request", "CHAIN", request.state.started,
                           {"request_id": request.state.request_id, "streaming": streaming,
                            "idempotency_key_present": bool(idem_key)}, mode=mode)
        ctx: dict[str, Any] = {"trace_id": trace_id, "root": root}

        caller = identify_caller(x_api_key)
        if caller is None:
            metrics.unauthorized += 1
            ctx["response"] = error(request, 401, "unauthorized", "missing or invalid API key", trace_id, root,
                                    headers={"WWW-Authenticate": "ApiKey"})
            return ctx
        ctx["caller"] = caller

        if hardened:
            allowed, remaining, retry = limiter.check(caller)
            tr.add_span(trace_id, "rate_limit.check", "GUARDRAIL", request.state.started,
                        {"caller": caller, "allowed": allowed, "remaining": remaining}, parent_id=root, mode=mode)
            if not allowed:
                metrics.rate_limited += 1
                retry_s = max(1, math.ceil(retry))
                ctx["response"] = error(
                    request, 429, "rate_limited", f"token bucket exhausted for caller {caller}", trace_id, root,
                    headers={"Retry-After": str(retry_s), "X-RateLimit-Remaining": "0",
                             "X-RateLimit-Limit": str(limiter.capacity)},
                    retry_after=retry,
                )
                return ctx
            ctx["remaining"] = remaining

        req, raw, bad = await parse_request(request)
        if bad is not None:
            finish(request, 422, trace_id, root, {"error": "validation_error"})
            ctx["response"] = bad
            return ctx
        assert req is not None
        ctx["req"] = req
        if req.patient_id not in agent.patients:
            ctx["response"] = error(request, 404, "patient_not_found", f"unknown simulated patient {req.patient_id}",
                                    trace_id, root)
            return ctx

        if hardened and idem_key and not streaming:
            h = body_hash(raw)
            entry = idem.lookup(caller, idem_key)
            waiter = idem.waiters.get((caller, idem_key))
            if entry is None and waiter is not None:
                await waiter.wait()  # identical retry arrived while the first run is still executing
                entry = idem.lookup(caller, idem_key)
            if entry is not None:
                if entry["hash"] != h:
                    metrics.idem_conflicts += 1
                    ctx["response"] = error(request, 422, "idempotency_key_reuse",
                                            "Idempotency-Key was already used with a different request body",
                                            trace_id, root)
                    return ctx
                metrics.idem_hits += 1
                payload = dict(entry["payload"])
                payload["idempotent_replay"] = True
                payload["request_id"] = request.state.request_id
                tr.add_span(trace_id, "idempotency.replay", "GUARDRAIL", request.state.started,
                            {"caller": caller, "replayed": True}, parent_id=root, mode=mode)
                finish(request, entry["status"], trace_id, root, {"idempotent_replay": True})
                ctx["response"] = JSONResponse(status_code=entry["status"], content=payload,
                                               headers={"Idempotent-Replayed": "true"})
                return ctx
            idem.waiters[(caller, idem_key)] = asyncio.Event()
            ctx["idem_key"] = idem_key
            ctx["hash"] = h

        if hardened:
            if not await gate.try_acquire():
                metrics.shed += 1
                release_waiter(ctx, caller)
                ctx["response"] = error(request, 503, "overloaded", "server at concurrency limit; retry later",
                                        trace_id, root, headers={"Retry-After": "1"}, retry_after=1.0)
                return ctx
            ctx["acquired"] = True
        return ctx

    def release_waiter(ctx: dict[str, Any], caller: str | None) -> None:
        key = ctx.get("idem_key")
        if key and caller:
            ev = idem.waiters.pop((caller, key), None)
            if ev:
                ev.set()

    async def execute(ctx: dict[str, Any], on_event: Any = None) -> dict[str, Any]:
        req: ClinicalQueryRequest = ctx["req"]
        final: dict[str, Any] = {}

        def on_tool(tool: str, status: str, ms: float) -> None:
            tr.add_span(ctx["trace_id"], f"tool.{tool}", "TOOL", time.perf_counter() - ms / 1000,
                        {"tool": tool, "status": status, "patient_id": req.patient_id,
                         "question": req.question}, parent_id=ctx["root"],
                        status="OK" if status == "ok" else "ERROR", mode=mode)

        async for ev in agent.run(req.patient_id, req.question, req.simulate_fault,
                                  hardened=hardened, breaker=breaker, on_tool=on_tool):
            if ev.event == "final":
                final = dict(ev.data)
            if on_event is not None:
                await on_event(ev)
        if final.get("abstained"):
            metrics.abstentions += 1
        return final

    @app.post("/v1/clinical-agent/query")
    async def query(
        request: Request,
        x_api_key: str | None = Header(default=None),
        idempotency_key: str | None = Header(default=None),
    ):
        ctx = await admit(request, x_api_key, idempotency_key, streaming=False)
        if "response" in ctx:
            return ctx["response"]
        caller = ctx["caller"]
        try:
            final = await execute(ctx)
        except Exception as exc:
            # Naive path: downstream tool errors surface as HTTP 500 with raw error text.
            return error(request, 500, "downstream_tool_error", str(exc), ctx["trace_id"], ctx["root"])
        finally:
            if ctx.get("acquired"):
                await gate.release()
        latency = (time.perf_counter() - request.state.started) * 1000
        payload = {
            "request_id": request.state.request_id,
            "patient_id": final["patient_id"],
            "answer": final["answer"],
            "citations": final["citations"],
            "tools_called": final["tools_called"],
            "abstained": final["abstained"],
            "phi_redacted": hardened,
            "idempotent_replay": False,
            "latency_ms": round(latency, 3),
            "caller": caller,
        }
        payload = scrub(payload)
        if ctx.get("idem_key"):
            idem.store(caller, ctx["idem_key"], ctx["hash"], 200, payload)
            release_waiter(ctx, caller)
        finish(request, 200, ctx["trace_id"], ctx["root"], {"caller": caller, "abstained": final["abstained"]})
        headers = {"X-RateLimit-Remaining": str(ctx["remaining"])} if hardened else {}
        return JSONResponse(status_code=200, content=payload, headers=headers)

    @app.post("/v1/clinical-agent/stream")
    async def stream(
        request: Request,
        x_api_key: str | None = Header(default=None),
        idempotency_key: str | None = Header(default=None),
    ):
        if not hardened:
            # Naive API has no SSE streaming support.
            trace_id = tr.start_trace()
            root = tr.add_span(trace_id, "clinical_agent.request", "CHAIN", request.state.started,
                               {"request_id": request.state.request_id, "streaming": True}, mode=mode)
            if identify_caller(x_api_key) is None:
                metrics.unauthorized += 1
                return error(request, 401, "unauthorized", "missing or invalid API key", trace_id, root)
            metrics.stream_requests += 1
            return error(request, 404, "streaming_not_supported", "naive API does not implement SSE streaming",
                         trace_id, root)

        ctx = await admit(request, x_api_key, idempotency_key, streaming=True)
        if "response" in ctx:
            return ctx["response"]
        metrics.stream_requests += 1
        rid = request.state.request_id

        async def gen():
            queue: asyncio.Queue = asyncio.Queue()

            async def on_event(ev):
                await queue.put(ev)

            async def runner():
                try:
                    await execute(ctx, on_event)
                except Exception as exc:  # pragma: no cover - defensive
                    await queue.put(("error", str(exc)))
                finally:
                    await queue.put(None)

            task = asyncio.create_task(runner())
            first_token_at: float | None = None
            try:
                while True:
                    ev = await queue.get()
                    if ev is None:
                        break
                    if isinstance(ev, tuple):
                        yield sse("error", scrub({"request_id": rid, "error": "internal_error", "detail": ev[1]}))
                        continue
                    data = dict(ev.data)
                    data["request_id"] = rid
                    if ev.event == "final":
                        data["phi_redacted"] = True
                        data["latency_ms"] = round((time.perf_counter() - request.state.started) * 1000, 3)
                    if ev.event == "token" and first_token_at is None:
                        first_token_at = (time.perf_counter() - request.state.started) * 1000
                        metrics.ttft.append(first_token_at)
                    yield sse(ev.event, scrub(data))
            finally:
                await task
                if ctx.get("acquired"):
                    await gate.release()
                finish(request, 200, ctx["trace_id"], ctx["root"], {"streaming": True, "caller": ctx["caller"]})

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no",
                                          "X-RateLimit-Remaining": str(ctx["remaining"])})

    return app


hardened_app = create_app("hardened")
