# Day 59: OpenInference-style nested tracer for multi-step ReAct agent loops (AGENT_RUN -> REACT_STEP -> LLM/TOOL/GUARD/CIRCUIT_BREAKER/REPAIR).
import csv
import hashlib
import json
import os
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

SPAN_KINDS = {"AGENT_RUN", "REACT_STEP", "LLM", "GUARD", "TOOL", "REPAIR", "CIRCUIT_BREAKER"}

# List-price token rates (USD per 1M tokens, illustrative small-model pricing like gpt-4o-mini).
INPUT_PRICE_PER_1M = 0.15
OUTPUT_PRICE_PER_1M = 0.60

_REDACT_PATTERNS = [
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    (re.compile(r"\bMRN[\s:#-]*\d{4,10}\b", re.IGNORECASE), "[REDACTED_MRN]"),
    (re.compile(r"\b(?:DOB|date of birth)[\s:]*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", re.IGNORECASE), "[REDACTED_DOB]"),
    (re.compile(r"\b(?:\+1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"), "[REDACTED_PHONE]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b(?:John|Jane|Maria|Robert|Sarah|Michael|David|Emily)\s+[A-Z][a-z]+\b"), "[REDACTED_NAME]"),
]


def redact_for_trace(val):
    if isinstance(val, str):
        out = val
        for pat, repl in _REDACT_PATTERNS:
            out = pat.sub(repl, out)
        return out[:400]
    if isinstance(val, (int, float, bool)) or val is None:
        return val
    return redact_for_trace(json.dumps(val, default=str))


def estimate_cost(prompt_tokens: int, completion_tokens: int) -> float:
    return (prompt_tokens * INPUT_PRICE_PER_1M + completion_tokens * OUTPUT_PRICE_PER_1M) / 1_000_000.0


@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_id: str | None
    name: str
    kind: str
    start_ns: int
    end_ns: int = 0
    status: str = "OK"
    status_message: str = ""
    attributes: dict = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        return (self.end_ns - self.start_ns) / 1e6

    def set(self, key: str, value) -> None:
        self.attributes[key] = redact_for_trace(value)

    def set_many(self, mapping: dict) -> None:
        for k, v in mapping.items():
            self.set(k, v)

    def mark_error(self, message: str) -> None:
        self.status = "ERROR"
        self.status_message = redact_for_trace(message)

    def to_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "name": self.name,
            "kind": self.kind,
            "duration_ms": round(self.duration_ms, 4),
            "status": self.status,
            "status_message": self.status_message,
            "attributes": self.attributes,
        }


class AgentTracer:
    def __init__(self):
        self.spans: list[Span] = []
        self._stack: list[Span] = []
        self._counter = 0

    def _next_id(self, prefix: str) -> str:
        self._counter += 1
        raw = f"{prefix}-{self._counter}-{time.perf_counter_ns()}"
        return hashlib.sha256(raw.encode()).hexdigest()[:12]

    @contextmanager
    def span(self, name: str, kind: str, trace_id: str | None = None, **attrs):
        assert kind in SPAN_KINDS, f"Invalid span kind: {kind}"
        parent = self._stack[-1] if self._stack else None
        tid = trace_id or (parent.trace_id if parent else self._next_id("tr"))
        sp = Span(
            trace_id=tid,
            span_id=self._next_id("sp"),
            parent_id=parent.span_id if parent else None,
            name=name,
            kind=kind,
            start_ns=time.perf_counter_ns(),
        )
        sp.set_many(attrs)
        self._stack.append(sp)
        try:
            yield sp
        except Exception as exc:
            sp.mark_error(f"{type(exc).__name__}: {exc}")
            raise
        finally:
            sp.end_ns = time.perf_counter_ns()
            self._stack.pop()
            self.spans.append(sp)

    def export_jsonl(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for sp in self.spans:
                f.write(json.dumps(sp.to_dict()) + "\n")

    def export_csv(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fieldnames = [
            "trace_id",
            "span_id",
            "parent_id",
            "pipeline",
            "query_id",
            "name",
            "kind",
            "duration_ms",
            "status",
            "status_message",
            "tool_name",
            "step",
            "validation_status",
            "blocked_reason",
            "prompt_tokens",
            "completion_tokens",
            "cost_usd",
        ]
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for sp in self.spans:
                a = sp.attributes
                w.writerow(
                    {
                        "trace_id": sp.trace_id,
                        "span_id": sp.span_id,
                        "parent_id": sp.parent_id or "",
                        "pipeline": a.get("pipeline", ""),
                        "query_id": a.get("query_id", ""),
                        "name": sp.name,
                        "kind": sp.kind,
                        "duration_ms": round(sp.duration_ms, 4),
                        "status": sp.status,
                        "status_message": sp.status_message,
                        "tool_name": a.get("tool.name", ""),
                        "step": a.get("react.step", ""),
                        "validation_status": a.get("validation.status", ""),
                        "blocked_reason": a.get("guard.blocked_reason", ""),
                        "prompt_tokens": a.get("llm.token_count.prompt", 0),
                        "completion_tokens": a.get("llm.token_count.completion", 0),
                        "cost_usd": a.get("llm.cost.total", 0.0),
                    }
                )
