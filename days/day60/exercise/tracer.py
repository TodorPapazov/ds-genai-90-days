# Day 60: Nested OpenInference-style tracer with PHI redaction for memory, checkpoints, and HITL interrupts.
import csv
import hashlib
import json
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

from guards import redact_phi_text

SPAN_KINDS = {
    "AGENT_RUN",
    "MEMORY_READ",
    "MEMORY_WRITE",
    "TOOL",
    "GUARD",
    "CHECKPOINT_SAVE",
    "CHECKPOINT_LOAD",
    "HITL_INTERRUPT",
    "HITL_RESUME",
}


def redact_for_trace(val):
    if isinstance(val, str):
        return redact_phi_text(val)[:400]
    if isinstance(val, (int, float, bool)) or val is None:
        return val
    return redact_for_trace(json.dumps(val, default=str))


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

    def set_error(self, msg: str) -> None:
        self.status = "ERROR"
        self.status_message = redact_for_trace(msg)

    def to_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "name": self.name,
            "kind": self.kind,
            "duration_ms": round(self.duration_ms, 3),
            "status": self.status,
            "status_message": self.status_message,
            "attributes": self.attributes,
        }


class Tracer:
    def __init__(self):
        self.spans: list[Span] = []
        self._stack: list[Span] = []
        self._counter = 0

    def _new_id(self, prefix: str) -> str:
        self._counter += 1
        raw = f"{prefix}:{self._counter}:{time.time_ns()}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    @contextmanager
    def span(self, name: str, kind: str, **attrs):
        if kind not in SPAN_KINDS:
            raise ValueError(f"Unknown span kind: {kind}")
        parent = self._stack[-1] if self._stack else None
        trace_id = parent.trace_id if parent else self._new_id("trace")
        sp = Span(
            trace_id=trace_id,
            span_id=self._new_id("span"),
            parent_id=parent.span_id if parent else None,
            name=name,
            kind=kind,
            start_ns=time.time_ns(),
        )
        for k, v in attrs.items():
            sp.set(k, v)
        self._stack.append(sp)
        try:
            yield sp
        except Exception as exc:
            sp.set_error(str(exc))
            raise
        finally:
            sp.end_ns = time.time_ns()
            self._stack.pop()
            self.spans.append(sp)

    def export(self, out_dir: str) -> dict:
        os.makedirs(out_dir, exist_ok=True)
        jsonl_path = os.path.join(out_dir, "spans.jsonl")
        csv_path = os.path.join(out_dir, "spans.csv")

        with open(jsonl_path, "w", encoding="utf-8") as fj:
            for sp in self.spans:
                fj.write(json.dumps(sp.to_dict()) + "\n")

        with open(csv_path, "w", newline="", encoding="utf-8") as fc:
            writer = csv.DictWriter(
                fc,
                fieldnames=[
                    "trace_id",
                    "span_id",
                    "parent_id",
                    "name",
                    "kind",
                    "duration_ms",
                    "status",
                    "status_message",
                ],
            )
            writer.writeheader()
            for sp in self.spans:
                d = sp.to_dict()
                d.pop("attributes", None)
                writer.writerow(d)

        kind_counts = {}
        traces = set()
        for sp in self.spans:
            traces.add(sp.trace_id)
            kind_counts[sp.kind] = kind_counts.get(sp.kind, 0) + 1
        return {
            "total_traces": len(traces),
            "total_spans": len(self.spans),
            "kind_counts": kind_counts,
        }
