"""Day 68: lightweight OpenInference-style tracer and a tamper-evident audit hash chain."""
from __future__ import annotations

import hashlib
import json
import time


class Tracer:
    def __init__(self):
        self.spans: list[dict] = []

    def span(self, trace_id: str, name: str, kind: str, latency_ms: float, status: str = "OK", **attrs):
        self.spans.append({"trace_id": trace_id, "span_id": f"{trace_id}-S{len(self.spans) + 1:05d}",
                           "name": name, "openinference.span.kind": kind,
                           "latency_ms": round(float(latency_ms), 2), "status": status, **attrs})


class AuditChain:
    """Append-only audit log where each entry stores the hash of the previous entry."""

    def __init__(self):
        self.entries: list[dict] = []
        self.prev = "0" * 64

    def append(self, **fields):
        entry = {"seq": len(self.entries) + 1, "prev_hash": self.prev, **fields}
        h = hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()
        entry["hash"] = h
        self.prev = h
        self.entries.append(entry)

    def verify(self) -> bool:
        prev = "0" * 64
        for e in self.entries:
            body = {k: v for k, v in e.items() if k != "hash"}
            if body["prev_hash"] != prev:
                return False
            if hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() != e["hash"]:
                return False
            prev = e["hash"]
        return True
