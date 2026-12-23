"""OpenInference-style tracing for the Day 63 serving API (PHI-redacted export)."""

from __future__ import annotations

import csv
import json
import time
import uuid
from pathlib import Path
from typing import Any

from privacy import redact_obj


class SpanTracer:
    def __init__(self, redact: bool = True) -> None:
        self.redact = redact
        self.spans: list[dict[str, Any]] = []

    def start_trace(self) -> str:
        return uuid.uuid4().hex

    def add_span(
        self,
        trace_id: str,
        name: str,
        kind: str,
        start: float,
        attributes: dict[str, Any] | None = None,
        parent_id: str | None = None,
        status: str = "OK",
        mode: str = "hardened",
    ) -> str:
        span_id = uuid.uuid4().hex[:16]
        end = time.perf_counter()
        attrs = attributes or {}
        if self.redact:
            attrs = redact_obj(attrs)
        self.spans.append(
            {
                "trace_id": trace_id,
                "span_id": span_id,
                "parent_id": parent_id or "",
                "name": name,
                "openinference.span.kind": kind,
                "serving_mode": mode,
                "status": status,
                "duration_ms": round((end - start) * 1000, 3),
                "attributes": attrs,
            }
        )
        return span_id

    def export(self, out_dir: Path) -> tuple[int, int]:
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "spans.jsonl").open("w", encoding="utf-8") as fh:
            for s in self.spans:
                fh.write(json.dumps(s, ensure_ascii=True) + "\n")
        fields = [
            "trace_id", "span_id", "parent_id", "name", "openinference.span.kind",
            "serving_mode", "status", "duration_ms", "attributes",
        ]
        with (out_dir / "spans.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            for s in self.spans:
                row = dict(s)
                row["attributes"] = json.dumps(s["attributes"], ensure_ascii=True)
                w.writerow(row)
        traces = len({s["trace_id"] for s in self.spans})
        return traces, len(self.spans)
