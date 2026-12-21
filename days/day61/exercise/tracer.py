# Day 61: Nested OpenInference-style tracer for supervisor -> specialist -> tool spans.
# Redacts PHI before storing or exporting spans to JSONL and CSV.
import csv
import json
import os
import time
import uuid
from contextlib import contextmanager
from typing import Any

from guards import redact_phi


class SpanRecorder:
    def __init__(self):
        self.spans: list[dict[str, Any]] = []
        self._stack: dict[str, list[str]] = {}

    def new_trace_id(self) -> str:
        return f"tr_{uuid.uuid4().hex[:12]}"

    @contextmanager
    def span(
        self,
        trace_id: str,
        name: str,
        span_kind: str,
        agent_role: str,
        attributes: dict[str, Any] | None = None,
    ):
        span_id = f"sp_{uuid.uuid4().hex[:10]}"
        stack = self._stack.setdefault(trace_id, [])
        parent_span_id = stack[-1] if stack else ""
        stack.append(span_id)
        t0 = time.perf_counter()
        record: dict[str, Any] = {
            "trace_id": trace_id,
            "span_id": span_id,
            "parent_span_id": parent_span_id,
            "name": name,
            "span_kind": span_kind,
            "agent_role": agent_role,
            "status": "OK",
            "tokens": 0,
            "attributes": self._sanitize_attrs(attributes or {}),
        }
        try:
            yield record
        except Exception as exc:
            record["status"] = f"ERROR:{type(exc).__name__}"
            raise
        finally:
            record["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            record["attributes"] = self._sanitize_attrs(record.get("attributes", {}))
            self.spans.append(record)
            stack.pop()

    def _sanitize_attrs(self, attrs: dict[str, Any]) -> dict[str, Any]:
        clean: dict[str, Any] = {}
        for k, v in attrs.items():
            if isinstance(v, str):
                clean[k] = redact_phi(v)[:240]
            elif isinstance(v, list):
                clean[k] = [redact_phi(str(x))[:120] for x in v[:10]]
            else:
                clean[k] = v
        return clean

    def export(self, out_dir: str) -> dict[str, Any]:
        os.makedirs(out_dir, exist_ok=True)
        jsonl_path = os.path.join(out_dir, "spans.jsonl")
        csv_path = os.path.join(out_dir, "spans.csv")

        with open(jsonl_path, "w", encoding="utf-8") as jf:
            for sp in self.spans:
                jf.write(json.dumps(sp, ensure_ascii=True) + "\n")

        fieldnames = [
            "trace_id",
            "span_id",
            "parent_span_id",
            "name",
            "span_kind",
            "agent_role",
            "status",
            "tokens",
            "latency_ms",
            "attributes_json",
        ]
        with open(csv_path, "w", encoding="utf-8", newline="") as cf:
            writer = csv.DictWriter(cf, fieldnames=fieldnames)
            writer.writeheader()
            for sp in self.spans:
                writer.writerow(
                    {
                        "trace_id": sp["trace_id"],
                        "span_id": sp["span_id"],
                        "parent_span_id": sp["parent_span_id"],
                        "name": sp["name"],
                        "span_kind": sp["span_kind"],
                        "agent_role": sp["agent_role"],
                        "status": sp["status"],
                        "tokens": sp["tokens"],
                        "latency_ms": sp["latency_ms"],
                        "attributes_json": json.dumps(sp["attributes"], ensure_ascii=True),
                    }
                )

        by_kind: dict[str, int] = {}
        trace_ids: set[str] = set()
        for sp in self.spans:
            by_kind[sp["span_kind"]] = by_kind.get(sp["span_kind"], 0) + 1
            trace_ids.add(sp["trace_id"])

        return {
            "total_traces": len(trace_ids),
            "total_spans": len(self.spans),
            "by_kind": by_kind,
            "jsonl_path": jsonl_path,
            "csv_path": csv_path,
        }
