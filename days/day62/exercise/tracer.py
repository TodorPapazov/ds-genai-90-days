"""Nested OpenInference-style tracer with strict PHI redaction for Day 62."""

from __future__ import annotations

import csv
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PHI_PATTERNS = [
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    (re.compile(r"\bMRN-\d{6}\b"), "[REDACTED_MRN]"),
    (re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b"), "[REDACTED_DOB]"),
    (re.compile(r"\b555-01\d{2}-\d{4}\b"), "[REDACTED_PHONE]"),
    (re.compile(r"\b[a-zA-Z0-9._%+-]+@example\.test\b"), "[REDACTED_EMAIL]"),
]


def redact_phi_text(text: str) -> str:
    cleaned = text
    for pattern, repl in PHI_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    return cleaned


def contains_phi(text: str, patient_name: str | None = None) -> bool:
    for pattern, _ in PHI_PATTERNS:
        if pattern.search(text):
            return True
    if patient_name and patient_name in text:
        return True
    return False


@dataclass
class TraceSpan:
    trace_id: str
    span_id: str
    parent_span_id: str | None
    kind: str
    name: str
    pipeline: str
    status: str
    duration_ms: float
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        safe_attrs = {
            k: redact_phi_text(str(v)) if isinstance(v, str) else v
            for k, v in self.attributes.items()
        }
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id or "",
            "kind": self.kind,
            "name": self.name,
            "pipeline": self.pipeline,
            "status": self.status,
            "duration_ms": round(self.duration_ms, 4),
            "attributes": safe_attrs,
        }


class OpenInferenceTracer:
    def __init__(self) -> None:
        self.spans: list[TraceSpan] = []

    def new_trace_id(self, prefix: str = "tr") -> str:
        return f"{prefix}_{uuid.uuid4().hex[:10]}"

    def record_span(
        self,
        trace_id: str,
        parent_span_id: str | None,
        kind: str,
        name: str,
        pipeline: str,
        status: str,
        duration_ms: float,
        attributes: dict[str, Any] | None = None,
    ) -> str:
        span_id = f"sp_{uuid.uuid4().hex[:10]}"
        self.spans.append(
            TraceSpan(
                trace_id=trace_id,
                span_id=span_id,
                parent_span_id=parent_span_id,
                kind=kind,
                name=name,
                pipeline=pipeline,
                status=status,
                duration_ms=duration_ms,
                attributes=attributes or {},
            )
        )
        return span_id

    def export(self, out_dir: str | Path) -> tuple[Path, Path]:
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        jsonl_path = target / "spans.jsonl"
        csv_path = target / "spans.csv"

        with jsonl_path.open("w", encoding="utf-8") as fh:
            for sp in self.spans:
                fh.write(json.dumps(sp.to_dict()) + "\n")

        fieldnames = [
            "trace_id",
            "span_id",
            "parent_span_id",
            "kind",
            "name",
            "pipeline",
            "status",
            "duration_ms",
            "attributes_json",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for sp in self.spans:
                row = sp.to_dict()
                row["attributes_json"] = json.dumps(row.pop("attributes"), sort_keys=True)
                writer.writerow(row)
        return jsonl_path, csv_path

    def summary(self) -> dict[str, Any]:
        trace_ids = {sp.trace_id for sp in self.spans}
        by_kind: dict[str, int] = {}
        for sp in self.spans:
            by_kind[sp.kind] = by_kind.get(sp.kind, 0) + 1
        return {
            "total_traces": len(trace_ids),
            "total_spans": len(self.spans),
            "by_kind": by_kind,
        }


def now_ms() -> float:
    return time.perf_counter() * 1000.0
