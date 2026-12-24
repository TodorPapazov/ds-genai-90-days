"""Day 64: structured JSON logging with correlation IDs and PHI redaction.

Every log line is one JSON object written to stdout, which containers collect.
Fields: timestamp, level, message, request_id, version, stage, plus safe extras.
Simulated identifiers (PAT_###, MRNs, SSNs, phone numbers, emails, dates) are
redacted before anything is written.
"""
from __future__ import annotations

import json
import re
import sys
import uuid
from datetime import datetime, timezone
from typing import IO

PHI_PATTERNS = [
    (re.compile(r"\bPAT_\d{3,}\b"), "[REDACTED_PATIENT_ID]"),
    (re.compile(r"\bMRN[:# ]*\d{5,}\b", re.IGNORECASE), "[REDACTED_MRN]"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    (re.compile(r"\b\d{3}[-. ]\d{3}[-. ]\d{4}\b"), "[REDACTED_PHONE]"),
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b(?!T)"), "[REDACTED_DATE]"),
    (re.compile(r"\b(?:patient name|name)\s*[:=]\s*[A-Z][a-z]+(?: [A-Z][a-z]+)+"), "name: [REDACTED_NAME]"),
]
PHI_DETECT = [
    re.compile(r"\bPAT_\d{3,}\b"),
    re.compile(r"\bMRN[:# ]*\d{5,}\b", re.IGNORECASE),
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    re.compile(r"\b\d{3}[-. ]\d{3}[-. ]\d{4}\b"),
    re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"),
]
SECRET_DETECT = re.compile(r"(api[_-]?key|password|secret|token)\s*[=:]\s*\S+", re.IGNORECASE)


def redact_phi(value):
    """Recursively redact PHI-like strings in strings, lists, and dicts."""
    if isinstance(value, str):
        for pat, repl in PHI_PATTERNS:
            value = pat.sub(repl, value)
        return value
    if isinstance(value, dict):
        return {k: redact_phi(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_phi(v) for v in value]
    return value


def contains_phi(text: str) -> bool:
    return any(p.search(text) for p in PHI_DETECT)


def contains_secret(text: str) -> bool:
    return bool(SECRET_DETECT.search(text))


def new_request_id(incoming: str | None = None) -> str:
    """Honor a caller-supplied X-Request-ID if it is short and safe, else create one."""
    if incoming and re.fullmatch(r"[A-Za-z0-9._-]{1,64}", incoming):
        return incoming
    return "req-" + uuid.uuid4().hex[:12]


class JsonLogger:
    def __init__(self, version: str, stage: str, stream: IO[str] | None = None, fixed_time: str | None = None):
        self.version = version
        self.stage = stage
        self.stream = stream if stream is not None else sys.stdout
        self.fixed_time = fixed_time
        self.records: list[dict] = []

    def log(self, level: str, message: str, request_id: str | None = None, **fields) -> dict:
        rec = {
            "timestamp": self.fixed_time or datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": level.upper(),
            "message": redact_phi(message),
            "request_id": request_id or "-",
            "version": self.version,
            "stage": self.stage,
        }
        for k, v in fields.items():
            rec[k] = redact_phi(v)
        line = json.dumps(rec, sort_keys=False)
        self.stream.write(line + "\n")
        self.records.append(rec)
        return rec

    def info(self, message: str, request_id: str | None = None, **fields):
        return self.log("INFO", message, request_id, **fields)

    def warning(self, message: str, request_id: str | None = None, **fields):
        return self.log("WARNING", message, request_id, **fields)

    def error(self, message: str, request_id: str | None = None, **fields):
        return self.log("ERROR", message, request_id, **fields)
