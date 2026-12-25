"""Tamper-evident hash-chained audit trail for the Day 65 clinical discharge assistant.

Every event is one JSON line holding prev_hash and entry_hash = SHA-256(prev_hash + canonical JSON
of the entry without entry_hash). Records never contain raw PHI: only pseudonymous patient tokens
and field categories. verify_chain() detects modification, deletion, reordering, and insertion.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

GENESIS_HASH = "0" * 64


def canonical(obj: dict[str, Any]) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def compute_hash(entry_without_hash: dict[str, Any]) -> str:
    return hashlib.sha256(canonical(entry_without_hash).encode("utf-8")).hexdigest()


class AuditLog:
    def __init__(self) -> None:
        self.entries: list[dict[str, Any]] = []

    def append(self, event_type: str, **fields: Any) -> dict[str, Any]:
        prev = self.entries[-1]["entry_hash"] if self.entries else GENESIS_HASH
        entry = {"seq": len(self.entries) + 1, "event_type": event_type, **fields, "prev_hash": prev}
        entry.pop("entry_hash", None)
        entry["entry_hash"] = compute_hash(entry)
        self.entries.append(entry)
        return entry

    def write(self, path: Path) -> None:
        with Path(path).open("w", encoding="utf-8") as fh:
            for e in self.entries:
                fh.write(json.dumps(e, sort_keys=True) + "\n")


def read_chain(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def verify_chain(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Recompute every hash and link. Returns valid flag and the first problem found."""
    problems: list[dict[str, Any]] = []
    prev = GENESIS_HASH
    for i, e in enumerate(entries):
        body = {k: v for k, v in e.items() if k != "entry_hash"}
        if e.get("seq") != i + 1:
            problems.append({"index": i, "seq": e.get("seq"), "problem": "sequence_gap_or_reorder"})
        if e.get("prev_hash") != prev:
            problems.append({"index": i, "seq": e.get("seq"), "problem": "prev_hash_mismatch"})
        if compute_hash(body) != e.get("entry_hash"):
            problems.append({"index": i, "seq": e.get("seq"), "problem": "entry_hash_mismatch"})
        prev = e.get("entry_hash", "")
    return {"valid": not problems, "entries_checked": len(entries), "problems": problems,
            "first_problem": problems[0] if problems else None}


def naive_append_only_log(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Naive log: plain records with no hashes, so edits cannot be detected."""
    return [{"seq": i + 1, **ev} for i, ev in enumerate(events)]
