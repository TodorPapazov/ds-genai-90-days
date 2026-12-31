"""Day 68: BM25 retrieval over simulated discharge notes and guideline chunks.

Each discharge note is one chunk (doc_id NOTE-SIM-PAT-###) and each guideline is one chunk.
A stale index (quality drift on simulated day 6) drops the structured fields from note chunks,
so retrieved notes no longer contain medications, labs, or follow-up details.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import pandas as pd

TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class BM25Index:
    def __init__(self, docs: list[dict], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1, self.b = k1, b
        self.tokens = [tokenize(d["text"]) for d in docs]
        self.lens = [len(t) for t in self.tokens]
        self.avgdl = sum(self.lens) / max(1, len(self.lens))
        self.tf = [Counter(t) for t in self.tokens]
        df = Counter()
        for t in self.tokens:
            df.update(set(t))
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def search(self, query: str, k: int = 3) -> list[dict]:
        q = tokenize(query)
        scores = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            for w in q:
                if w not in tf:
                    continue
                f = tf[w]
                s += self.idf.get(w, 0.0) * f * (self.k1 + 1) / (
                    f + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avgdl))
            scores.append(s)
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], self.docs[i]["doc_id"]))[:k]
        return [{**self.docs[i], "score": round(scores[i], 4)} for i in order if scores[i] > 0]


def _stale_note(note: str) -> str:
    # Simulated stale index: the refresh job stopped copying structured sections.
    parts = [s for s in note.split(". ") if not s.startswith(("Discharge medications", "Labs at discharge", "Follow-up:"))]
    return ". ".join(parts)


def build_index(patients: pd.DataFrame, guidelines: list[dict], stale: bool = False) -> BM25Index:
    docs = []
    for _, p in patients.iterrows():
        text = _stale_note(p["note_text"]) if stale else p["note_text"]
        docs.append({"doc_id": f"NOTE-{p['patient_id']}", "patient_id": p["patient_id"],
                     "department": p["department"], "kind": "note", "text": text})
    for g in guidelines:
        docs.append({"doc_id": g["doc_id"], "patient_id": "", "department": "ALL", "kind": "guideline",
                     "text": g["text"]})
    return BM25Index(docs)
