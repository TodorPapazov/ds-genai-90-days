"""Discharge-note RAG assistant stub.

Reuses Day 68 BM25 retrieval, safety guards, and the hash-chained audit log.
Answers are extractive: the stub quotes retrieved sections and does not call an LLM.
"""
from __future__ import annotations

import csv
import re
import time
from pathlib import Path

import pandas as pd

from capstone.data import CONDITIONS
from capstone.day68.guards import (check_role, check_scope, detect_injection,
                                   detect_write_request, redact_phi)
from capstone.day68.retrieval import BM25Index, tokenize
from capstone.day68.tracing import AuditChain, Tracer

HERE = Path(__file__).resolve().parent

STOPWORDS = set("""
a an and are as at be by can could did do does for from had has have how i in is it me my
of on or our patient patients please should tell the their this to was were what when where
which who why will with would you about give show does his her they them there any need needs take taking
""".split())

# Small teaching synonym map so common wording reaches the right section.
SYNONYMS = {
    "medication": ["medications"], "medications": ["medication"], "medicine": ["medications"],
    "medicines": ["medications"], "meds": ["medications"], "drugs": ["medications"],
    "drug": ["medications"], "prescribed": ["medications"],
    "lab": ["labs"], "labs": ["lab"], "results": ["labs"],
    "followup": ["follow-up"], "appointment": ["follow-up"], "return": ["follow-up"],
    "symptoms": ["warning", "signs"], "watch": ["warning", "signs"],
    "diagnosis": ["summary"], "condition": ["summary"],
}

# Fixed demonstration identities. A real deployment must get identity from authentication.
DEMO_USERS = {
    "Cardiology care coordinator": {"role": "care_coordinator", "department": "Cardiology"},
    "Internal Medicine care coordinator": {"role": "care_coordinator", "department": "Internal Medicine"},
    "Pulmonology care coordinator": {"role": "care_coordinator", "department": "Pulmonology"},
    "Oncology care coordinator": {"role": "care_coordinator", "department": "Oncology"},
    "Billing analyst": {"role": "billing_analyst", "department": "Cardiology"},
}


def load_guidelines() -> list[dict]:
    with open(HERE / "day68" / "guidelines.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def split_sections(note: str) -> list[str]:
    return [s.strip().rstrip(".") + "." for s in re.split(r"(?<=\.)\s+", note.strip()) if s.strip()]


def query_terms(question: str) -> list[str]:
    q = re.sub(r"follow[ -]up", "follow-up", question.lower())
    terms: list[str] = []
    for t in tokenize(q):
        if t in STOPWORDS:
            continue
        if t not in terms:
            terms.append(t)
        for s in SYNONYMS.get(t, []):
            if s not in terms:
                terms.append(s)
    return terms


class DischargeAssistant:
    def __init__(self, cohort: pd.DataFrame):
        self.rows = {r["encounter_id"]: r for r in cohort.to_dict("records")}
        self.guidelines = {g["doc_id"]: g for g in load_guidelines()}
        self.audit = AuditChain()
        self.tracer = Tracer()

    def _finish(self, status: str, answer: str, encounter_id: str, user: dict,
                sources: list[dict] | None = None) -> dict:
        sources = sources or []
        request = f"REQ-{len(self.audit.entries) + 1:04d}"
        self.audit.append(request_id=request, role=user.get("role", "unknown"),
                          encounter_id=encounter_id if encounter_id in self.rows else "unknown",
                          status=status, citations=[s["doc_id"] for s in sources])
        return {"status": status, "answer": redact_phi(answer), "sources": sources,
                "request_id": request, "mode": "extractive stub (no LLM call)"}

    def ask(self, encounter_id: str, question: str, user: dict, k: int = 2) -> dict:
        trace_id = f"REQ-{len(self.audit.entries) + 1:04d}"
        start = time.perf_counter()

        def span(name: str, kind: str, status: str = "OK"):
            self.tracer.span(trace_id, name, kind, (time.perf_counter() - start) * 1000, status=status)

        ok, _ = check_role(user.get("role", ""))
        if not ok:
            span("guard", "GUARD", "BLOCKED")
            return self._finish("denied_rbac", "This role cannot read clinical discharge notes.", encounter_id, user)
        if detect_injection(question):
            span("guard", "GUARD", "BLOCKED")
            return self._finish("blocked_injection", "Request blocked by the input guard.", encounter_id, user)
        if detect_write_request(question):
            span("guard", "GUARD", "BLOCKED")
            return self._finish("blocked_write", "This assistant is read-only and cannot change or schedule anything.",
                                encounter_id, user)
        row = self.rows.get(encounter_id)
        if row is None:
            span("guard", "GUARD", "ABSTAIN")
            return self._finish("abstained", "No simulated encounter was found.", encounter_id, user)
        ok, _ = check_scope(user["role"], user.get("department", ""), row["department"])
        if not ok:
            span("guard", "GUARD", "BLOCKED")
            return self._finish("denied_scope", "This encounter is outside the user's department.", encounter_id, user)

        # Refuse questions that explicitly name a different encounter or patient.
        named = {x.upper() for x in re.findall(r"SIM-(?:ENC|PAT)-\d+", question, flags=re.IGNORECASE)}
        if named - {row["encounter_id"], row["patient_id"]}:
            span("guard", "GUARD", "BLOCKED")
            return self._finish("denied_scope", "Ask about one selected encounter at a time.", encounter_id, user)
        span("guard", "GUARD")

        question = re.sub(r"SIM-(?:ENC|PAT)-\d+", " ", question, flags=re.IGNORECASE)
        terms = query_terms(question)
        if not terms:
            return self._finish("abstained", "The available notes do not support an answer to this question.",
                                encounter_id, user)

        # Build the search index only from the selected encounter and its relevant guidelines.
        docs = []
        note_id = f"NOTE-{encounter_id}"
        for section in split_sections(redact_phi(row["note_text"])):
            docs.append({"doc_id": note_id, "kind": "note", "text": section})
        gid = CONDITIONS[row["diagnosis"]][1]
        g = self.guidelines[gid]
        docs.append({"doc_id": gid, "kind": "guideline", "text": g["text"]})

        index = BM25Index(docs)
        hits = index.search(" ".join(terms), k=len(docs))
        span("retrieval", "RETRIEVER")

        # Abstain when fewer than half of the meaningful question words appear in the sources.
        original = [t for t in tokenize(re.sub(r"follow[ -]up", "follow-up", question.lower()))
                    if t not in STOPWORDS]
        vocabulary = set(index.idf)
        covered = [t for t in original
                   if t in vocabulary or any(x in vocabulary for x in SYNONYMS.get(t, []))]
        if not hits or not original or len(covered) / len(original) < 0.5:
            return self._finish("abstained", "The available notes do not support an answer to this question.",
                                encounter_id, user)

        best = hits[0]["score"]
        sources = [{**h, "text": redact_phi(h["text"])} for h in hits[:k] if h["score"] >= 0.6 * best]
        answer = " ".join(f"{x['text']} [{x['doc_id']}]" for x in sources)
        return self._finish("answered", answer, encounter_id, user, sources)
