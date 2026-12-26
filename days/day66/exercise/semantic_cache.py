"""Day 66: lightweight deterministic semantic cache with TTL and PHI-scope isolation.

Similarity: TF-IDF weighted word unigrams + bigrams, cosine similarity (pure Python).
Patient identifiers (SIM-PAT-###) are removed from the similarity text and instead become part
of the cache scope, so two patients with identical wording are never compared.

Isolation rules:
- Scope = (department, patient_id) for patient-specific queries, (department, GENERAL) otherwise.
- A lookup only searches entries in the same scope, so patient-specific PHI answers are never
  served across patients or across departments.
- Entries expire after ttl_minutes; expired entries are skipped and purged.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

PATIENT_RE = re.compile(r"sim-pat-\d{3}", re.IGNORECASE)
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "do", "does", "did", "i", "my", "me", "to", "of",
    "for", "in", "on", "at", "can", "could", "you", "please", "what", "how", "when", "where", "who",
    "it", "be", "and", "or", "um", "so", "pls", "help", "hey", "team", "quick", "q", "thx", "asap",
    "tell", "should", "would", "there",
}
GENERAL = "GENERAL"


def normalize(text: str) -> List[str]:
    t = PATIENT_RE.sub(" ", text.lower())
    t = t.replace("-", " ")
    toks = re.findall(r"[a-z0-9]+", t)
    return [w for w in toks if w not in STOPWORDS]


def features(text: str) -> Counter:
    toks = normalize(text)
    feats = Counter(toks)
    feats.update(f"{a}_{b}" for a, b in zip(toks, toks[1:]))
    return feats


def scope_of(department: str, patient_id: Optional[str]) -> Tuple[str, str]:
    return (department, patient_id if patient_id else GENERAL)


@dataclass
class CacheEntry:
    entry_id: str
    scope: Tuple[str, str]
    text: str
    vector: Dict[str, float]
    stored_minute: int
    answer_tier: str
    quality: float
    red_flag_ok: bool
    intent_id: str
    source_query_id: str
    hits: int = 0


@dataclass
class CacheLookup:
    hit: bool
    entry: Optional[CacheEntry] = None
    similarity: float = 0.0
    reason: str = ""
    bypassed_phi_candidates: int = 0   # similar entries in other scopes that were NOT eligible


class SemanticCache:
    def __init__(self, threshold: float = 0.72, ttl_minutes: int = 720):
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        self.threshold = threshold
        self.ttl_minutes = ttl_minutes
        self.entries: List[CacheEntry] = []
        self.df: Counter = Counter()
        self.n_docs = 0
        self.events: List[dict] = []

    # ---- vectorization -------------------------------------------------
    def _idf(self, term: str) -> float:
        return math.log((1 + self.n_docs) / (1 + self.df.get(term, 0))) + 1.0

    def _vector(self, text: str) -> Dict[str, float]:
        feats = features(text)
        vec = {t: (1 + math.log(c)) * self._idf(t) for t, c in feats.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    @staticmethod
    def cosine(a: Dict[str, float], b: Dict[str, float]) -> float:
        if len(b) < len(a):
            a, b = b, a
        return sum(v * b.get(t, 0.0) for t, v in a.items())

    # ---- API -----------------------------------------------------------
    def _expired(self, e: CacheEntry, minute: int) -> bool:
        return minute - e.stored_minute > self.ttl_minutes

    def lookup(self, text: str, department: str, patient_id: Optional[str], minute: int) -> CacheLookup:
        scope = scope_of(department, patient_id)
        qv = self._vector(text)
        best: Optional[CacheEntry] = None
        best_sim = 0.0
        bypassed = 0
        expired_seen = 0
        for e in self.entries:
            sim = self.cosine(qv, e.vector)
            if e.scope != scope:
                if sim >= self.threshold:
                    bypassed += 1
                continue
            if self._expired(e, minute):
                if sim >= self.threshold:
                    expired_seen += 1
                continue
            if sim > best_sim:
                best, best_sim = e, sim
        if best is not None and best_sim >= self.threshold:
            best.hits += 1
            res = CacheLookup(True, best, round(best_sim, 4), "hit", bypassed)
        else:
            reason = "miss_expired" if expired_seen else ("miss_scope_isolated" if bypassed else "miss")
            res = CacheLookup(False, None, round(best_sim, 4), reason, bypassed)
        self.events.append({
            "minute": minute, "department": department, "scope_patient": scope[1],
            "result": res.reason, "similarity": res.similarity,
            "matched_entry": best.entry_id if res.hit else None,
            "cross_scope_similar_candidates_blocked": bypassed,
        })
        return res

    def store(self, text: str, department: str, patient_id: Optional[str], minute: int, answer_tier: str,
              quality: float, red_flag_ok: bool, intent_id: str, source_query_id: str) -> CacheEntry:
        feats = features(text)
        self.n_docs += 1
        for t in feats:
            self.df[t] += 1
        e = CacheEntry(
            entry_id=f"C{len(self.entries) + 1:03d}", scope=scope_of(department, patient_id), text=text,
            vector={}, stored_minute=minute, answer_tier=answer_tier, quality=quality,
            red_flag_ok=red_flag_ok, intent_id=intent_id, source_query_id=source_query_id,
        )
        self.entries.append(e)
        # refresh vectors because IDF changes as the corpus grows (deterministic)
        for x in self.entries:
            x.vector = self._vector(x.text)
        return e

    def invalidate_scope(self, department: str, patient_id: Optional[str]) -> int:
        scope = scope_of(department, patient_id)
        before = len(self.entries)
        self.entries = [e for e in self.entries if e.scope != scope]
        return before - len(self.entries)

    def invalidate_entry(self, entry_id: str) -> bool:
        before = len(self.entries)
        self.entries = [e for e in self.entries if e.entry_id != entry_id]
        return len(self.entries) < before

    def purge_expired(self, minute: int) -> int:
        before = len(self.entries)
        self.entries = [e for e in self.entries if not self._expired(e, minute)]
        return before - len(self.entries)

    def stats(self) -> Dict[str, int]:
        return {
            "entries": len(self.entries),
            "lookups": len(self.events),
            "hits": sum(1 for e in self.events if e["result"] == "hit"),
        }
