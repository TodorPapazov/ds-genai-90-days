# Day 47: hybrid search building blocks. numpy only, no network.
#   BM25            keyword scoring (Okapi BM25, the same family Lucene, Elasticsearch and OpenSearch use)
#   minmax / zscore put two score scales on one scale, per query, before blending
#   blend           weighted sum: alpha * dense + (1 - alpha) * keyword   (alpha = 0 keyword only, 1 dense only)
#   rrf             Reciprocal Rank Fusion: sum of 1 / (k + rank) over the lists; uses ranks only, no scores
#   lexical_rerank  MOCK reranker (term and phrase overlap). A real reranker is a cross-encoder: see day47_hybrid.py
import math, re
from collections import Counter
import numpy as np

STOP = set("a an and the of in on at to for with from by is was were be been after before into then "
           "this that as or it its he she his her they their who what which when where why how did does do "
           "has had have patient".split())


def bm25_tokens(text):
    """Lowercase words and numbers. Keeps decimals whole ('4.8', '102.4') so lab values can match exactly.
    Tiny plural rule: 'units' -> 'unit'. No other stemming."""
    out = []
    for w in re.findall(r"\d+(?:\.\d+)?|[a-z]+", text.lower()):
        if w in STOP:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


class BM25:
    """score(q, d) = sum over query terms t of  idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avg_len))
    idf(t) = ln(1 + (N - n_t + 0.5) / (n_t + 0.5))   (always positive, the Lucene form)
    k1 controls how fast repeated words stop adding score (saturation); b controls the penalty for long chunks."""

    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b

    def fit(self, docs):
        self.docs = [Counter(bm25_tokens(d)) for d in docs]
        self.len = np.array([sum(c.values()) for c in self.docs], dtype=float)
        self.avg = float(self.len.mean()) if len(docs) else 0.0
        df = Counter(t for c in self.docs for t in c)
        N = len(docs)
        self.idf = {t: math.log(1 + (N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        self.postings = {}  # inverted index: term -> [(doc index, term frequency)]
        for i, c in enumerate(self.docs):
            for t, f in c.items():
                self.postings.setdefault(t, []).append((i, f))
        return self

    def score(self, query):
        s = np.zeros(len(self.docs))
        norm = self.k1 * (1 - self.b + self.b * self.len / max(self.avg, 1e-9))
        for t in set(bm25_tokens(query)):  # a word the corpus never saw scores 0 (no vocabulary, no match)
            for i, f in self.postings.get(t, []):
                s[i] += self.idf[t] * f * (self.k1 + 1) / (f + norm[i])
        return s

    def score_many(self, queries):
        return np.vstack([self.score(q) for q in queries])


def minmax(S):
    """Per row (one query): (s - min) / (max - min). Best = 1, worst = 0. A row with one value everywhere -> 0."""
    S = np.asarray(S, dtype=float)
    lo, hi = S.min(axis=-1, keepdims=True), S.max(axis=-1, keepdims=True)
    return np.where(hi > lo, (S - lo) / np.where(hi > lo, hi - lo, 1), 0.0)


def zscore(S):
    """Per row: (s - mean) / std. Keeps outliers large, so one very confident list can dominate."""
    S = np.asarray(S, dtype=float)
    sd = S.std(axis=-1, keepdims=True)
    return np.where(sd > 0, (S - S.mean(axis=-1, keepdims=True)) / np.where(sd > 0, sd, 1), 0.0)


def blend(dense, keyword, alpha=0.5, norm=minmax):
    """Weighted sum after normalizing each list per query. alpha is the DENSE weight."""
    return alpha * norm(dense) + (1 - alpha) * norm(keyword)


def ranks_of(S):
    """1-based rank of every item per row (1 = highest score). Ties keep the original order."""
    S = np.atleast_2d(S)
    order = np.argsort(-S, axis=1, kind="stable")
    R = np.empty_like(order)
    rows = np.arange(S.shape[0])[:, None]
    R[rows, order] = np.arange(1, S.shape[1] + 1)
    return R


def rrf(*score_mats, k=60, top=None):
    """Reciprocal Rank Fusion. Each list gives item d the amount 1 / (k + rank_d); items below `top` give 0.
    k = 60 is the value from the original paper (Cormack et al., 2009) and a common default."""
    out = 0.0
    for S in score_mats:
        R = ranks_of(S).astype(float)
        c = 1.0 / (k + R)
        if top is not None:
            c = np.where(R <= top, c, 0.0)
        out = out + c
    return out


def lexical_rerank(query, texts):
    """MOCK reranker, no model: share of query terms found in the text, plus a bonus for query word pairs (bigrams)
    that appear side by side. It reads the query and the chunk TOGETHER, like a cross-encoder, but it only
    understands spelling, not meaning. Returns one score per text."""
    q = bm25_tokens(query)
    qs, qb = set(q), set(zip(q, q[1:]))
    out = []
    for t in texts:
        d = bm25_tokens(t)
        ds, db = set(d), set(zip(d, d[1:]))
        cover = len(qs & ds) / max(len(qs), 1)
        pairs = len(qb & db) / max(len(qb), 1) if qb else 0.0
        out.append(cover + 0.5 * pairs)
    return np.array(out)


def rerank(order, scores):
    """Re-sort candidate indices `order` by new `scores` (same length), highest first, ties keep the old order."""
    order = np.asarray(order)
    return order[np.argsort(-np.asarray(scores, dtype=float), kind="stable")]
