# Day 46: rank chunks for each query and score the ranking. numpy only.
#   relevant chunk = from the labeled note AND contains the labeled key phrase (a fact cut in half does not count)
#   recall@k = share of queries with at least one relevant chunk in the top k
#   MRR@10   = mean of 1 / rank of the first relevant chunk (0 if none in the top 10)
import numpy as np


def is_relevant(chunk, q):
    return chunk["note_id"] == q["note_id"] and " ".join(q["key"].split()) in " ".join(chunk["text"].split())


def first_hit_ranks(S, chunks, queries, k=10, where=None):
    """S: (n_queries, n_chunks) similarity matrix. Returns the 1-based rank of the first relevant chunk per query
    (0 = not in the top k). where(chunk, q) -> bool is an optional PRE-filter on chunk metadata."""
    ranks = []
    for i, q in enumerate(queries):
        s = S[i].astype(float).copy()
        if where is not None:
            s[[not where(c, q) for c in chunks]] = -np.inf
        top = np.argsort(-s, kind="stable")[:k]
        r = next((j + 1 for j, t in enumerate(top) if np.isfinite(s[t]) and is_relevant(chunks[t], q)), 0)
        ranks.append(r)
    return np.array(ranks)


def recall_at(ranks, k):
    ranks = np.asarray(ranks)
    return float(np.mean((ranks > 0) & (ranks <= k)))


def mrr(ranks):
    ranks = np.asarray(ranks, dtype=float)
    return float(np.mean(np.where(ranks > 0, 1.0 / np.maximum(ranks, 1), 0.0)))


def scores(ranks):
    return {"recall@1": recall_at(ranks, 1), "recall@3": recall_at(ranks, 3), "recall@5": recall_at(ranks, 5), "mrr@10": mrr(ranks)}
