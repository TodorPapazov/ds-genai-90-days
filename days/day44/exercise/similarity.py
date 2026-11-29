# Day 44: similarity math and brute-force nearest-neighbor search with numpy only.
# Rows are vectors: docs has shape (n_docs, dim), queries has shape (n_queries, dim).
import numpy as np


def l2_normalize(X, eps=1e-12):
    """Scale every row to length 1. After this, dot product == cosine similarity."""
    X = np.asarray(X, dtype=np.float64)
    norms = np.linalg.norm(X, axis=-1, keepdims=True)
    return X / np.maximum(norms, eps)


def dot_scores(Q, D):
    """Raw dot product. Bigger = more similar, but long vectors (long notes) get bigger scores too."""
    return np.asarray(Q) @ np.asarray(D).T


def cosine_scores(Q, D):
    """Cosine similarity: the angle only, length ignored. Range -1..1 (0..1 for TF-IDF counts)."""
    return l2_normalize(Q) @ l2_normalize(D).T


def euclidean_dist(Q, D):
    """Straight-line distance. SMALLER = more similar. Uses |q-d|^2 = |q|^2 + |d|^2 - 2 q.d"""
    Q, D = np.asarray(Q, dtype=np.float64), np.asarray(D, dtype=np.float64)
    sq = (Q ** 2).sum(1)[:, None] + (D ** 2).sum(1)[None, :] - 2 * Q @ D.T
    return np.sqrt(np.maximum(sq, 0))


def top_k(Q, D, k=5, metric="cosine", exclude_self=False):
    """Brute force: score every doc for every query, then keep the k best. Returns (idx, scores).
    Fine for thousands of rows; a vector index (Day 45 onward) is for millions."""
    if metric == "cosine":
        S = cosine_scores(Q, D)
    elif metric == "dot":
        S = dot_scores(Q, D)
    elif metric == "euclidean":
        S = -euclidean_dist(Q, D)  # negate so that bigger is better for every metric
    else:
        raise ValueError(metric)
    S = np.array(S, dtype=np.float64)
    if exclude_self:  # note-to-note search: a note is always its own best match, so drop it
        np.fill_diagonal(S, -np.inf)
    idx = np.argsort(-S, axis=1, kind="stable")[:, :k]
    return idx, np.take_along_axis(S, idx, axis=1)


def precision_at_k(retrieved, relevant, k):
    """Share of the top k results that are relevant."""
    top = list(retrieved)[:k]
    return sum(1 for r in top if r in relevant) / k


def recall_at_k(retrieved, relevant, k):
    """Share of ALL relevant items that show up in the top k."""
    top = list(retrieved)[:k]
    return sum(1 for r in top if r in relevant) / max(1, len(relevant))


def pca_2d(X):
    """Project rows to 2D with PCA (numpy SVD on centered data). Returns (coords, explained share)."""
    X = np.asarray(X, dtype=np.float64)
    Xc = X - X.mean(0)
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    var = s ** 2
    return Xc @ Vt[:2].T, var[:2] / var.sum()
