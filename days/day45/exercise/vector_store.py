# Day 45: a tiny vector store and a tiny vector index, numpy only.
#   VectorStore  a "vector table": one row per note = id + metadata columns + an L2-normalized vector.
#                Exact (brute-force) search, metadata filters (pre or post), save/load, incremental add.
#   IVFIndex     an approximate nearest neighbor (ANN) index: k-means splits the vectors into nlist
#                partitions; a search only scans the nprobe partitions closest to the query.
# FAISS (pip install faiss-cpu) does the same jobs much faster in C++; day45_vector_search.py compares them.
import json, os
import numpy as np
import pandas as pd


def l2n(X):
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 1:
        X = X[None, :]
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def topk_from_scores(S, k):
    """Indices of the k largest scores per row, best first (argpartition, then sort only those k)."""
    k = min(k, S.shape[1])
    part = np.argpartition(-S, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(S, part, axis=1), axis=1, kind="stable")
    idx = np.take_along_axis(part, order, axis=1)
    return idx, np.take_along_axis(S, idx, axis=1)


class VectorStore:
    """Rows = notes. vectors: float32 (n, dim), unit length. meta: DataFrame with an 'id' column + any filters."""

    def __init__(self, dim):
        self.dim = dim
        self.vectors = np.zeros((0, dim), dtype=np.float32)
        self.meta = pd.DataFrame({"id": pd.Series(dtype="int64")})

    def __len__(self):
        return len(self.vectors)

    def add(self, ids, vectors, meta=None):
        """Incremental add: append rows. Re-adding an existing id raises (use upsert logic in real systems)."""
        V = l2n(vectors)
        if V.shape[1] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {V.shape[1]}")
        m = pd.DataFrame(meta if meta is not None else {}).reset_index(drop=True)
        m.insert(0, "id", np.asarray(ids, dtype=np.int64))
        if len(self.meta) and m["id"].isin(self.meta["id"]).any():
            raise ValueError("duplicate id")
        self.vectors = np.vstack([self.vectors, V])
        self.meta = pd.concat([self.meta, m], ignore_index=True) if len(self.meta) else m
        return self

    def search(self, q, k=5, where=None, mode="pre", oversample=1):
        """Exact cosine search. where: function(meta DataFrame) -> boolean mask.
        mode='pre'  : filter first, then rank only the matching rows (always k results if k rows match).
        mode='post' : rank everything, keep the top k*oversample, THEN filter (can return fewer than k)."""
        Q = l2n(q)
        if where is None:
            idx, sc = topk_from_scores(Q @ self.vectors.T, k)
            return self._rows(idx[0], sc[0])
        mask = np.asarray(where(self.meta), dtype=bool)
        if mode == "pre":
            rows = np.flatnonzero(mask)
            if len(rows) == 0:
                return self._rows([], [])
            idx, sc = topk_from_scores(Q @ self.vectors[rows].T, k)
            return self._rows(rows[idx[0]], sc[0])
        idx, sc = topk_from_scores(Q @ self.vectors.T, k * oversample)
        keep = mask[idx[0]]
        return self._rows(idx[0][keep][:k], sc[0][keep][:k])

    def _rows(self, idx, scores):
        out = self.meta.iloc[np.asarray(idx, dtype=int)].copy()
        out["score"] = np.round(np.asarray(scores, dtype=float), 4)
        return out.reset_index(drop=True)

    def save(self, folder):
        """Persist: vectors.npy (float32) + meta.parquet + a small manifest. Reload with VectorStore.load."""
        os.makedirs(folder, exist_ok=True)
        np.save(os.path.join(folder, "vectors.npy"), self.vectors)
        self.meta.to_parquet(os.path.join(folder, "meta.parquet"), index=False)
        json.dump({"dim": self.dim, "rows": len(self)}, open(os.path.join(folder, "manifest.json"), "w"))

    @classmethod
    def load(cls, folder):
        man = json.load(open(os.path.join(folder, "manifest.json")))
        s = cls(man["dim"])
        s.vectors = np.load(os.path.join(folder, "vectors.npy"))
        s.meta = pd.read_parquet(os.path.join(folder, "meta.parquet"))
        assert len(s.vectors) == len(s.meta) == man["rows"]
        return s


def kmeans(X, n_clusters, iters=10, seed=0):
    """Plain k-means on unit vectors (spherical: assign by highest dot product, re-normalize centers)."""
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), n_clusters, replace=False)].copy()
    for _ in range(iters):
        a = np.argmax(X @ C.T, axis=1)
        for c in range(n_clusters):
            pts = X[a == c]
            C[c] = pts.mean(0) if len(pts) else X[rng.integers(len(X))]
        C = l2n(C)
    return C


class IVFIndex:
    """Inverted file index. train(): k-means centroids. add(): put each vector in its nearest centroid's list.
    search(): score the query against the centroids, open the nprobe best lists, rank only those vectors."""

    def __init__(self, nlist=64, nprobe=4, seed=0):
        self.nlist, self.nprobe, self.seed = nlist, nprobe, seed
        self.centroids = None
        self.lists = []          # per partition: positions into self.vecs
        self.vecs = None

    def train(self, X, sample=20000, iters=10):
        X = l2n(X)
        rng = np.random.default_rng(self.seed)
        S = X[rng.choice(len(X), min(sample, len(X)), replace=False)]
        self.centroids = kmeans(S, self.nlist, iters, self.seed)
        self.vecs = np.zeros((0, X.shape[1]), dtype=np.float32)
        self.lists = [np.zeros(0, dtype=np.int64) for _ in range(self.nlist)]
        return self

    def add(self, X):
        """Incremental: no retraining. New vectors go to the nearest EXISTING centroid."""
        X = l2n(X)
        start = len(self.vecs)
        a = np.argmax(X @ self.centroids.T, axis=1)
        self.vecs = np.vstack([self.vecs, X])
        for c in np.unique(a):
            self.lists[c] = np.concatenate([self.lists[c], start + np.flatnonzero(a == c)])
        return self

    def search(self, Q, k=10, nprobe=None):
        Q = l2n(Q)
        nprobe = nprobe or self.nprobe
        probe = np.argsort(-(Q @ self.centroids.T), axis=1)[:, :nprobe]
        I = np.full((len(Q), k), -1, dtype=np.int64)
        D = np.full((len(Q), k), -np.inf, dtype=np.float32)
        for i in range(len(Q)):
            cand = np.concatenate([self.lists[c] for c in probe[i]])
            if len(cand) == 0:
                continue
            idx, sc = topk_from_scores(Q[i:i + 1] @ self.vecs[cand].T, k)
            I[i, :idx.shape[1]], D[i, :idx.shape[1]] = cand[idx[0]], sc[0]
        return D, I

    def list_sizes(self):
        return np.array([len(l) for l in self.lists])

    def save(self, path):
        np.savez(path, centroids=self.centroids, vecs=self.vecs, nlist=self.nlist, nprobe=self.nprobe,
                 assign=np.concatenate([np.full(len(l), c) for c, l in enumerate(self.lists)]),
                 pos=np.concatenate(self.lists))

    @classmethod
    def load(cls, path):
        z = np.load(path)
        ix = cls(int(z["nlist"]), int(z["nprobe"]))
        ix.centroids, ix.vecs = z["centroids"], z["vecs"]
        ix.lists = [z["pos"][z["assign"] == c] for c in range(ix.nlist)]
        return ix


def recall_vs_exact(I_ann, I_exact):
    """recall@k of an ANN result: share of the exact top k that the ANN also returned (order ignored)."""
    k = I_exact.shape[1]
    return float(np.mean([len(set(a[:k]) & set(e)) / k for a, e in zip(I_ann, I_exact)]))
