# Day 45: Vector search: a vector table with metadata, exact vs IVF and HNSW indexes, recall vs latency, pre vs post filtering on simulated clinical notes

## Concept
Day 44 searched 40 note vectors by scoring the question against every note. Today: where the vectors live, and how search keeps working at 40,000. A vector table has one row per note: id, metadata columns (topic, note_date, unit) and the embedding. Exact (brute-force) search scores every row, sorts and keeps the top k; it is always right, but time grows with N. An ANN index (approximate nearest neighbors) looks at only part of the data. IVF splits the vectors into nlist k-means partitions and scans only the nprobe nearest; HNSW walks a graph of neighbors. Both are faster and can miss some true neighbors, so you report recall@k vs exact. Filters: a pre-filter (WHERE first, then rank) always returns k matching rows; a post-filter (rank, then WHERE) can return almost nothing when the filter is rare. Persistence: save vectors + metadata (npy + parquet) and the index; add new rows later, and retrain an IVF index when new data looks different. Exercise: the 40 Day 44 snippets in a numpy store and a DuckDB FLOAT[384] table, then 40,000 synthetic vectors to compare numpy brute force, a hand-built numpy IVF, and FAISS Flat / IVF / HNSW. Lesson-box run (1 CPU thread): exact 2.10 ms per query; FAISS IVF (nprobe 8 of 200) 0.16 ms with recall@10 0.91; HNSW 0.22 ms, recall 0.86. A rare filter (1.8% of rows): pre-filter 10 of 10 results, post-filter on the top 10 only 0.17. A new topic added to IVF without retraining: recall 0.31; rebuilt 0.87. No Snowflake query was run (no connection on the lesson box); the SQL (VECTOR(FLOAT, 768), AI_EMBED, VECTOR_COSINE_SIMILARITY ... ORDER BY ... LIMIT) is for you to run in Snowsight. Next: Day 46, embeddings in Cortex vs a local model, and chunking choices for longer notes.

## Key numbers
- **Data:** 40 simulated clinical snippets from Day 44 with simulated note_date and unit; 40,000 synthetic 384-dim vectors built around them (noisy on purpose); 200 held-out query vectors
- **Vector table (40 notes):** numpy store and DuckDB FLOAT[384] table gave the same query 1 top 5: True; P@5 0.85 (MiniLM, same as Day 44)
- **Exact, N = 40,000:** numpy brute force 2.10 ms per query (one query at a time, 1 thread), recall 1.00
- **IVF, nlist 200, nprobe 8:** about 5% of rows scanned; numpy 0.52 ms, recall@10 0.90; FAISS 0.16 ms, recall@10 0.91
- **HNSW (FAISS, M 32, efSearch 64):** 0.22 ms, recall@10 0.86; build 8.8 s
- **nprobe sweep (FAISS):** nprobe 1: recall 0.45, 0.05 ms; nprobe 32: recall 0.975, 0.48 ms
- **Latency vs N (exact):** 0.048 ms at 1k, 2.06 ms at 40k
- **Filter (ICU, date >= 2026-09-01):** 1.8% of rows; pre-filter 10 of 10; post-filter top 10: 0.17; top 100: 1.64; top 500: 6.17
- **Persistence and adds:** vectors.npy + meta.parquet 62 MB, identical results after reload (numpy IVF and FAISS write_index too); new topic without retraining recall 0.31 vs rebuilt 0.87
- **Snowflake estimate (not run):** 40,000 notes x about 30 tokens = 1.2M tokens, about 0.036 AI credits (arctic-embed-m-v1.5, 0.03 per 1M) plus X-Small warehouse time

## Why it matters for healthcare data science jobs
Gen AI and data science postings in healthcare often mention vector databases, semantic search or RAG. Underneath, that is a table of vectors with metadata and a search that has to stay fast and correct as the data grows. Today covers the parts you can explain and test: storing vectors next to the columns people filter on (unit, date, topic), the difference between exact and approximate search, how to measure what an index costs you in recall, why filtering after ranking fails for rare slices like one unit in one quarter, and when an index needs rebuilding. After you run it, you can honestly say you built a small vector store and an IVF index in numpy, compared them with FAISS on 40,000 synthetic vectors, and measured recall, latency and filter behavior. It is a learning project on simulated data, not production experience.

## Docs checked (Nov 30, 2026)
- Snowflake vector data types (VECTOR(FLOAT|INT, dim), max 4096; load as ARRAY and cast; no bind variables): https://docs.snowflake.com/en/sql-reference/data-types-vector
- Snowflake AI_EMBED: https://docs.snowflake.com/en/sql-reference/functions/ai_embed
- Snowflake VECTOR_COSINE_SIMILARITY: https://docs.snowflake.com/en/sql-reference/functions/vector_cosine_similarity
- Snowflake Service Consumption Table (AI_EMBED snowflake-arctic-embed-m-v1.5: 0.03 AI Credits per 1M input tokens): https://www.snowflake.com/legal-files/CreditConsumptionTable.pdf
- FAISS (IndexFlatIP, IndexIVFFlat, IndexHNSWFlat, write_index/read_index): https://github.com/facebookresearch/faiss/wiki
- DuckDB array functions (array_cosine_similarity on FLOAT[n]): https://duckdb.org/docs/stable/sql/functions/array
- Versions on the lesson box: numpy 2.5.5, pandas 3.0.6, duckdb 2.0.1, pyarrow 26.0.1, faiss-cpu 1.16.0, sentence-transformers 6.3.0, torch 2.15.0 (CPU), pytest 9.2.0, Python 3.13.
- Uncertain: hnswlib did not build on the lesson box, so HNSW was tested only through FAISS. Credit rates change; check the consumption table before running.

## Hands-on (60-90 min)
- [ ] pip install -r requirements.txt in conda env ds90. Copy the Day 45 exercise files, including tests/ and .gitignore, into day45/. Optional: pip install faiss-cpu.
- [ ] Read vector_store.py (snippet 1): VectorStore.add, search with mode="pre" and "post", save/load, then IVFIndex. What can mode="post" return that pre cannot?
- [ ] python day45_vector_search.py --n 10000 --no-faiss (numpy + DuckDB only). Section 1: does the DuckDB SQL give the same top 5 as numpy?
- [ ] Full run: python day45_vector_search.py. Section 3: write down ms per query and recall@10 for each method.
- [ ] Section 4: which nprobe first reaches recall 0.95, and what share of rows did it scan?
- [ ] Section 5: at what N does IVF beat brute force on your laptop? (Lesson box: from about 5k.)
- [ ] Section 6: why does post-filtering the top 10 return almost nothing when 1.8% of rows match? Compare with over-fetching 100 and 500.
- [ ] Section 7: recall on the new topic without retraining vs rebuilt. Write one sentence on when you would retrain.
- [ ] Your turn: set HNSW efSearch to 128 in faiss_indexes and rerun. What happens to recall and ms?
- [ ] pytest -q (7 passed). Add a test: an IVF index with nprobe = nlist returns the exact top 10 on a new random data set.
- [ ] Optional, Snowsight: run snowflake_vector_note.md (snippet 5) on DS90_XS (X-Small, auto-suspend 60). Note the credits used.
- [ ] Fill in 'My results' in day45/README.md, check git status (no note_store/, notes.duckdb, results_*.csv), then commit and push (snippet 6).

## Code
Exercise files: `exercise/vector_store.py`, `exercise/day45_vector_search.py`, `exercise/tests/test_vector_store.py`, `exercise/similarity.py`, `exercise/embedders.py`, `exercise/clinical_snippets.csv`, `exercise/similarity_queries.csv`, `exercise/pytest.ini`, `exercise/vector_card.json`, `exercise/requirements.txt`, `exercise/snowflake_vector_note.md`, `exercise/.gitignore`, `exercise/run_output.txt`, `exercise/README.md`.

### 1. A vector table and an IVF index in numpy (vector_store.py)
```python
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
```

### 2. The full experiment: DuckDB table, 40k vectors, exact vs IVF vs FAISS, filters, persistence (Python)
```python
# Day 45: vector search on SIMULATED clinical notes: store vectors in a table, then search them fast.
#   python day45_vector_search.py                 full run: 40 real snippets + 40,000 synthetic vectors
#   python day45_vector_search.py --n 10000       smaller synthetic set (faster)
#   python day45_vector_search.py --no-faiss      numpy only (skip the FAISS comparison)
# Embeds the 40 Day 44 snippets with all-MiniLM-L6-v2 if sentence-transformers is installed, else TF-IDF.
# Writes vector_card.json (summary numbers), results_latency.csv, note_store/ and notes.duckdb.
import os
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(v, "1")   # one CPU thread for every method, so the timings compare fairly
import argparse, csv, json, shutil, time
import numpy as np
import pandas as pd
import embedders as E
from similarity import precision_at_k
from vector_store import IVFIndex, VectorStore, l2n, recall_vs_exact, topk_from_scores

try:
    import faiss
    faiss.omp_set_num_threads(1)
except ImportError:
    faiss = None

UNITS = ["Cardiology 4W", "Pulmonary 5E", "Medicine 6N", "Ortho 3S", "ICU", "Med-Surg 7W"]
HOME_UNIT = {"heart_failure": 0, "afib": 0, "copd": 1, "pneumonia": 1, "diabetes": 2, "hip_replacement": 3,
             "sepsis_uti": 4, "cellulitis": 5}
SNOW_CREDITS_PER_M = 0.03   # AI_EMBED snowflake-arctic-embed-m-v1.5, AI Credits per 1M tokens (Nov 2026 table)
K = 10


def sim_meta(topics, rng):
    """Simulated metadata: a note date in 2025-01-01..2026-11-30 and a hospital unit (60% the topic's home unit)."""
    days = rng.integers(0, (pd.Timestamp("2026-11-30") - pd.Timestamp("2025-01-01")).days + 1, len(topics))
    dates = (pd.Timestamp("2025-01-01") + pd.to_timedelta(days, unit="D")).date
    home = np.array([HOME_UNIT[t] for t in topics])
    unit = np.where(rng.random(len(topics)) < 0.6, home, rng.integers(0, len(UNITS), len(topics)))
    return pd.DataFrame({"topic": topics, "note_date": pd.to_datetime(dates), "unit": [UNITS[u] for u in unit]})


def synth(B, n, rng, sub_per_base=25, spread=(1.5, 1.2)):
    """n synthetic vectors near the real note vectors B: base note -> sub-center -> point, with Gaussian noise.
    Returns (vectors, base index of each row). The structure is made up; only the shapes are realistic.
    The noise is set high on purpose so neighbors overlap across topics and the ANN trade-offs are visible."""
    d = B.shape[1]
    subs = l2n(np.repeat(B, sub_per_base, 0) + spread[0] * rng.standard_normal((len(B) * sub_per_base, d)) / np.sqrt(d))
    pick = rng.integers(0, len(subs), n)
    X = l2n(subs[pick] + spread[1] * rng.standard_normal((n, d)) / np.sqrt(d))
    return X, pick // sub_per_base


def one_by_one(search, Q):
    """Latency the way a search box sees it: one query at a time. Returns (stacked ids, seconds per query)."""
    t0 = time.perf_counter()
    I = np.vstack([search(Q[i:i + 1]) for i in range(len(Q))])
    return I, (time.perf_counter() - t0) / len(Q)


def n_partitions(n):
    return max(4, min(int(round(np.sqrt(n))), n // 39))   # about sqrt(N); FAISS wants 39+ training points each


def exact(Q, X, k=K):
    return topk_from_scores(Q @ X.T, k)[0]


def faiss_indexes(X, nlist, nprobe=8, M=32, ef=64):
    d, out = X.shape[1], {}
    t0 = time.perf_counter(); flat = faiss.IndexFlatIP(d); flat.add(X); out["faiss Flat (exact)"] = (flat, time.perf_counter() - t0)
    t0 = time.perf_counter()
    ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(d), d, nlist, faiss.METRIC_INNER_PRODUCT)
    ivf.train(X); ivf.add(X); ivf.nprobe = nprobe
    out["faiss IVF"] = (ivf, time.perf_counter() - t0)
    t0 = time.perf_counter()
    hn = faiss.IndexHNSWFlat(d, M, faiss.METRIC_INNER_PRODUCT); hn.hnsw.efConstruction = 80; hn.add(X); hn.hnsw.efSearch = ef
    out["faiss HNSW"] = (hn, time.perf_counter() - t0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40000)
    ap.add_argument("--embedder", default="auto", choices=["auto", "st", "tfidf"])
    ap.add_argument("--no-faiss", action="store_true")
    a = ap.parse_args()
    use_faiss = faiss is not None and not a.no_faiss
    card = {"n": a.n, "k": K, "faiss": faiss.__version__ if use_faiss else None}

    # ---- 1. A vector table for the 40 real (simulated) notes -------------------------------------------
    notes = list(csv.DictReader(open("clinical_snippets.csv")))
    qs = list(csv.DictReader(open("similarity_queries.csv")))
    texts = [n["note_text"] for n in notes]
    name = a.embedder
    if name == "auto":
        try:
            import sentence_transformers  # noqa: F401
            name = "st"
        except ImportError:
            name = "tfidf"
    emb = E.make(name, texts)
    D, Q8 = l2n(emb.embed(texts)), l2n(emb.embed([q["query_text"] for q in qs]))
    dim = D.shape[1]
    rng = np.random.default_rng(45)
    meta = sim_meta([n["topic"] for n in notes], rng)
    meta["note_text"] = texts
    ids = [int(n["note_id"]) for n in notes]
    store = VectorStore(dim).add(ids, D, meta)
    print(f"== 1. Vector table: {len(store)} notes x {dim} dims ({name}), float32, with metadata columns ==")
    print("  " + store.meta.drop(columns="note_text").head(3).to_string(index=False).replace("\n", "\n  "))
    p5 = np.mean([precision_at_k(list(store.search(Q8[i], 5)["id"]), {int(x) for x in q["relevant_note_ids"].split()}, 5)
                  for i, q in enumerate(qs)])
    print(f"  P@5 on the 8 labeled queries, searched through the store: {p5:.2f} (same vectors as Day 44)")
    card["real"] = {"embedder": name, "dim": dim, "p@5": round(float(p5), 3)}

    import duckdb
    if os.path.exists("notes.duckdb"):
        os.remove("notes.duckdb")
    con = duckdb.connect("notes.duckdb")
    df = store.meta.rename(columns={"id": "note_id"}).copy()
    df["emb"] = list(store.vectors)
    con.execute(f"CREATE TABLE note_vecs (note_id INTEGER, topic VARCHAR, note_date DATE, unit VARCHAR, "
                f"note_text VARCHAR, emb FLOAT[{dim}])")
    con.execute(f"INSERT INTO note_vecs SELECT note_id, topic, note_date::DATE, unit, note_text, emb::FLOAT[{dim}] FROM df")
    sql = (f"SELECT note_id, topic, unit, round(array_cosine_similarity(emb, $q::FLOAT[{dim}]), 3) AS cos "
           "FROM note_vecs {where} ORDER BY cos DESC LIMIT 5")
    top_sql = con.execute(sql.format(where=""), {"q": Q8[0].tolist()}).fetchall()
    top_np = list(store.search(Q8[0], 5)["id"])
    same = [r[0] for r in top_sql] == top_np
    print(f"\n  DuckDB table note_vecs (emb FLOAT[{dim}]), query 1 top 5 by SQL: {[r[0] for r in top_sql]}")
    print(f"  numpy store top 5: {top_np}  -> same: {same}")
    filt = con.execute(sql.format(where="WHERE unit = 'Cardiology 4W'"), {"q": Q8[0].tolist()}).fetchall()
    print(f"  With WHERE unit = 'Cardiology 4W' (a pre-filter): {[(r[0], r[1]) for r in filt]}")
    con.close()
    card["duckdb_same_top5"] = bool(same)

    # ---- 2. Scale up: synthetic vectors around the real ones --------------------------------------------
    t0 = time.perf_counter()
    X, base = synth(D, a.n, rng)
    Qs, qbase = synth(D, 200, np.random.default_rng(4545))   # 200 held-out query vectors
    mb = X.nbytes / 1e6
    print(f"\n== 2. {a.n:,} synthetic vectors near the 40 note vectors ({time.perf_counter() - t0:.1f} s), "
          f"{mb:.0f} MB as float32; 200 query vectors ==")
    I_true = exact(Qs, X)
    same_topic = np.mean([np.mean(np.array([notes[b]["topic"] for b in base[I_true[i]]]) == notes[qbase[i]]["topic"])
                          for i in range(len(Qs))])
    print(f"  Exact top {K}: {same_topic:.2f} of neighbors share the query's topic (sanity check of the synthetic set)")

    # ---- 3. Exact vs approximate at full size -----------------------------------------------------------
    nlist = n_partitions(a.n)   # common starting point: about sqrt(N) partitions
    print(f"\n== 3. Exact vs approximate search, N = {a.n:,}, top {K}, 200 queries one at a time, 1 CPU thread ==")
    print(f"  {'method':24s} {'build s':>8s} {'ms/query':>9s} {'recall@10':>10s}")
    rows = []
    _, t = one_by_one(lambda q: exact(q, X), Qs)
    rows.append(("numpy brute force", 0.0, t, 1.0))
    t0 = time.perf_counter(); ivf = IVFIndex(nlist, 8).train(X).add(X); tb = time.perf_counter() - t0
    Ii, t = one_by_one(lambda q: ivf.search(q, K)[1], Qs)
    rows.append(("numpy IVF (nprobe 8)", tb, t, recall_vs_exact(Ii, I_true)))
    fx = {}
    if use_faiss:
        fx = faiss_indexes(X, nlist)
        for nm, (ix, tb) in fx.items():
            If, t = one_by_one(lambda q: ix.search(q, K)[1], Qs)
            rows.append((nm + (" (nprobe 8)" if "IVF" in nm else " (M 32, ef 64)" if "HNSW" in nm else ""), tb, t,
                         recall_vs_exact(If, I_true)))
    for nm, tb, t, r in rows:
        print(f"  {nm:24s} {tb:8.2f} {1000 * t:9.3f} {r:10.3f}")
    card["full"] = [{"method": nm, "build_s": round(tb, 2), "ms_per_query": round(1000 * t, 4),
                     "recall@10": round(r, 3)} for nm, tb, t, r in rows]
    card["nlist"] = nlist

    # ---- 4. The knob: nprobe ----------------------------------------------------------------------------
    print(f"\n== 4. IVF trade-off: nprobe (partitions scanned of {nlist}) vs recall@10 and speed ==")
    sweep = []
    for p in [1, 2, 4, 8, 16, 32]:
        Ii, t = one_by_one(lambda q: ivf.search(q, K, nprobe=p)[1], Qs)
        row = {"nprobe": p, "numpy_recall": round(recall_vs_exact(Ii, I_true), 3), "numpy_ms": round(1000 * t, 3),
               "share_scanned": round(float(np.mean([ivf.list_sizes()[np.argsort(-(Qs[i] @ ivf.centroids.T))[:p]].sum()
                                                   for i in range(len(Qs))])) / a.n, 4)}
        if use_faiss:
            fi = fx["faiss IVF"][0]; fi.nprobe = p
            If, t = one_by_one(lambda q: fi.search(q, K)[1], Qs)
            row |= {"faiss_recall": round(recall_vs_exact(If, I_true), 3), "faiss_ms": round(1000 * t, 4)}
        sweep.append(row)
        print("  " + "  ".join(f"{k} {v}" for k, v in row.items()))
    if use_faiss:
        fx["faiss IVF"][0].nprobe = 8
    card["nprobe_sweep"] = sweep

    # ---- 5. Latency vs N -------------------------------------------------------------------------------
    print("\n== 5. Latency vs N (ms per query, one query at a time; ANN recall@10 vs exact) ==")
    lat = []
    for n in [1000, 5000, 10000, 20000, 40000]:
        if n > a.n:
            break
        Xn = X[:n]; It = exact(Qs, Xn)
        _, t = one_by_one(lambda q: exact(q, Xn), Qs)
        row = {"n": n, "numpy_brute_ms": round(1000 * t, 4)}
        nl = n_partitions(n)
        ivn = IVFIndex(nl, 8).train(Xn).add(Xn)
        Ii, t = one_by_one(lambda q: ivn.search(q, K)[1], Qs)
        row |= {"nlist": nl, "numpy_ivf_ms": round(1000 * t, 4), "numpy_ivf_recall": round(recall_vs_exact(Ii, It), 3)}
        if use_faiss:
            fxn = faiss_indexes(Xn, nl)
            for key, (ix, _) in [("faiss_flat", fxn["faiss Flat (exact)"]), ("faiss_ivf", fxn["faiss IVF"]), ("faiss_hnsw", fxn["faiss HNSW"])]:
                If, t = one_by_one(lambda q: ix.search(q, K)[1], Qs)
                row |= {f"{key}_ms": round(1000 * t, 4)}
                if key != "faiss_flat":
                    row[f"{key}_recall"] = round(recall_vs_exact(If, It), 3)
        lat.append(row)
        print("  " + "  ".join(f"{k} {v}" for k, v in row.items()))
    pd.DataFrame(lat).to_csv("results_latency.csv", index=False)
    card["latency_vs_n"] = lat

    # ---- 6. Metadata filtering: pre vs post ------------------------------------------------------------
    big = VectorStore(dim).add(np.arange(1, a.n + 1), X, sim_meta([notes[b]["topic"] for b in base], rng))
    where = lambda m: (m["unit"] == "ICU") & (m["note_date"] >= "2026-09-01")
    sel = float(np.mean(where(big.meta)))
    print(f"\n== 6. Metadata filter: unit = 'ICU' AND note_date >= 2026-09-01 ({sel:.1%} of rows match), top {K}, 200 queries ==")
    filt = []
    for label, kw in [("pre-filter (filter, then rank)", {"mode": "pre"}),
                      ("post-filter, top 10 then filter", {"mode": "post", "oversample": 1}),
                      ("post-filter, top 100 then filter", {"mode": "post", "oversample": 10}),
                      ("post-filter, top 500 then filter", {"mode": "post", "oversample": 50})]:
        got, rec, t0 = [], [], time.perf_counter()
        for i in range(len(Qs)):
            r = big.search(Qs[i], K, where=where, **kw)
            truth = set(big.search(Qs[i], K, where=where, mode="pre")["id"]) if label.startswith("post") else set(r["id"])
            got.append(len(r)); rec.append(len(set(r["id"]) & truth) / K)
        t = time.perf_counter() - t0
        filt.append({"method": label, "avg_returned": round(float(np.mean(got)), 2), "recall@10": round(float(np.mean(rec)), 3),
                     "share_with_10": round(float(np.mean(np.array(got) == K)), 3)})
        print(f"  {label:34s} avg results {np.mean(got):5.2f} of {K}; recall@10 vs filtered truth {np.mean(rec):.3f}; "
              f"queries with all 10: {np.mean(np.array(got) == K):.0%}")
    card["filter"] = {"selectivity": round(sel, 4), "rows": filt}

    # ---- 7. Persistence and incremental adds -----------------------------------------------------------
    print("\n== 7. Save, reload, and add new notes later ==")
    shutil.rmtree("note_store", ignore_errors=True)
    t0 = time.perf_counter(); big.save("note_store"); ts = time.perf_counter() - t0
    t0 = time.perf_counter(); back = VectorStore.load("note_store"); tl = time.perf_counter() - t0
    ok = all(list(back.search(Qs[i], K)["id"]) == list(big.search(Qs[i], K)["id"]) for i in range(20))
    size = sum(os.path.getsize(os.path.join("note_store", f)) for f in os.listdir("note_store")) / 1e6
    ivf.save("note_store/ivf.npz"); ivf2 = IVFIndex.load("note_store/ivf.npz")
    ok_ivf = np.array_equal(ivf2.search(Qs, K)[1], ivf.search(Qs, K)[1])
    msg = f"  store: vectors.npy + meta.parquet = {size:.1f} MB, save {ts:.2f} s, load {tl:.2f} s, same results after reload: {ok}; " \
          f"numpy IVF saved/reloaded same results: {ok_ivf}"
    card["persist"] = {"mb": round(size, 1), "save_s": round(ts, 2), "load_s": round(tl, 2), "same": bool(ok and ok_ivf)}
    if use_faiss:
        faiss.write_index(fx["faiss IVF"][0], "note_store/notes_ivf.faiss")
        fi2 = faiss.read_index("note_store/notes_ivf.faiss"); fi2.nprobe = 8
        okf = np.array_equal(fi2.search(Qs, K)[1], fx["faiss IVF"][0].search(Qs, K)[1])
        msg += f"; FAISS IVF write_index/read_index same results: {okf}"
        card["persist"]["faiss_same"] = bool(okf)
    print(msg)

    # incremental: train on 7 topics, then add a topic the index has never seen (cellulitis, notes 36-40)
    new_topic = np.array([notes[b]["topic"] == "cellulitis" for b in base])
    old, new = X[~new_topic], X[new_topic]
    qnew = np.array([notes[b]["topic"] == "cellulitis" for b in qbase])
    inc = {}
    for label, build in [("added later, centroids NOT retrained", lambda: IVFIndex(nlist, 8).train(old).add(old).add(new)),
                         ("rebuilt (retrained on all rows)", lambda: IVFIndex(nlist, 8).train(np.vstack([old, new])).add(np.vstack([old, new])))]:
        ix = build()
        Xall = np.vstack([old, new]); It = exact(Qs, Xall)
        Ii, t = one_by_one(lambda q: ix.search(q, K)[1], Qs)
        r_new = recall_vs_exact(Ii[qnew], It[qnew]); r_old = recall_vs_exact(Ii[~qnew], It[~qnew])
        sizes = ix.list_sizes()
        inc[label] = {"recall_new_topic": round(r_new, 3), "recall_old_topics": round(r_old, 3),
                      "largest_list": int(sizes.max()), "median_list": int(np.median(sizes)), "ms_per_query": round(1000 * t, 3)}
        print(f"  {label:38s} recall@10 new topic {r_new:.3f}, old topics {r_old:.3f}; partition sizes median "
              f"{int(np.median(sizes))}, largest {int(sizes.max())}; {1000 * t:.2f} ms/query")
    print(f"  ({int(new_topic.sum()):,} cellulitis vectors were added after training on {int((~new_topic).sum()):,}; "
          f"{int(qnew.sum())} of the 200 queries are cellulitis)")
    card["incremental"] = inc

    # ---- 8. What the same table would cost in Snowflake (estimate) --------------------------------------
    tok = round(sum(len(t) for t in texts) / 4 / len(texts))
    tot = tok * a.n
    print(f"\n== 8. Snowflake estimate (not run here) ==\n  {a.n:,} notes x about {tok} tokens = {tot:,} tokens; AI_EMBED "
          f"arctic-embed-m-v1.5 at {SNOW_CREDITS_PER_M} credits/1M = {tot / 1e6 * SNOW_CREDITS_PER_M:.3f} credits, "
          f"plus X-Small warehouse time (1 credit/hour, billed per second, 60 s minimum per resume)")
    card["snowflake"] = {"tokens_per_note": tok, "tokens": tot, "credits": round(tot / 1e6 * SNOW_CREDITS_PER_M, 4)}
    json.dump(card, open("vector_card.json", "w"), indent=1)
    print("\nwrote vector_card.json, results_latency.csv, note_store/, notes.duckdb")


if __name__ == "__main__":
    main()
```

### 3. Unit tests for the store and the index (pytest)
```python
# Day 45: unit tests for the vector store and the IVF index. Small random data, no network, no FAISS needed.
#   pytest -q
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vector_store import IVFIndex, VectorStore, l2n, recall_vs_exact, topk_from_scores

rng = np.random.default_rng(45)
X = l2n(rng.normal(size=(2000, 32)))
Q = l2n(rng.normal(size=(20, 32)))
EXACT = topk_from_scores(Q @ X.T, 10)[0]


def make_store():
    meta = pd.DataFrame({"unit": np.where(np.arange(len(X)) % 10 == 0, "ICU", "Medicine 6N")})
    return VectorStore(32).add(np.arange(1, len(X) + 1), X, meta)


def test_topk_matches_full_sort():
    S = Q @ X.T
    idx, sc = topk_from_scores(S, 10)
    assert (idx == np.argsort(-S, axis=1)[:, :10]).all()
    assert (np.diff(sc, axis=1) <= 0).all()


def test_ivf_scanning_every_partition_is_exact():
    ix = IVFIndex(nlist=16, nprobe=16).train(X).add(X)
    assert recall_vs_exact(ix.search(Q, 10)[1], EXACT) == 1.0


def test_ivf_more_probes_never_hurts_recall():
    ix = IVFIndex(nlist=32).train(X).add(X)
    r = [recall_vs_exact(ix.search(Q, 10, nprobe=p)[1], EXACT) for p in (1, 4, 32)]
    assert r[0] <= r[1] <= r[2] == 1.0


def test_pre_filter_returns_only_matches_and_full_k():
    s = make_store()
    out = s.search(Q[0], 10, where=lambda m: m["unit"] == "ICU", mode="pre")
    assert len(out) == 10 and (out["unit"] == "ICU").all()


def test_post_filter_can_return_fewer_than_k():
    s = make_store()
    out = s.search(Q[0], 10, where=lambda m: m["unit"] == "ICU", mode="post")
    assert len(out) <= 10 and (out["unit"] == "ICU").all()


def test_save_load_roundtrip(tmp_path):
    s = make_store()
    s.save(tmp_path / "store")
    back = VectorStore.load(tmp_path / "store")
    assert list(back.search(Q[3], 5)["id"]) == list(s.search(Q[3], 5)["id"])


def test_incremental_add_is_findable_and_duplicates_rejected():
    s = make_store()
    v = l2n(rng.normal(size=(1, 32)))
    s.add([99999], v, pd.DataFrame({"unit": ["ICU"]}))
    assert s.search(v, 1)["id"].iloc[0] == 99999
    try:
        s.add([99999], v, pd.DataFrame({"unit": ["ICU"]}))
        assert False, "duplicate id should raise"
    except ValueError:
        pass
```

### 4. Day 44 helpers reused: similarity math (Python)
```python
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
```

### 5. The same vector table in Snowflake: VECTOR(FLOAT, 768), AI_EMBED, VECTOR_COSINE_SIMILARITY (reference, run in Snowsight)
```sql
CREATE WAREHOUSE IF NOT EXISTS DS90_XS
  WAREHOUSE_SIZE = 'XSMALL' AUTO_SUSPEND = 60 AUTO_RESUME = TRUE INITIALLY_SUSPENDED = TRUE;
USE WAREHOUSE DS90_XS;
CREATE SCHEMA IF NOT EXISTS DS90.DAY45;
USE SCHEMA DS90.DAY45;
-- Load clinical_snippets.csv (Day 44) with Snowsight > Create > Table > From file, as CLINICAL_SNIPPETS
-- (NOTE_ID NUMBER, PATIENT_ID VARCHAR, TOPIC VARCHAR, NOTE_TEXT VARCHAR).

-- 1. The vector table: metadata columns + one VECTOR column
CREATE OR REPLACE TABLE NOTE_VECS (
  NOTE_ID   NUMBER,
  TOPIC     VARCHAR,
  NOTE_DATE DATE,
  UNIT      VARCHAR,
  NOTE_TEXT VARCHAR,
  EMB       VECTOR(FLOAT, 768)
);

INSERT INTO NOTE_VECS
SELECT NOTE_ID, TOPIC,
       DATEADD(day, UNIFORM(0, 698, RANDOM()), '2025-01-01'::DATE),           -- simulated date
       CASE WHEN TOPIC IN ('heart_failure', 'afib') THEN 'Cardiology 4W'
            WHEN TOPIC IN ('copd', 'pneumonia') THEN 'Pulmonary 5E'
            WHEN TOPIC = 'sepsis_uti' THEN 'ICU' ELSE 'Medicine 6N' END,      -- simulated unit
       NOTE_TEXT,
       AI_EMBED('snowflake-arctic-embed-m-v1.5', NOTE_TEXT)                  -- VECTOR(FLOAT, 768)
FROM CLINICAL_SNIPPETS;

-- 2. Exact top 5 for a question (same as VectorStore.search)
WITH q AS (
  SELECT AI_EMBED('snowflake-arctic-embed-m-v1.5',
                  'patient going home on diuretics after fluid buildup from a weak heart') AS QV)
SELECT n.NOTE_ID, n.TOPIC, n.UNIT, ROUND(VECTOR_COSINE_SIMILARITY(n.EMB, q.QV), 3) AS COS
FROM NOTE_VECS n, q
ORDER BY COS DESC
LIMIT 5;

-- 3. Pre-filter: the WHERE clause runs before the ranking, so you always get up to 5 matching rows
WITH q AS (
  SELECT AI_EMBED('snowflake-arctic-embed-m-v1.5', 'weak heart, fluid buildup, water pills') AS QV)
SELECT n.NOTE_ID, n.TOPIC, n.UNIT, n.NOTE_DATE, ROUND(VECTOR_COSINE_SIMILARITY(n.EMB, q.QV), 3) AS COS
FROM NOTE_VECS n, q
WHERE n.UNIT = 'Cardiology 4W' AND n.NOTE_DATE >= '2026-01-01'
ORDER BY COS DESC
LIMIT 5;

-- 4. Incremental add: embed only the notes that are not in the table yet (pay for new tokens only)
INSERT INTO NOTE_VECS
SELECT c.NOTE_ID, c.TOPIC, CURRENT_DATE(), 'Medicine 6N', c.NOTE_TEXT,
       AI_EMBED('snowflake-arctic-embed-m-v1.5', c.NOTE_TEXT)
FROM CLINICAL_SNIPPETS c
WHERE NOT EXISTS (SELECT 1 FROM NOTE_VECS v WHERE v.NOTE_ID = c.NOTE_ID);

SELECT COUNT(*) AS ROWS_IN_TABLE FROM NOTE_VECS;
ALTER WAREHOUSE DS90_XS SUSPEND;    -- optional, it auto-suspends after 60 seconds anyway
```

### 6. Push to GitHub
```bash
cd ~/ds-genai-90-days
mkdir -p day45        # copy the exercise files, including tests/ and .gitignore, into day45/
cd day45 && pip install -r requirements.txt
python day45_vector_search.py && pytest -q && cd ..
git status            # check: no note_store/, notes.duckdb, results_*.csv, .env or keys
git add day45
git commit -m "Day 45: vector search with a vector table, exact vs IVF/HNSW recall and latency, pre vs post filtering on simulated notes"
git push
```

## Local run output (lesson box)
```
(system Python 3.13: numpy, pandas, pyarrow, duckdb; no FAISS, no sentence-transformers)
$ python3 day45_vector_search.py --n 10000 --embedder tfidf --no-faiss
== 1. Vector table: 40 notes x 369 dims (tfidf), float32, with metadata columns ==
   id         topic  note_date          unit
    1 heart_failure 2026-10-09 Cardiology 4W
    2 heart_failure 2026-02-05 Cardiology 4W
    3 heart_failure 2026-05-27   Medicine 6N
  P@5 on the 8 labeled queries, searched through the store: 0.60 (same vectors as Day 44)

  DuckDB table note_vecs (emb FLOAT[369]), query 1 top 5 by SQL: [2, 35, 8, 4, 22]
  numpy store top 5: [2, 35, 8, 4, 22]  -> same: True
  With WHERE unit = 'Cardiology 4W' (a pre-filter): [(2, 'heart_failure'), (35, 'afib'), (4, 'heart_failure'), (1, 'heart_failure'), (31, 'afib')]

== 2. 10,000 synthetic vectors near the 40 note vectors (0.1 s), 15 MB as float32; 200 query vectors ==
  Exact top 10: 0.95 of neighbors share the query's topic (sanity check of the synthetic set)

== 3. Exact vs approximate search, N = 10,000, top 10, 200 queries one at a time, 1 CPU thread ==
  method                    build s  ms/query  recall@10
  numpy brute force            0.00     0.600      1.000
  numpy IVF (nprobe 8)         0.13     0.210      0.968

== 4. IVF trade-off: nprobe (partitions scanned of 100) vs recall@10 and speed ==
  nprobe 1  numpy_recall 0.632  numpy_ms 0.055  share_scanned 0.0147
  nprobe 2  numpy_recall 0.878  numpy_ms 0.074  share_scanned 0.0238
  nprobe 4  numpy_recall 0.953  numpy_ms 0.114  share_scanned 0.0424
  nprobe 8  numpy_recall 0.968  numpy_ms 0.204  share_scanned 0.0813
  nprobe 16  numpy_recall 0.978  numpy_ms 0.375  share_scanned 0.1619
  nprobe 32  numpy_recall 0.991  numpy_ms 0.679  share_scanned 0.3205

== 5. Latency vs N (ms per query, one query at a time; ANN recall@10 vs exact) ==
  n 1000  numpy_brute_ms 0.0443  nlist 25  numpy_ivf_ms 0.0616  numpy_ivf_recall 0.85
  n 5000  numpy_brute_ms 0.2933  nlist 71  numpy_ivf_ms 0.1397  numpy_ivf_recall 0.96
  n 10000  numpy_brute_ms 0.5711  nlist 100  numpy_ivf_ms 0.1979  numpy_ivf_recall 0.968

== 6. Metadata filter: unit = 'ICU' AND note_date >= 2026-09-01 (1.7% of rows match), top 10, 200 queries ==
  pre-filter (filter, then rank)     avg results 10.00 of 10; recall@10 vs filtered truth 1.000; queries with all 10: 100%
  post-filter, top 10 then filter    avg results  0.13 of 10; recall@10 vs filtered truth 0.013; queries with all 10: 0%
  post-filter, top 100 then filter   avg results  1.62 of 10; recall@10 vs filtered truth 0.162; queries with all 10: 2%
  post-filter, top 500 then filter   avg results  6.50 of 10; recall@10 vs filtered truth 0.651; queries with all 10: 22%

== 7. Save, reload, and add new notes later ==
  store: vectors.npy + meta.parquet = 14.8 MB, save 0.02 s, load 0.02 s, same results after reload: True; numpy IVF saved/reloaded same results: True
  added later, centroids NOT retrained   recall@10 new topic 0.206, old topics 0.969; partition sizes median 82, largest 287; 0.21 ms/query
  rebuilt (retrained on all rows)        recall@10 new topic 0.971, old topics 0.967; partition sizes median 80, largest 273; 0.21 ms/query
  (1,333 cellulitis vectors were added after training on 8,667; 31 of the 200 queries are cellulitis)

== 8. Snowflake estimate (not run here) ==
  10,000 notes x about 30 tokens = 300,000 tokens; AI_EMBED arctic-embed-m-v1.5 at 0.03 credits/1M = 0.009 credits, plus X-Small warehouse time (1 credit/hour, billed per second, 60 s minimum per resume)

wrote vector_card.json, results_latency.csv, note_store/, notes.duckdb

(separate venv: + sentence-transformers 6.3.0, torch 2.15.0 CPU, faiss-cpu 1.16.0)
$ python day45_vector_search.py
== 1. Vector table: 40 notes x 384 dims (st), float32, with metadata columns ==
   id         topic  note_date          unit
    1 heart_failure 2026-10-09 Cardiology 4W
    2 heart_failure 2026-02-05 Cardiology 4W
    3 heart_failure 2026-05-27   Medicine 6N
  P@5 on the 8 labeled queries, searched through the store: 0.85 (same vectors as Day 44)

  DuckDB table note_vecs (emb FLOAT[384]), query 1 top 5 by SQL: [2, 1, 3, 26, 29]
  numpy store top 5: [2, 1, 3, 26, 29]  -> same: True
  With WHERE unit = 'Cardiology 4W' (a pre-filter): [(2, 'heart_failure'), (1, 'heart_failure'), (29, 'sepsis_uti'), (4, 'heart_failure'), (35, 'afib')]

== 2. 40,000 synthetic vectors near the 40 note vectors (0.4 s), 61 MB as float32; 200 query vectors ==
  Exact top 10: 0.91 of neighbors share the query's topic (sanity check of the synthetic set)

== 3. Exact vs approximate search, N = 40,000, top 10, 200 queries one at a time, 1 CPU thread ==
  method                    build s  ms/query  recall@10
  numpy brute force            0.00     2.102      1.000
  numpy IVF (nprobe 8)         0.51     0.524      0.895
  faiss Flat (exact)           0.03     2.360      1.000
  faiss IVF (nprobe 8)         2.02     0.164      0.906
  faiss HNSW (M 32, ef 64)     8.83     0.217      0.862

== 4. IVF trade-off: nprobe (partitions scanned of 200) vs recall@10 and speed ==
  nprobe 1  numpy_recall 0.438  numpy_ms 0.135  share_scanned 0.0093  faiss_recall 0.448  faiss_ms 0.0486
  nprobe 2  numpy_recall 0.63  numpy_ms 0.181  share_scanned 0.0155  faiss_recall 0.655  faiss_ms 0.0654
  nprobe 4  numpy_recall 0.802  numpy_ms 0.265  share_scanned 0.025  faiss_recall 0.826  faiss_ms 0.095
  nprobe 8  numpy_recall 0.895  numpy_ms 0.452  share_scanned 0.047  faiss_recall 0.906  faiss_ms 0.1662
  nprobe 16  numpy_recall 0.946  numpy_ms 0.835  share_scanned 0.0958  faiss_recall 0.951  faiss_ms 0.2701
  nprobe 32  numpy_recall 0.974  numpy_ms 1.499  share_scanned 0.1826  faiss_recall 0.975  faiss_ms 0.4789

== 5. Latency vs N (ms per query, one query at a time; ANN recall@10 vs exact) ==
  n 1000  numpy_brute_ms 0.0477  nlist 25  numpy_ivf_ms 0.0714  numpy_ivf_recall 0.839  faiss_flat_ms 0.0344  faiss_ivf_ms 0.0172  faiss_ivf_recall 0.835  faiss_hnsw_ms 0.0523  faiss_hnsw_recall 0.991
  n 5000  numpy_brute_ms 0.3001  nlist 71  numpy_ivf_ms 0.1498  numpy_ivf_recall 0.88  faiss_flat_ms 0.2845  faiss_ivf_ms 0.0448  faiss_ivf_recall 0.884  faiss_hnsw_ms 0.145  faiss_hnsw_recall 0.95
  n 10000  numpy_brute_ms 0.5444  nlist 100  numpy_ivf_ms 0.2192  numpy_ivf_recall 0.894  faiss_flat_ms 0.5573  faiss_ivf_ms 0.0717  faiss_ivf_recall 0.907  faiss_hnsw_ms 0.1847  faiss_hnsw_recall 0.927
  n 20000  numpy_brute_ms 1.0777  nlist 141  numpy_ivf_ms 0.3589  numpy_ivf_recall 0.905  faiss_flat_ms 1.0178  faiss_ivf_ms 0.1081  faiss_ivf_recall 0.902  faiss_hnsw_ms 0.187  faiss_hnsw_recall 0.891
  n 40000  numpy_brute_ms 2.0598  nlist 200  numpy_ivf_ms 0.4874  numpy_ivf_recall 0.895  faiss_flat_ms 2.2455  faiss_ivf_ms 0.1665  faiss_ivf_recall 0.906  faiss_hnsw_ms 0.207  faiss_hnsw_recall 0.862

== 6. Metadata filter: unit = 'ICU' AND note_date >= 2026-09-01 (1.8% of rows match), top 10, 200 queries ==
  pre-filter (filter, then rank)     avg results 10.00 of 10; recall@10 vs filtered truth 1.000; queries with all 10: 100%
  post-filter, top 10 then filter    avg results  0.17 of 10; recall@10 vs filtered truth 0.018; queries with all 10: 0%
  post-filter, top 100 then filter   avg results  1.64 of 10; recall@10 vs filtered truth 0.164; queries with all 10: 2%
  post-filter, top 500 then filter   avg results  6.17 of 10; recall@10 vs filtered truth 0.618; queries with all 10: 19%

== 7. Save, reload, and add new notes later ==
  store: vectors.npy + meta.parquet = 61.8 MB, save 0.37 s, load 0.11 s, same results after reload: True; numpy IVF saved/reloaded same results: True; FAISS IVF write_index/read_index same results: True
  added later, centroids NOT retrained   recall@10 new topic 0.313, old topics 0.889; partition sizes median 151, largest 838; 0.52 ms/query
  rebuilt (retrained on all rows)        recall@10 new topic 0.874, old topics 0.894; partition sizes median 167, largest 1068; 0.49 ms/query
  (4,989 cellulitis vectors were added after training on 35,011; 23 of the 200 queries are cellulitis)

== 8. Snowflake estimate (not run here) ==
  40,000 notes x about 30 tokens = 1,200,000 tokens; AI_EMBED arctic-embed-m-v1.5 at 0.03 credits/1M = 0.036 credits, plus X-Small warehouse time (1 credit/hour, billed per second, 60 s minimum per resume)

wrote vector_card.json, results_latency.csv, note_store/, notes.duckdb

$ pytest -q
7 passed in 0.30s
```

## What ran, and what did not (note)
Ran on the lesson box: day45_vector_search.py twice, first with system Python (numpy, pandas, pyarrow, DuckDB; TF-IDF vectors; --n 10000 --no-faiss), then the full 40,000-vector run in a separate venv with all-MiniLM-L6-v2 (sentence-transformers 6.3.0, torch 2.15.0 CPU) and faiss-cpu 1.16.0, plus pytest (7 passed). Timings are one CPU thread, one query at a time, on a shared lesson box; they will differ on your laptop. The 40,000 vectors are synthetic (made by adding noise around the 40 real note vectors), so the recall numbers show the method, not what you will see on real notes. Did not run: any Snowflake query (there is no Snowflake connection or config on the lesson box). The Snowflake SQL is reference only. hnswlib failed to build on the box, so HNSW was tested through FAISS only.

## Coming up: Days 46-54
Planned outline for Days 46-54 (details may shift):
- Day 46: embeddings in Cortex vs a local model, chunking choices for longer notes.
- Days 47-48: cost, latency and safety habits: batching and caching, PHI redaction, prompt injection basics.
- Days 49-53: hybrid search (keywords + vectors), reranking, retrieval metrics.
- Day 54: mini project, semantic search over simulated clinical documents with an evaluation and a cost log.

## Tomorrow (Day 46)
Embeddings in Cortex vs a local model, and chunking choices for longer notes.

## Printables
- Cheat sheet: `day45_v1_cheat_sheet.png`
- Infographic: `day45_v2_infographic.png`
- Code worksheet: `day45_v3_worksheet.png`
- Practice quiz: `day45_v4_quiz.png`
- PDF: `day45_lesson.pdf`

## Podcast script
(Audio: `day45_podcast.mp3`)

Welcome to day forty five of the ninety day Data Analyst to Data Scientist plan. Yesterday you turned forty simulated clinical notes into embeddings and searched them by comparing the question against every note. Today we answer the next practical question: where do those vectors live, and how does search keep working when forty notes become forty thousand?

Start with storage. The simplest good answer is a vector table. One row per note, with the note id, a few metadata columns like topic, note date and hospital unit, and one column that holds the vector. On the lesson computer, the forty notes went into a small numpy store and also into a DuckDB table with a fixed length array column. Both gave exactly the same top five for the first question, and precision at five stayed at zero point eight five, the same as yesterday. In Snowflake, the same idea is a table with a vector column of seven hundred sixty eight floats, filled by the AI embed function, and searched with vector cosine similarity, order by, and a limit.

Now scale. Searching by scoring every row is called brute force. It is exact, and it is simple, but the time grows with the number of rows. To test that, the exercise made forty thousand synthetic vectors around the real note vectors, with extra noise on purpose so the trade offs would show. At one thousand vectors, brute force took about five hundredths of a millisecond per question. At forty thousand, it took about two milliseconds. Still fast for one user, but it keeps growing.

That is where an approximate nearest neighbor index comes in. The one you build by hand today is called IVF. It groups the vectors into two hundred clusters with k means. When a question arrives, it finds the closest clusters and only searches inside those. Scanning eight of the two hundred clusters touched about five percent of the rows. The FAISS library version took about sixteen hundredths of a millisecond per question, more than ten times faster than brute force. The price is recall. It found about ninety one percent of the true top ten. Scan more clusters and recall goes up, to about ninety seven percent at thirty two clusters, but it gets slower. A second index type, HNSW, builds a graph of neighbors instead. It was also fast, with recall around eighty six percent at forty thousand vectors. The lesson is simple: whenever you use an approximate index, measure its recall against exact search and report it.

Next, filters. In healthcare you almost always search inside a slice, like notes from the ICU in the last three months. In the test, under two percent of rows matched that filter. If you filter first and then rank, you always get ten matching notes. If you rank first, keep the top ten, and then filter, you got on average less than one result back. Even keeping the top five hundred before filtering only brought back about six. So filter first.

Last, saving and growing. The store saved to two files, the vectors and a parquet file of metadata, and reloaded with identical results. The FAISS index did too. Adding notes later is easy, but there is a catch. When a whole new topic was added to an IVF index without retraining, recall for that topic dropped to about thirty one percent. Rebuilding the index brought it back to about eighty seven. So retrain when new data looks different from what the index learned on.

A few honest notes. The notes are simulated, the forty thousand vectors are synthetic, and the timings come from one processor thread on the lesson computer, so yours will differ. No Snowflake query was run. The lesson includes the SQL for you to try in Snowsight on your extra small warehouse with auto suspend at sixty seconds. Embedding forty thousand short notes there would be roughly four hundredths of a credit, plus warehouse time.

Tomorrow, on day forty six, we compare embeddings made in Cortex with a local model, and look at chunking choices for longer notes, because real discharge summaries are much longer than our short snippets. See you then.
