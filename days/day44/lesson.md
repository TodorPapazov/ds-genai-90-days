# Day 44: Embeddings basics: cosine vs dot vs Euclidean, normalization, brute-force nearest neighbors and a precision@k eval on simulated clinical notes

## Concept
Days 41-43 asked an LLM to read simulated discharge notes and return JSON. Today is the other half of the LLM toolkit: embeddings. An embedding is a list of numbers (a vector) for a piece of text, made so that texts with similar meaning point in similar directions. Compare vectors with cosine similarity (the angle, length ignored). The dot product and Euclidean distance mix in vector length, and with word-count vectors a long note gets a long vector. Fix: L2-normalize every vector to length 1; then dot = cosine and |a-b|^2 = 2 - 2 cos, so all three give the same ranking. Nearest-neighbor search is just: embed the notes once, embed the query with the same model, score against every note (Q @ D.T), sort, keep the top k. Brute force in numpy is fine for thousands of rows. Judge it with a small labeled set: precision@k (how many of the top k are right) and recall@k (how many of the right ones we found), plus a random baseline. Exercise: 40 simulated snippets in 8 topics, written with synonyms and abbreviations (CHF, HFrEF, "water pill"), 8 plain-language queries with 5 right answers each, and three offline embedders: TF-IDF (words), a hash mock (character trigrams, right shape, no meaning) and all-MiniLM-L6-v2 (a small open model on CPU). Lesson-box run: P@5 0.60 / 0.33 / 0.85 (random about 0.125); note-to-note P@4 0.26 / 0.17 / 0.74; on raw TF-IDF counts dot and Euclidean matched the cosine top 5 only 0.85 and 0.53, and 1.00 after normalizing. No embedding API was called and no Snowflake query was run; the API request shape (POST /v1/embeddings) was tested only against a local fake server. Snowflake reference: AI_EMBED into a VECTOR(FLOAT, 768) column and VECTOR_COSINE_SIMILARITY. Next: Day 45, vector search: storing and searching vectors.

## Key numbers
- **Data:** 40 simulated clinical snippets (8 topics x 5, synonyms and abbreviations on purpose); 8 labeled queries, 5 relevant notes each
- **Metrics (raw TF-IDF counts):** top-5 overlap with cosine: dot 0.85, Euclidean 0.53; vector length vs note length correlation 0.93
- **Metrics (after L2 normalize):** dot 1.00, Euclidean 1.00: the same ranking as cosine
- **TF-IDF (words, numpy, offline):** 369 dims; P@1 0.88, P@5 0.60, R@10 0.73; note-to-note P@4 0.26
- **Hash MOCK (char trigrams, offline):** 256 dims; P@1 0.50, P@5 0.33, R@10 0.48; note-to-note P@4 0.17 (random P@5 about 0.125)
- **all-MiniLM-L6-v2 (local, CPU):** 384 dims; P@1 1.00, P@5 0.85, R@10 0.95; note-to-note P@4 0.74; mean cosine same topic 0.45 vs other 0.21
- **Cost (estimate, chars / 4):** 1,301 tokens this run, about 30 per note; at $0.02 per 1M (= $0.00002 per 1K): $0.000026; 1M notes about $0.59; Snowflake AI_EMBED arctic-embed-m-v1.5 0.03 credits per 1M tokens
- **Not run here:** Any real embedding API call (no key on the lesson box) and any Snowflake query (no connection there)

## Why it matters for healthcare data science jobs
Healthcare data science and Gen AI postings often list embeddings, semantic search, vector databases or RAG, and they expect you to know how to tell whether a search works. Today covers the basic, testable version: what a vector is, why you normalize, how cosine, dot product and Euclidean relate, brute-force nearest neighbors in numpy, and precision@k / recall@k on a labeled set with a random baseline. It also shows a habit reviewers like: comparing a word-matching baseline (TF-IDF) with a real model before you pay for anything. After you run it, you can say, honestly, that you built and evaluated a small semantic similarity search on simulated clinical notes with numpy and a local embedding model. It is a learning project on simulated data, not production experience.

## Docs checked (Nov 29, 2026)
- xAI REST API, POST /v1/embeddings and GET /v1/embedding-models (request: model, input, encoding_format, dimensions; response: data[].index, data[].embedding, usage.prompt_tokens): https://api.x.ai/docs/ (OpenAPI JSON at https://api.x.ai/api-docs/openapi.json)
- OpenAI text-embedding-3-small, $0.02 per 1M tokens: https://developers.openai.com/api/docs/models/text-embedding-3-small
- Snowflake AI_EMBED (models, returns VECTOR): https://docs.snowflake.com/en/sql-reference/functions/ai_embed
- Snowflake VECTOR_COSINE_SIMILARITY: https://docs.snowflake.com/en/sql-reference/functions/vector_cosine_similarity
- Snowflake Service Consumption Table (AI_EMBED snowflake-arctic-embed-m-v1.5: 0.03 AI Credits per 1M input tokens): https://www.snowflake.com/legal-files/CreditConsumptionTable.pdf
- sentence-transformers all-MiniLM-L6-v2: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- Versions on the lesson box: numpy 2.5.5, sentence-transformers 6.3.0, torch 2.15.0 (CPU), pytest 9.2.0, Python 3.13.
- Uncertain: the xAI spec's example model id is `v1`, but which embedding models your key can use, and their price, were not checked with a real key. Run GET /v1/embedding-models first (it lists ids and price in cents per 1M tokens). The "query: " and "passage: " prefixes come from the xAI spec text; other providers do not use them (set prefix=False). Prices change.

## Hands-on (60-90 min)
- [ ] pip install -r requirements.txt in conda env ds90. Copy the Day 44 exercise files, including tests/, .gitignore and .env.example, into day44/. Run python build_snippets.py (40 notes, 8 queries).
- [ ] Open clinical_snippets.csv: find 3 ways the notes say "heart failure". Which of them would a word-matching method miss?
- [ ] Read similarity.py (snippet 1): l2_normalize, cosine, dot, Euclidean, top_k, precision_at_k, recall_at_k. Why is Euclidean negated inside top_k?
- [ ] python day44_embeddings_eval.py --embedders tfidf hash: read sections 1 and 2. Raw vs normalized top-5 overlap (expect 0.85 / 0.53, then 1.00 / 1.00).
- [ ] Same run, section 3: TF-IDF vs the hash mock vs random (0.125). Write the P@5 numbers down.
- [ ] pip install sentence-transformers, then python day44_embeddings_eval.py --show 1: the local model is added. Compare its top 5 with TF-IDF's.
- [ ] --show 7: why did TF-IDF put a kidney infection note 5th? (Hint: a shared word.)
- [ ] pytest -q (7 passed). Add one test: cosine of a vector with its negative is -1.
- [ ] Your turn: add query 9 to build_snippets.py (for example "short of breath at night, swollen ankles", topic heart_failure). Rerun and compare P@5.
- [ ] Optional, real API: set EMBED_API_KEY in your shell only, list models (GET /v1/embedding-models), then --embedders api --show 1. Log tokens and cost.
- [ ] Optional, Snowsight: run snowflake_embed_note.md (snippet 5) on DS90_XS (X-Small, auto-suspend 60). Does AI_EMBED give the same top 5 as MiniLM?
- [ ] Fill in 'My results' in day44/README.md, check git status (no .env, no results_neighbors.csv), then commit and push (snippet 6).

## Code
Exercise files: `exercise/build_snippets.py`, `exercise/clinical_snippets.csv`, `exercise/similarity_queries.csv`, `exercise/similarity.py`, `exercise/embedders.py`, `exercise/day44_embeddings_eval.py`, `exercise/tests/test_similarity.py`, `exercise/pytest.ini`, `exercise/embedding_card.json`, `exercise/requirements.txt`, `exercise/snowflake_embed_note.md`, `exercise/.env.example`, `exercise/.gitignore`, `exercise/run_output.txt`, `exercise/README.md`.

### 1. Similarity math and brute-force top k (Python, numpy)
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

### 2. Four embedders with one interface: TF-IDF, hash mock, local model, /v1/embeddings API (Python)
```python
# Day 44: four ways to turn text into vectors, all with the same .embed(list_of_texts) -> numpy array.
#   tfidf  word counts weighted by rarity (numpy only, offline). Matches WORDS, not meaning.
#   hash   MOCK embedder: hashed character trigrams (numpy only, offline, deterministic). Same shape as an
#          API result, no understanding at all. Good for testing code paths without a key.
#   st     sentence-transformers all-MiniLM-L6-v2 on CPU (optional: pip install sentence-transformers).
#          A real small embedding model that runs on your laptop. Downloads about 90 MB the first time.
#   api    an OpenAI-compatible POST /v1/embeddings (default base URL: xAI). Needs a key in an env var.
# Keys live ONLY in environment variables. Never paste a key into this file, a notebook, or git.
import hashlib, json, os, re, time, urllib.error, urllib.request
import numpy as np

STOP = set("a an and the of in on at to for with from by is was were be been after before into then "
           "this that as or no not per day days".split())


def tokens(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


def est_tokens(text):
    return max(1, round(len(text) / 4))  # rough rule: about 4 characters per token in English


class TfidfEmbedder:
    name = "tfidf"

    def __init__(self, normalize=True):
        self.normalize = normalize

    def fit(self, docs):
        vocab = sorted({w for d in docs for w in tokens(d)})
        self.vocab = {w: i for i, w in enumerate(vocab)}
        df = np.zeros(len(vocab))
        for d in docs:
            for w in set(tokens(d)):
                df[self.vocab[w]] += 1
        self.idf = np.log((1 + len(docs)) / (1 + df)) + 1  # smoothed idf, same formula as scikit-learn
        return self

    def embed(self, texts):
        X = np.zeros((len(texts), len(self.vocab)))
        for i, t in enumerate(texts):
            for w in tokens(t):
                if w in self.vocab:  # words never seen in the notes are dropped: a big weakness
                    X[i, self.vocab[w]] += 1
        X *= self.idf
        if self.normalize:
            X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        return X


class HashEmbedder:
    """MOCK. Each character trigram is hashed (md5, so it is the same on every computer) to one of
    `dim` slots with a +1 or -1 sign. Similar spelling -> similar vector. It knows nothing about meaning."""
    name = "hash"

    def __init__(self, dim=256):
        self.dim = dim

    def embed(self, texts):
        X = np.zeros((len(texts), self.dim))
        for i, t in enumerate(texts):
            s = " " + re.sub(r"\s+", " ", t.lower()) + " "
            for j in range(len(s) - 2):
                h = int(hashlib.md5(s[j:j + 3].encode()).hexdigest()[:8], 16)
                X[i, h % self.dim] += 1 if (h >> 31) & 1 else -1
        return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


class STEmbedder:
    name = "st"

    def __init__(self, model="sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # optional dependency
        self.model_name = model
        self.m = SentenceTransformer(model, device="cpu")

    def embed(self, texts):
        return np.asarray(self.m.encode(list(texts), batch_size=32, normalize_embeddings=True))


class ApiEmbedder:
    """POST {base_url}/embeddings, body {"model", "input": [..], "encoding_format": "float"}.
    Response: {"data": [{"index", "embedding": [...]}], "usage": {"prompt_tokens", "total_tokens"}}.
    Checked against the xAI OpenAPI spec (api.x.ai/api-docs/openapi.json) on Nov 29, 2026.
    The model id and the price are NOT certain: list what your key can use first (list_models)."""
    name = "api"

    def __init__(self, key, base_url=None, model=None, batch_size=32, prefix=True):
        self._key = key
        self.base_url = (base_url or os.environ.get("EMBED_BASE_URL", "https://api.x.ai/v1")).rstrip("/")
        self.model = model or os.environ.get("EMBED_MODEL", "v1")
        self.batch_size, self.prefix = batch_size, prefix
        self.tokens_used = 0

    def _post(self, path, body=None, tries=3, timeout=30):
        data = json.dumps(body).encode() if body is not None else None
        for attempt in range(1, tries + 1):
            req = urllib.request.Request(f"{self.base_url}{path}", data=data, method="POST" if data else "GET",
                                         headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504) and attempt < tries:
                    time.sleep(2 ** attempt)
                    continue
                raise RuntimeError(f"HTTP {e.code}: {e.read()[:200].decode(errors='replace')}")

    def list_models(self):
        return self._post("/embedding-models")  # xAI only; other providers use GET /models

    def embed(self, texts, kind="passage"):
        out = []
        for i in range(0, len(texts), self.batch_size):  # batch: one request for many texts
            chunk = list(texts[i:i + self.batch_size])
            if self.prefix:  # xAI docs suggest "query: " and "passage: " prefixes for retrieval
                chunk = [f"{kind}: {t}" for t in chunk]
            r = self._post("/embeddings", {"model": self.model, "input": chunk, "encoding_format": "float"})
            rows = sorted(r["data"], key=lambda d: d["index"])  # keep the input order
            out += [d["embedding"] for d in rows]
            self.tokens_used += (r.get("usage") or {}).get("prompt_tokens", sum(est_tokens(t) for t in chunk))
        return np.asarray(out, dtype=np.float64)


def api_key():
    return os.environ.get("EMBED_API_KEY") or os.environ.get("LLM_API_KEY") or os.environ.get("XAI_API_KEY")


def make(name, docs):
    if name == "tfidf":
        return TfidfEmbedder().fit(docs)
    if name == "hash":
        return HashEmbedder()
    if name == "st":
        return STEmbedder()
    if name == "api":
        k = api_key()
        if not k:
            raise SystemExit("No EMBED_API_KEY / XAI_API_KEY in the environment. Run without 'api' (offline).")
        return ApiEmbedder(k)
    raise ValueError(name)
```

### 3. The evaluation: metric check, P@k, R@k, note-to-note, cost (Python)
```python
# Day 44: embeddings basics on SIMULATED clinical snippets.
#   python day44_embeddings_eval.py                       offline: tfidf + hash (mock), plus st if installed
#   python day44_embeddings_eval.py --show 1              top 5 notes for query 1, per embedder
#   python day44_embeddings_eval.py --embedders api       real /v1/embeddings call (needs a key in the env)
# Writes embedding_card.json (summary numbers) and results_neighbors.csv (every query's top 10).
import argparse, csv, json, time
import numpy as np
import embedders as E
from similarity import (cosine_scores, dot_scores, euclidean_dist, l2_normalize, pca_2d,
                        precision_at_k, recall_at_k, top_k)

PRICE_PER_M = 0.02   # USD per 1M input tokens: OpenAI text-embedding-3-small list price (checked Nov 29, 2026).
                     # Placeholder for "a cheap embedding API". Use YOUR provider's price (xAI: GET /v1/embedding-models).
SNOW_CREDITS_PER_M = 0.03  # AI_EMBED snowflake-arctic-embed-m-v1.5, AI Credits per 1M tokens (consumption table, Nov 2026)
KS = [1, 3, 5, 10]


def load():
    notes = list(csv.DictReader(open("clinical_snippets.csv")))
    qs = list(csv.DictReader(open("similarity_queries.csv")))
    for q in qs:
        q["relevant"] = {int(x) for x in q["relevant_note_ids"].split()}
    return notes, qs


def embed(e, texts, kind):
    return e.embed(texts, kind=kind) if e.name == "api" else e.embed(texts)


def metric_demo():
    print("== 1. Cosine vs dot vs Euclidean (toy vectors) ==")
    a, b, c = np.array([1.0, 2, 0]), np.array([2.0, 4, 0]), np.array([1.0, 1.5, 1.5])
    for nm, v in [("b = 2a (same direction, twice as long)", b), ("c (different direction)", c)]:
        print(f"  a vs {nm}: dot {a @ v:.2f}  cosine {cosine_scores(a[None], v[None])[0, 0]:.3f}  "
              f"euclidean {euclidean_dist(a[None], v[None])[0, 0]:.3f}")
    print("  Raw: dot and euclidean disagree about which is closer. Cosine says b points the same way as a.")
    an, bn, cn = l2_normalize(np.stack([a, b, c]))
    print(f"  After L2 normalize: a.b {an @ bn:.3f}  a.c {an @ cn:.3f}; |a-b|^2 {np.sum((an - bn) ** 2):.3f} "
          f"= 2 - 2*cos {2 - 2 * an @ bn:.3f}; |a-c|^2 {np.sum((an - cn) ** 2):.3f} = {2 - 2 * an @ cn:.3f}")


def rank_agreement(notes, qs):
    """Raw (un-normalized) TF-IDF counts: do dot / euclidean pick the same top 5 as cosine?"""
    docs = [n["note_text"] for n in notes]
    raw = E.TfidfEmbedder(normalize=False).fit(docs)
    D, Q = raw.embed(docs), raw.embed([q["query_text"] for q in qs])
    out = {}
    for label, (Qx, Dx) in {"raw": (Q, D), "normalized": (l2_normalize(Q), l2_normalize(D))}.items():
        ic, _ = top_k(Qx, Dx, 5, "cosine")
        row = {}
        for m in ["dot", "euclidean"]:
            im, _ = top_k(Qx, Dx, 5, m)
            row[m] = float(np.mean([len(set(ic[i]) & set(im[i])) / 5 for i in range(len(qs))]))
        out[label] = row
    lens = np.array([len(E.tokens(d)) for d in docs])
    nrm = np.linalg.norm(D, axis=1)
    out["corr_length_norm"] = float(np.corrcoef(lens, nrm)[0, 1])
    print("\n== 2. Does the metric change the top 5? (raw TF-IDF counts, 8 queries) ==")
    for label in ["raw", "normalized"]:
        print(f"  {label:10s}: top-5 overlap with cosine  dot {out[label]['dot']:.2f}  euclidean {out[label]['euclidean']:.2f}")
    print(f"  Raw vector length vs note length (words): correlation {out['corr_length_norm']:.2f}. "
          "Normalize, and all three give the same ranking.")
    return out


def evaluate(name, notes, qs, show=None):
    docs = [n["note_text"] for n in notes]
    ids = np.array([int(n["note_id"]) for n in notes])
    topic = {int(n["note_id"]): n["topic"] for n in notes}
    t0 = time.perf_counter()
    e = E.make(name, docs)
    D = l2_normalize(embed(e, docs, "passage"))
    Q = l2_normalize(embed(e, [q["query_text"] for q in qs], "query"))
    secs = time.perf_counter() - t0
    idx, sc = top_k(Q, D, 10, "cosine")
    res = {"dim": int(D.shape[1]), "seconds": round(secs, 2)}
    per_q = []
    for i, q in enumerate(qs):
        got = list(ids[idx[i]])
        per_q.append({f"p@{k}": precision_at_k(got, q["relevant"], k) for k in KS} |
                     {f"r@{k}": recall_at_k(got, q["relevant"], k) for k in KS} | {"top10": got, "scores": sc[i].round(3).tolist()})
    for k in KS:
        res[f"p@{k}"] = float(np.mean([p[f"p@{k}"] for p in per_q]))
        res[f"r@{k}"] = float(np.mean([p[f"r@{k}"] for p in per_q]))
    res["per_query_p@5"] = [p["p@5"] for p in per_q]
    # note-to-note: for each of the 40 notes, are its 4 nearest OTHER notes the same topic?
    nidx, _ = top_k(D, D, 4, "cosine", exclude_self=True)
    res["note_to_note_p@4"] = float(np.mean([[topic[ids[j]] == topic[ids[i]] for j in nidx[i]] for i in range(len(ids))]))
    # similarity separation: average cosine within topic vs across topics
    S = D @ D.T
    same = np.array([[topic[a] == topic[b] for b in ids] for a in ids])
    off = ~np.eye(len(ids), dtype=bool)
    res["mean_cos_same_topic"] = float(S[same & off].mean())
    res["mean_cos_other_topic"] = float(S[~same].mean())
    xy, ev = pca_2d(D)
    res["pca"] = {"xy": xy.round(4).tolist(), "explained": ev.round(4).tolist()}
    if name == "api":
        res["api_tokens"] = int(e.tokens_used)
    if show:
        q = qs[show - 1]
        print(f"\n  [{name}] query {show}: \"{q['query_text']}\" (relevant: {q['topic']})")
        for r, (j, s) in enumerate(zip(idx[show - 1][:5], sc[show - 1][:5]), 1):
            n = notes[j]
            mark = "HIT " if int(n["note_id"]) in q["relevant"] else "miss"
            print(f"   {r}. {mark} cos {s:.3f}  note {n['note_id']:>2} [{n['topic']}] {n['note_text'][:70]}...")
    return res, per_q


def cost_block(notes, qs):
    toks = sum(E.est_tokens(n["note_text"]) for n in notes) + sum(E.est_tokens(q["query_text"]) for q in qs)
    per_note = np.mean([E.est_tokens(n["note_text"]) for n in notes])
    c = {"tokens_est": int(toks), "tokens_per_note": float(per_note), "price_per_1k": PRICE_PER_M / 1000,
         "cost_this_run": toks / 1e6 * PRICE_PER_M,
         "cost_1m_notes": 1e6 * per_note / 1e6 * PRICE_PER_M,
         "snow_credits_this_run": toks / 1e6 * SNOW_CREDITS_PER_M,
         "snow_credits_1m_notes": 1e6 * per_note / 1e6 * SNOW_CREDITS_PER_M}
    print("\n== 4. Cost (estimate: characters / 4) ==")
    print(f"  This run: {toks:,} tokens (40 notes + 8 queries, about {per_note:.0f} tokens per note)")
    print(f"  API at ${PRICE_PER_M}/1M tokens = ${c['price_per_1k']:.5f} per 1K tokens: this run ${c['cost_this_run']:.6f}; "
          f"1 million notes like these about ${c['cost_1m_notes']:.2f}")
    print(f"  Snowflake AI_EMBED arctic-embed-m-v1.5 at {SNOW_CREDITS_PER_M} credits/1M tokens: this run "
          f"{c['snow_credits_this_run']:.6f} credits; 1 million notes about {c['snow_credits_1m_notes']:.2f} credits (plus warehouse time)")
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedders", nargs="+", default=None)
    ap.add_argument("--show", type=int, default=None)
    a = ap.parse_args()
    notes, qs = load()
    names = a.embedders
    if names is None:
        names = ["tfidf", "hash"]
        try:
            import sentence_transformers  # noqa: F401
            names.append("st")
        except ImportError:
            print("(sentence-transformers not installed: skipping 'st'. pip install sentence-transformers to add it.)")
    metric_demo()
    agree = rank_agreement(notes, qs)
    print(f"\n== 3. Find similar notes: {len(qs)} labeled queries, 5 relevant notes each, cosine on normalized vectors ==")
    card = {"n_notes": len(notes), "n_queries": len(qs), "metric_agreement": agree, "embedders": {}}
    rows = []
    for nm in names:
        r, per_q = evaluate(nm, notes, qs, a.show)
        card["embedders"][nm] = r
        for q, p in zip(qs, per_q):
            rows.append({"embedder": nm, "query_id": q["query_id"], "topic": q["topic"], "p@1": p["p@1"], "p@5": p["p@5"],
                         "r@10": p["r@10"], "top10": " ".join(map(str, p["top10"])), "scores": " ".join(map(str, p["scores"]))})
    print("\n  embedder  dim   P@1   P@3   P@5  R@5  R@10  note-to-note P@4  cos same/other topic  secs")
    for nm, r in card["embedders"].items():
        print(f"  {nm:8s} {r['dim']:4d}  {r['p@1']:.2f}  {r['p@3']:.2f}  {r['p@5']:.2f}  {r['r@5']:.2f}  {r['r@10']:.2f}"
              f"        {r['note_to_note_p@4']:.2f}             {r['mean_cos_same_topic']:.2f} / {r['mean_cos_other_topic']:.2f}       {r['seconds']}")
    card["cost"] = cost_block(notes, qs)
    json.dump(card, open("embedding_card.json", "w"), indent=1)
    with open("results_neighbors.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("\nwrote embedding_card.json and results_neighbors.csv")


if __name__ == "__main__":
    main()
```

### 4. Unit tests for the math (pytest)
```python
# Day 44: unit tests for the similarity math and the offline embedders. No API calls, no network.
#   pytest -q
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import embedders as E
from similarity import (cosine_scores, dot_scores, euclidean_dist, l2_normalize, precision_at_k,
                        recall_at_k, top_k)


def test_cosine_ignores_length():
    a, b = np.array([[1.0, 2, 0]]), np.array([[2.0, 4, 0]])
    assert np.isclose(cosine_scores(a, b)[0, 0], 1.0)
    assert dot_scores(a, b)[0, 0] == 10.0  # dot grows with length


def test_normalized_dot_equals_cosine_and_euclid_identity():
    rng = np.random.default_rng(44)
    X = l2_normalize(rng.normal(size=(6, 16)))
    assert np.allclose(X @ X.T, cosine_scores(X, X))
    assert np.allclose(euclidean_dist(X, X) ** 2, 2 - 2 * (X @ X.T), atol=1e-9)


def test_same_ranking_after_normalizing():
    rng = np.random.default_rng(7)
    Q, D = l2_normalize(rng.normal(size=(4, 8))), l2_normalize(rng.normal(size=(30, 8)))
    a, _ = top_k(Q, D, 5, "cosine"); b, _ = top_k(Q, D, 5, "dot"); c, _ = top_k(Q, D, 5, "euclidean")
    assert (a == b).all() and (a == c).all()


def test_top_k_sorted_and_excludes_self():
    X = l2_normalize(np.eye(3) + 0.1)
    idx, sc = top_k(X, X, 2, exclude_self=True)
    assert all(i not in row for i, row in enumerate(idx))
    assert (np.diff(sc, axis=1) <= 0).all()


def test_precision_recall_hand_example():
    got, rel = [3, 9, 1, 7, 5], {1, 2, 3, 4, 5}
    assert precision_at_k(got, rel, 1) == 1.0
    assert precision_at_k(got, rel, 5) == 0.6
    assert recall_at_k(got, rel, 3) == 0.4


def test_hash_embedder_is_deterministic_and_unit_length():
    e = E.HashEmbedder()
    a, b = e.embed(["CHF exacerbation"]), e.embed(["CHF exacerbation"])
    assert np.array_equal(a, b) and np.isclose(np.linalg.norm(a), 1.0)


def test_tfidf_drops_unknown_words():
    e = E.TfidfEmbedder().fit(["heart failure diuretics", "hip replacement walker"])
    v = e.embed(["zebra"])
    assert v.shape == (1, len(e.vocab)) and not v.any()  # a word it never saw gives an all-zero vector
```

### 5. The same search in Snowflake: AI_EMBED, VECTOR, VECTOR_COSINE_SIMILARITY (reference, run in Snowsight)
```sql
USE WAREHOUSE DS90_XS;              -- X-Small, AUTO_SUSPEND = 60 (created on Day 37)
CREATE SCHEMA IF NOT EXISTS DS90.DAY44;
USE SCHEMA DS90.DAY44;
-- Load clinical_snippets.csv with Snowsight > Create > Table > From file, as CLINICAL_SNIPPETS
-- (NOTE_ID NUMBER, PATIENT_ID VARCHAR, TOPIC VARCHAR, NOTE_TEXT VARCHAR).

CREATE OR REPLACE TABLE SNIPPET_VECS AS
SELECT NOTE_ID, TOPIC, NOTE_TEXT,
       AI_EMBED('snowflake-arctic-embed-m-v1.5', NOTE_TEXT) AS EMB     -- VECTOR(FLOAT, 768)
FROM CLINICAL_SNIPPETS;

-- Brute-force nearest neighbors, the same as top_k() in similarity.py
WITH q AS (
  SELECT AI_EMBED('snowflake-arctic-embed-m-v1.5',
                  'patient going home on diuretics after fluid buildup from a weak heart') AS QV)
SELECT s.NOTE_ID, s.TOPIC, ROUND(VECTOR_COSINE_SIMILARITY(s.EMB, q.QV), 3) AS COS
FROM SNIPPET_VECS s, q
ORDER BY COS DESC
LIMIT 5;

-- Note-to-note: the 4 nearest other notes for note 1
SELECT b.NOTE_ID, b.TOPIC, ROUND(VECTOR_COSINE_SIMILARITY(a.EMB, b.EMB), 3) AS COS
FROM SNIPPET_VECS a JOIN SNIPPET_VECS b ON a.NOTE_ID = 1 AND b.NOTE_ID <> 1
ORDER BY COS DESC LIMIT 4;

ALTER WAREHOUSE DS90_XS SUSPEND;    -- optional, it auto-suspends after 60 seconds anyway
```

### 6. Push to GitHub
```bash
cd ~/ds-genai-90-days
mkdir -p day44        # copy the exercise files, including tests/, .gitignore and .env.example, into day44/
cd day44 && pip install -r requirements.txt
python build_snippets.py && python day44_embeddings_eval.py && pytest -q && cd ..
git status            # check: no .env, no keys, no results_neighbors.csv
git add day44
git commit -m "Day 44: embeddings basics with cosine vs dot vs Euclidean, brute-force nearest neighbors and a precision@k eval on simulated notes"
git push
```

## Local run output (lesson box, offline)
```
$ python3 build_snippets.py
wrote clinical_snippets.csv (40 simulated snippets, 8 topics) and similarity_queries.csv (8 labeled queries, 5 relevant notes each)

$ python3 day44_embeddings_eval.py --embedders tfidf hash
== 1. Cosine vs dot vs Euclidean (toy vectors) ==
  a vs b = 2a (same direction, twice as long): dot 10.00  cosine 1.000  euclidean 2.236
  a vs c (different direction): dot 4.00  cosine 0.763  euclidean 1.581
  Raw: dot and euclidean disagree about which is closer. Cosine says b points the same way as a.
  After L2 normalize: a.b 1.000  a.c 0.763; |a-b|^2 0.000 = 2 - 2*cos 0.000; |a-c|^2 0.474 = 0.474

== 2. Does the metric change the top 5? (raw TF-IDF counts, 8 queries) ==
  raw       : top-5 overlap with cosine  dot 0.85  euclidean 0.53
  normalized: top-5 overlap with cosine  dot 1.00  euclidean 1.00
  Raw vector length vs note length (words): correlation 0.93. Normalize, and all three give the same ranking.

== 3. Find similar notes: 8 labeled queries, 5 relevant notes each, cosine on normalized vectors ==

  embedder  dim   P@1   P@3   P@5  R@5  R@10  note-to-note P@4  cos same/other topic  secs
  tfidf     369  0.88  0.62  0.60  0.60  0.73        0.26             0.05 / 0.02       0.0
  hash      256  0.50  0.38  0.33  0.33  0.48        0.17             0.16 / 0.12       0.0

== 4. Cost (estimate: characters / 4) ==
  This run: 1,301 tokens (40 notes + 8 queries, about 30 tokens per note)
  API at $0.02/1M tokens = $0.00002 per 1K tokens: this run $0.000026; 1 million notes like these about $0.59
  Snowflake AI_EMBED arctic-embed-m-v1.5 at 0.03 credits/1M tokens: this run 0.000039 credits; 1 million notes about 0.89 credits (plus warehouse time)

wrote embedding_card.json and results_neighbors.csv

(sentence-transformers 6.3.0 + torch 2.15.0 CPU installed for the next runs)
$ python day44_embeddings_eval.py --show 1
== 1. Cosine vs dot vs Euclidean (toy vectors) ==
  a vs b = 2a (same direction, twice as long): dot 10.00  cosine 1.000  euclidean 2.236
  a vs c (different direction): dot 4.00  cosine 0.763  euclidean 1.581
  Raw: dot and euclidean disagree about which is closer. Cosine says b points the same way as a.
  After L2 normalize: a.b 1.000  a.c 0.763; |a-b|^2 0.000 = 2 - 2*cos 0.000; |a-c|^2 0.474 = 0.474

== 2. Does the metric change the top 5? (raw TF-IDF counts, 8 queries) ==
  raw       : top-5 overlap with cosine  dot 0.85  euclidean 0.53
  normalized: top-5 overlap with cosine  dot 1.00  euclidean 1.00
  Raw vector length vs note length (words): correlation 0.93. Normalize, and all three give the same ranking.

== 3. Find similar notes: 8 labeled queries, 5 relevant notes each, cosine on normalized vectors ==

  [tfidf] query 1: "patient going home on diuretics after fluid buildup from a weak heart" (relevant: heart_failure)
   1. HIT  cos 0.207  note  2 [heart_failure] CHF exacerbation, volume overloaded on arrival. Responded to diuretics...
   2. miss cos 0.187  note 35 [afib] Paroxysmal atrial fibrillation, racing heart at night. Heart monitor f...
   3. miss cos 0.155  note  8 [copd] Emphysema patient, 40 pack-year smoker, short of breath walking to the...
   4. HIT  cos 0.143  note  4 [heart_failure] Fluid overload with orthopnea, needed three pillows to sleep. BNP elev...
   5. miss cos 0.136  note 22 [hip_replacement] Status post left THA. Pain controlled with oral medications. Hip preca...

  [hash] query 1: "patient going home on diuretics after fluid buildup from a weak heart" (relevant: heart_failure)
   1. miss cos 0.312  note  8 [copd] Emphysema patient, 40 pack-year smoker, short of breath walking to the...
   2. miss cos 0.274  note 18 [diabetes] High blood sugar with dehydration in a patient who stopped her diabete...
   3. HIT  cos 0.238  note  3 [heart_failure] Shortness of breath and ankle edema from reduced ejection fraction. St...
   4. miss cos 0.228  note 10 [copd] Worsening breathlessness and sputum change in a patient with chronic b...
   5. miss cos 0.223  note 20 [diabetes] Hyperglycemic episode, HbA1c 9.8. Started on a GLP-1 agonist, given a ...

  [st] query 1: "patient going home on diuretics after fluid buildup from a weak heart" (relevant: heart_failure)
   1. HIT  cos 0.570  note  2 [heart_failure] CHF exacerbation, volume overloaded on arrival. Responded to diuretics...
   2. HIT  cos 0.498  note  1 [heart_failure] Admitted for acute on chronic heart failure with leg swelling. Diurese...
   3. HIT  cos 0.426  note  3 [heart_failure] Shortness of breath and ankle edema from reduced ejection fraction. St...
   4. miss cos 0.410  note 26 [sepsis_uti] Sepsis from a urinary source with fever and low blood pressure. Urine ...
   5. miss cos 0.382  note 29 [sepsis_uti] UTI that progressed to sepsis. Foley catheter removed. Discharged on a...

  embedder  dim   P@1   P@3   P@5  R@5  R@10  note-to-note P@4  cos same/other topic  secs
  tfidf     369  0.88  0.62  0.60  0.60  0.73        0.26             0.05 / 0.02       0.0
  hash      256  0.50  0.38  0.33  0.33  0.48        0.17             0.16 / 0.12       0.0
  st        384  1.00  0.96  0.85  0.85  0.95        0.74             0.45 / 0.21       0.6

== 4. Cost (estimate: characters / 4) ==
  This run: 1,301 tokens (40 notes + 8 queries, about 30 tokens per note)
  API at $0.02/1M tokens = $0.00002 per 1K tokens: this run $0.000026; 1 million notes like these about $0.59
  Snowflake AI_EMBED arctic-embed-m-v1.5 at 0.03 credits/1M tokens: this run 0.000039 credits; 1 million notes about 0.89 credits (plus warehouse time)

wrote embedding_card.json and results_neighbors.csv

$ python day44_embeddings_eval.py --show 7 (only the query 7 view shown)
  [tfidf] query 7: "irregular fast heart rhythm, started on a blood thinner" (relevant: afib)
   1. HIT  cos 0.352  note 34 [afib] A-fib with RVR in the setting of infection. Rhythm controlled, blood t...
   2. HIT  cos 0.285  note 33 [afib] Irregular heartbeat and fluttering in the chest. Converted to sinus rh...
   3. HIT  cos 0.170  note 35 [afib] Paroxysmal atrial fibrillation, racing heart at night. Heart monitor f...
   4. HIT  cos 0.140  note 31 [afib] Atrial fibrillation with rapid ventricular response, heart rate 140. R...
   5. miss cos 0.079  note 28 [sepsis_uti] Kidney infection with flank pain and rigors, pyelonephritis on CT. Blo...
  [hash] query 7: "irregular fast heart rhythm, started on a blood thinner" (relevant: afib)
   1. miss cos 0.254  note 18 [diabetes] High blood sugar with dehydration in a patient who stopped her diabete...
   2. miss cos 0.248  note 20 [diabetes] Hyperglycemic episode, HbA1c 9.8. Started on a GLP-1 agonist, given a ...
   3. HIT  cos 0.243  note 33 [afib] Irregular heartbeat and fluttering in the chest. Converted to sinus rh...
   4. miss cos 0.219  note 21 [hip_replacement] Elective total hip replacement on the right. Physical therapy started ...
   5. HIT  cos 0.208  note 34 [afib] A-fib with RVR in the setting of infection. Rhythm controlled, blood t...
  [st] query 7: "irregular fast heart rhythm, started on a blood thinner" (relevant: afib)
   1. HIT  cos 0.544  note 35 [afib] Paroxysmal atrial fibrillation, racing heart at night. Heart monitor f...
   2. HIT  cos 0.533  note 33 [afib] Irregular heartbeat and fluttering in the chest. Converted to sinus rh...
   3. HIT  cos 0.493  note 31 [afib] Atrial fibrillation with rapid ventricular response, heart rate 140. R...
   4. HIT  cos 0.483  note 34 [afib] A-fib with RVR in the setting of infection. Rhythm controlled, blood t...
   5. HIT  cos 0.465  note 32 [afib] New onset AFib found on ECG after palpitations. CHA2DS2-VASc score 3, ...

$ pytest -q
7 passed in 0.06s

$ (lesson box only) ApiEmbedder against a LOCAL FAKE /v1/embeddings server, dummy key, no real API
40 passages in 2 requests (32 + 8), 1 query request; path /v1/embeddings; Authorization: Bearer; body keys encoding_format, input, model;
inputs prefixed "passage: " / "query: "; replies returned out of order on purpose and the client put them back in input order. shape (40, 8).
```

## What ran, and what did not (note)
Ran on the lesson box: build_snippets.py, day44_embeddings_eval.py with TF-IDF and the hash mock (system Python, numpy only), the same script with all-MiniLM-L6-v2 added (sentence-transformers 6.3.0 and torch 2.15.0 CPU installed in a separate venv; the model was downloaded from Hugging Face, about 90 MB), --show views for queries 1 and 7, and pytest (7 passed). The embedding API client (ApiEmbedder) was exercised only against a local fake server with a dummy key: request path, Bearer header, body keys, batching (32 + 8), query/passage prefixes and re-sorting replies by index. That is a plumbing test, not a model result. Did not run: any real embedding API call (the lesson box has no API key, and none was created) and any Snowflake query (there is no Snowflake connection or config on the lesson box). The Snowflake SQL is reference only. Token counts are a characters-divided-by-4 estimate. The test set is tiny and simulated (8 queries), so the P@k numbers show the method; your own runs decide real quality.

## Coming up: Days 45-54
Planned outline for Days 45-54 (details may shift; the small local model moved up to today):
- Day 45: vector search: store vectors in a table (Snowflake VECTOR type) and a small local vector index.
- Day 46: embeddings in Cortex vs a local model, chunking choices for longer notes.
- Days 47-48: cost, latency and safety habits: batching and caching, PHI redaction, prompt injection basics.
- Days 49-53: hybrid search (keywords + vectors), reranking, retrieval metrics.
- Day 54: mini project, semantic search over simulated clinical documents with an evaluation and a cost log.

## Tomorrow (Day 45)
Vector search: store the note vectors in a table (Snowflake VECTOR type) and in a small local vector index, so search keeps working as the notes grow.

## Printables
- Cheat sheet: `day44_v1_cheat_sheet.png`
- Infographic: `day44_v2_infographic.png`
- Code worksheet: `day44_v3_worksheet.png`
- Practice quiz: `day44_v4_quiz.png`
- PDF: `day44_lesson.pdf`

## Podcast script
(Audio: `day44_podcast.mp3`)

Welcome to day forty four of the ninety day Data Analyst to Data Scientist plan. For three days you have been asking a language model to read simulated discharge notes and hand back clean JSON. Today we switch to a different tool from the same family: embeddings. This is the idea underneath semantic search, and underneath the Cortex Search service you tried on day thirty eight.

So what is an embedding? It is a list of numbers that stands for a piece of text. A small model might give you three hundred eighty four numbers per note. The trick is how those numbers are made. A trained embedding model places texts with similar meaning close together, so two notes about heart failure end up pointing in nearly the same direction, even if one says congestive heart failure and the other says weak heart and water pills.

How do you measure close? There are three common choices. The dot product multiplies the numbers pair by pair and adds them up. Euclidean distance is the straight line gap between two points. Cosine similarity looks only at the angle between two vectors and ignores how long they are. For text, cosine is the usual default. Here is why length matters. With simple word count vectors, a long note has a long vector, just because it has more words. In today's run, vector length and note length had a correlation of zero point nine three. On those raw vectors, the top five results by dot product matched cosine only eighty five percent of the time, and Euclidean only fifty three percent. Then the fix: normalize every vector to length one. After that, the dot product is the cosine, Euclidean distance gives exactly the same ranking, and all three methods agreed one hundred percent.

Next, nearest neighbor search. You embed every note once and store the vectors. When a question comes in, you embed the question with the same model, score it against every note, sort, and keep the top five. With forty notes that takes no time at all, and plain numpy is enough. When you have millions of notes, you need a vector index, which is where we are heading.

But how do you know the search is any good? You build a tiny labeled test. Today there are forty simulated snippets across eight topics, and eight search questions written in plain words, each with five correct notes. Precision at five asks: of the five notes returned, how many are right? Recall asks: of all the right notes, how many did we find? Guessing at random would give a precision at five of about zero point one two.

Three embedders ran on the lesson computer, all offline. First, TF-IDF, which only matches words. It scored zero point six zero at five. It found notes that shared words with the question, and missed notes that used different words for the same thing. Second, a mock embedder that hashes letter patterns. It has the right shape for testing your code, but no meaning, and it scored zero point three three, not far above random. Third, a small open model called all MiniLM, running on a laptop processor. It scored zero point eight five, and when each note looked for its four nearest neighbors, seventy four percent of them were on the same topic, compared with twenty six percent for TF-IDF.

A few honest notes. These are simulated snippets and a tiny test set, so treat the numbers as a demonstration of the method. No paid embedding API was called, and no Snowflake query was run. The lesson shows the API request shape, and you can run it yourself with a key in your environment. Cost is small: about thirty tokens per note means a million notes would be roughly sixty cents at two cents per million tokens. In Snowflake, the AI embed function writes a vector column, and vector cosine similarity scores it, on your extra small warehouse.

Tomorrow, on day forty five, we store these vectors properly and search them: vector tables in Snowflake and a small local vector index, so search keeps working when the notes grow from forty to forty thousand. See you then.
