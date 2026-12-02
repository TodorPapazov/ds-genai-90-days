# Day 47: Hybrid search: BM25 keyword scoring plus vector scores, weighted blend and Reciprocal Rank Fusion, cross-encoder reranking, recall@k and MRR on simulated discharge summaries, Snowflake Cortex Search reference

## Concept
Day 46 cut long notes into chunks and searched them with one embedding model. Embeddings match meaning ('water pill' finds furosemide) but can stumble on exact terms: drug names, lab values, codes. Keyword search is the opposite. Its classic scoring, BM25, adds points for each query word in a chunk, weighted by idf (rare words count more), with saturation (k1: the 5th repeat adds little) and length normalization (b: long chunks get a penalty). Hybrid search runs both and merges the lists. Two common ways: a weighted sum after per-query normalization (min-max or z-score; alpha = weight on dense), or Reciprocal Rank Fusion (RRF: each list gives 1 / (k + rank), k = 60 by default; ranks only, so no scale problems). A reranker then reorders a short list: a cross-encoder reads the query and each candidate together, which is more accurate than comparing two separate vectors but much slower, so it only sees the top 20. It can never fix what retrieval missed: recall@20 is its ceiling. Lesson-box run (80 simulated notes, 1144 section chunks, 84 labeled queries: 42 paraphrases + 42 keyword searches): recall@5 / MRR@10 for BM25 0.73/0.71, MiniLM 0.61/0.58, RRF 0.71/0.67, RRF + cross-encoder 0.77/0.77. On the hard paraphrase queries recall@5 went from 0.45 (BM25) and 0.40 (MiniLM) to 0.57. With a weak numpy dense fallback, blending made results worse than BM25: hybrid needs two decent legs. No Snowflake query was run (no connection on the lesson box). Cortex Search is hybrid by default (keyword + vector + semantic reranker); the reference SQL and Python show scoring_config weights and turning the reranker off. Next: Day 48, cost and latency habits (batching, caching, timing each stage).

## Keyword vs dense vs hybrid at a glance
| | BM25 (keyword) | Dense (embeddings) | Hybrid + rerank |
| --- | --- | --- | --- |
| Matches | exact words, weighted by rarity | meaning, synonyms, paraphrases | both, then a closer second look |
| Strong on | drug names, lab values, codes, IDs | plain-language questions | mixed real-world queries |
| Weak on | synonyms ('water pill' vs furosemide) | rare terms, numbers, new jargon | cost and latency of the reranker; needs two decent legs |
| Knobs | k1 (saturation), b (length penalty) | model, chunking | alpha or RRF k, candidate count for the reranker |
| Cost | tiny (inverted index) | embedding every chunk once | plus about 0.1 s per query for a CPU cross-encoder on 20 candidates |

## Two ways to fuse
| | Weighted sum | Reciprocal Rank Fusion |
| --- | --- | --- |
| Uses | scores, normalized per query (min-max or z-score) | ranks only: sum of 1 / (k + rank) |
| Tuning | alpha (weight on dense); check it on held-out queries | k (60 is the common default) |
| Pitfall | raw scales differ (cosine 0 to 1, BM25 0 to 15+); one outlier can dominate | ignores how confident each list is |

## Key numbers
- **Data:** 80 SIMULATED discharge summaries (Day 46 generator) cut into 1144 section-aware chunks (<= 800 characters, [SECTION] prefix); 84 labeled queries: 42 plain-language paraphrases (Day 46) and 42 keyword-style searches written for the same facts
- **BM25 index:** 1,200 distinct terms, about 38 terms per chunk; numpy and an inverted index, about 0.1 ms per query. k1/b grid: recall@5 0.70 to 0.76 (defaults are fine)
- **recall@5 by query type:** BM25: semantic 0.45, keyword 1.00; dense MiniLM: semantic 0.40, keyword 0.81; blend 0.5: semantic 0.48, keyword 1.00; RRF k=60: semantic 0.50, keyword 0.93; RRF + rerank: semantic 0.57, keyword 0.98
- **recall@5 / MRR@10, all queries:** BM25 0.73/0.71, dense MiniLM 0.61/0.58, blend 0.5 0.74/0.73, RRF k=60 0.71/0.67, RRF + rerank 0.77/0.77
- **They miss different queries:** right chunk in the top 5: both 47, only BM25 14, only MiniLM 4, neither 19
- **Weighted blend sweep:** best alpha 0.6 (recall@5 0.75, MRR 0.74); 2-fold check (tune on half the facts): test MRR 0.74 and 0.70
- **RRF k:** k = 1: MRR 0.72; k = 60: MRR 0.67 (recall@10 0.79 either way)
- **Reranking the top 20 (RRF):** recall@20 ceiling 0.83; MRR 0.67 -> lexical mock 0.70, cross-encoder 0.77 (about 128 ms per query on CPU)
- **Snowflake estimate (not run):** notes 1-30: 427 chunks, about 33,386 tokens to embed (about 0.0010 AI credits), about 1.5 MB indexed, serving about 0.009 AI credits per month while resumed (6.3 per GB-month) plus X-Small warehouse time

## Why it matters for healthcare data science jobs
Clinical search mixes two kinds of questions: exact ones (a drug, a lab value, a code) and plain-language ones. Many Gen AI postings in healthcare mention retrieval, RAG or search over documents, and production systems (Elasticsearch, OpenSearch, Snowflake Cortex Search) are hybrid for exactly this reason. Today you built each piece by hand on simulated discharge summaries: BM25 scoring, score normalization, a weighted blend, Reciprocal Rank Fusion and a cross-encoder reranker, and you measured each step with recall@k and MRR by query type, including where hybrid did not help. After you run it, you can honestly say you built and evaluated a hybrid retrieval pipeline with reranking on clinical-style practice data, and wrote the matching Snowflake Cortex Search code. It is a learning project on simulated data, not production experience.

## Docs checked (Dec 2, 2026)
- Snowflake: Query a Cortex Search Service (scoring_config weights for texts, vectors and reranker; "reranker": "none"; filters): https://docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-search/query-cortex-search-service
- Snowflake: Understanding cost for Cortex Search Services (warehouse, embedding, serving per GB-month while resumed): https://docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-search/cortex-search-costs
- Snowflake Service Consumption Table (Cortex Search serving 6.3 AI credits per GB-month; snowflake-arctic-embed-m-v1.5 0.03 AI credits per 1M tokens): https://www.snowflake.com/legal-files/CreditConsumptionTable.pdf
- Snowflake CREATE CORTEX SEARCH SERVICE: https://docs.snowflake.com/en/sql-reference/sql/create-cortex-search
- Reciprocal Rank Fusion: Cormack, Clarke and Buettcher, SIGIR 2009 (k = 60).
- Cross-encoder reranker used locally: https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2
- Versions on the lesson box: numpy 2.5.5, pandas 3.0.6, matplotlib 3.11.2, sentence-transformers 6.3.0, torch 2.15.0 (CPU), pytest 9.2.0, Python 3.13.
- Uncertain: credit rates change, check the consumption table before running. The index size estimate (768 x 4 bytes + text per row) follows the Snowflake cost docs formula; the real size can differ.

## Hands-on (60-90 min)
- [ ] pip install -r requirements.txt in conda env ds90. Copy the Day 47 exercise files, including tests/ and .gitignore, into day47/. Optional: pip install sentence-transformers.
- [ ] python queries_gen.py. Open hybrid_queries.csv and compare the semantic and keyword query for the same fact_id. Which one shares more words with the note?
- [ ] Read hybrid.py (snippet 1): bm25_tokens, BM25.fit, BM25.score. Section 2 of the run scores 'lactate 4.8' term by term: which term adds more, and why?
- [ ] python day47_hybrid.py --dense lsa --reranker lexical (numpy only, seconds). Is the hybrid better than BM25 alone here? Why not?
- [ ] Full run: python day47_hybrid.py. Section 3: recall@5 for BM25 vs MiniLM on semantic and on keyword queries. How many queries did only one of them find?
- [ ] Section 4: the alpha sweep. Which alpha is best, and what does the 2-fold check say? Why is reporting the best alpha tuned on the same queries optimistic?
- [ ] Section 5: RRF with k = 1, 10, 60, 200. Which k wins here? Why does RRF not need score normalization?
- [ ] Section 6: the recall@20 ceiling, the reranker's MRR gain, and its latency per query. Worth it for your use case?
- [ ] Section 7: one query through every stage. Find a query the reranker made worse. What does that teach you about averages?
- [ ] Your turn: set CAND = 50 and rerun. Does the ceiling rise? Does MRR? What happens to latency?
- [ ] pytest -q (12 passed). Add a test: rrf(A, A) ranks items in the same order as A.
- [ ] Optional, Snowsight: run snowflake_cortex_search_note.md (snippet 5) on DS90_XS (X-Small, auto-suspend 60), notes 1-30 only. Compare default vs reranker off. Suspend, then drop the service.
- [ ] Fill in 'My results' in day47/README.md, check git status (no results_*.csv, no keys), then commit and push (snippet 6).

## Code
Exercise files: `exercise/hybrid.py`, `exercise/day47_hybrid.py`, `exercise/queries_gen.py`, `exercise/notes_gen.py`, `exercise/chunking.py`, `exercise/retrieval_eval.py`, `exercise/embedders.py`, `exercise/tests/test_hybrid.py`, `exercise/discharge_notes.csv`, `exercise/hybrid_queries.csv`, `exercise/pytest.ini`, `exercise/hybrid_card.json`, `exercise/requirements.txt`, `exercise/snowflake_cortex_search_note.md`, `exercise/.gitignore`, `exercise/run_output.txt`, `exercise/README.md`. The Day 46 generator, chunker and eval code are reused unchanged and included in the exercise folder and the zip.

### 1. BM25, normalization, weighted blend, RRF and a mock reranker (hybrid.py)
```python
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
```

### 2. The full experiment: BM25 vs dense, alpha sweep with a 2-fold check, RRF, cross-encoder reranking (Python)
```python
# Day 47: hybrid search on (SIMULATED) discharge summaries: BM25 keywords + dense vectors, blended two ways, then reranked.
#   python day47_hybrid.py                          # MiniLM dense + cross-encoder reranker if installed, else numpy fallbacks
#   python day47_hybrid.py --dense lsa --reranker lexical   # numpy only, a few seconds, no model download
# Sections: 1 data and index, 2 one BM25 score by hand, 3 BM25 vs dense, 4 weighted blend sweep (+ 2-fold check),
#           5 Reciprocal Rank Fusion, 6 reranking the top 20, 7 one query through every stage, 8 Snowflake estimate (not run)
import argparse, json, time
import numpy as np
import pandas as pd
import embedders as E
import hybrid as H
from chunking import chunk_note, est_tokens
from queries_gen import build
from retrieval_eval import first_hit_ranks

CE_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"  # small public reranker, about 90 MB, CPU is fine
CAND = 20                                          # how many fused candidates the reranker reads per query
SERVING_PER_GB_MONTH = 6.3                         # Cortex Search serving, AI credits per GB-month (consumption table, Dec 2026)
EMBED_PER_M = 0.03                                 # snowflake-arctic-embed-m-v1.5, AI credits per 1M tokens


def metrics(ranks):
    r = np.asarray(ranks)
    out = {f"recall@{k}": float(np.mean((r > 0) & (r <= k))) for k in (1, 3, 5, 10)}
    out["mrr@10"] = float(np.mean(np.where(r > 0, 1.0 / np.maximum(r, 1), 0.0)))
    return out


def by_type(ranks, qtypes):
    qtypes = np.asarray(qtypes)
    return {t: metrics(ranks[qtypes == t]) for t in ["semantic", "keyword"]} | {"all": metrics(ranks)}


def order_matrix(orders, n):
    """Turn per-query candidate orders into a score matrix first_hit_ranks can read (non-candidates = -inf)."""
    S = np.full((len(orders), n), -np.inf)
    for i, o in enumerate(orders):
        S[i, o] = len(o) - np.arange(len(o))
    return S


class LSA:
    """numpy dense FALLBACK (not a neural model): TF-IDF vectors squeezed to 128 dimensions with an SVD.
    Words that often appear together end up close, so it is 'dense' but it still only knows this corpus."""
    name = "lsa"

    def fit(self, docs, dim=128):
        self.t = E.TfidfEmbedder().fit(docs)
        X = self.t.embed(docs)
        _, _, Vt = np.linalg.svd(X, full_matrices=False)
        self.V = Vt[:dim].T
        return self

    def embed(self, texts):
        Z = self.t.embed(texts) @ self.V
        return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", default="auto", help="st (MiniLM), lsa (numpy fallback) or auto")
    ap.add_argument("--reranker", default="auto", help="ce (cross-encoder), lexical (mock), none or auto")
    a = ap.parse_args()
    notes, qdf = build()
    queries = qdf.to_dict("records")
    qtext, qtype = [q["query"] for q in queries], qdf.qtype.values
    chunks = []
    for r in notes.itertuples():
        chunks += chunk_note(r.note_id, r.text, "section", max_chars=800, header_prefix=True)
    texts = [c["embed_text"] for c in chunks]
    card = {"queries": len(queries), "n_semantic": int((qtype == "semantic").sum()), "n_keyword": int((qtype == "keyword").sum()),
            "chunks": len(chunks), "notes": len(notes)}

    # 1. data and the keyword index
    t0 = time.perf_counter()
    bm = H.BM25().fit(texts)
    t_idx = time.perf_counter() - t0
    print(f"== 1. Data: {len(notes)} SIMULATED discharge summaries -> {len(chunks)} section-aware chunks (<= 800 chars, [SECTION] prefix) ==")
    print(f"  {len(queries)} labeled queries: {card['n_semantic']} semantic paraphrases (Day 46) + {card['n_keyword']} keyword-style searches (new)")
    print(f"  BM25 inverted index: {len(bm.idf):,} distinct terms, {bm.avg:.0f} terms per chunk on average, built in {t_idx * 1000:.0f} ms")
    ex = qdf[qdf.fact_id == 6]
    for r in ex.itertuples():
        print(f"  {r.qtype:8s} q{r.qid}: {r.query!r} -> BM25 terms {H.bm25_tokens(r.query)}")
    print("  (one query = 0.024 of recall within a 42-query type, 0.012 across all 84)\n")
    card["bm25_terms"], card["bm25_avg_len"] = len(bm.idf), bm.avg

    # 2. one BM25 score, term by term
    q = "lactate 4.8"
    s = bm.score(q)
    top = int(np.argmax(s))
    c = H.Counter(H.bm25_tokens(texts[top]))
    print(f"== 2. BM25 by hand: query {q!r}, best chunk = note {chunks[top]['note_id']} [{chunks[top]['section']}], {int(bm.len[top])} terms ==")
    rows = []
    for t in H.bm25_tokens(q):
        tf = c.get(t, 0)
        n_t = len(bm.postings.get(t, []))
        part = bm.idf.get(t, 0) * tf * (bm.k1 + 1) / (tf + bm.k1 * (1 - bm.b + bm.b * bm.len[top] / bm.avg)) if tf else 0.0
        rows.append({"term": t, "chunks_with_term": n_t, "idf": bm.idf.get(t, 0.0), "tf": tf, "contribution": part})
    print(pd.DataFrame(rows).to_string(index=False, float_format="{:.2f}".format))
    rare = max(rows, key=lambda r: r["idf"])
    print(f"  total {s[top]:.2f}  (k1 = {bm.k1}, b = {bm.b}; the rarest term, {rare['term']!r} in {rare['chunks_with_term']} chunk(s), adds the most)")
    card["bm25_example"] = {"query": q, "rows": rows, "total": float(s[top]), "note_id": chunks[top]["note_id"], "section": chunks[top]["section"]}
    grid = []
    for k1 in (0.9, 1.5):
        for b in (0.0, 0.75, 1.0):
            r = first_hit_ranks(H.BM25(k1, b).fit(texts).score_many(qtext), chunks, queries, 10)
            grid.append({"k1": k1, "b": b, **{k: v for k, v in metrics(r).items() if k in ("recall@5", "mrr@10")}})
    print("  k1 / b grid (all 84 queries):", "  ".join(f"k1={g['k1']} b={g['b']}: R@5 {g['recall@5']:.2f}" for g in grid))
    card["bm25_grid"] = grid
    print()

    # 3. BM25 vs dense
    dense_name = a.dense
    if dense_name in ("auto", "st"):
        try:
            emb = E.STEmbedder()
            dense_name = "st"
        except Exception as e:
            if a.dense == "st":
                raise
            print(f"(sentence-transformers not available: {type(e).__name__}; using the numpy LSA fallback)")
            dense_name = "lsa"
    if dense_name == "lsa":
        emb = LSA().fit(texts)
    t0 = time.perf_counter()
    C = emb.embed(texts)
    t_emb = time.perf_counter() - t0
    t0 = time.perf_counter()
    Qv = emb.embed(qtext)
    D = Qv @ C.T
    t_dq = (time.perf_counter() - t0) / len(queries)
    t0 = time.perf_counter()
    K = bm.score_many(qtext)
    t_kq = (time.perf_counter() - t0) / len(queries)
    tf = E.TfidfEmbedder().fit(texts)
    T = tf.embed(qtext) @ tf.embed(texts).T
    label = {"st": "dense MiniLM", "lsa": "dense LSA (numpy fallback)"}[dense_name]
    card["dense"], card["dense_label"] = dense_name, label
    R = {"BM25": first_hit_ranks(K, chunks, queries, 10), label: first_hit_ranks(D, chunks, queries, 10),
         "TF-IDF cosine (Day 44)": first_hit_ranks(T, chunks, queries, 10)}
    print(f"== 3. Keyword vs dense ({label}; chunks embedded in {t_emb:.1f} s) ==")
    base = []
    for name, r in R.items():
        for t, m in by_type(r, qtype).items():
            base.append({"method": name, "qtype": t, **m})
    bdf = pd.DataFrame(base)
    print(bdf.pivot(index="method", columns="qtype", values="recall@5")[["semantic", "keyword", "all"]]
          .to_string(float_format="{:.2f}".format, header=["R@5 semantic", "R@5 keyword", "R@5 all"]))
    print(bdf.pivot(index="method", columns="qtype", values="mrr@10")[["semantic", "keyword", "all"]]
          .to_string(float_format="{:.2f}".format, header=["MRR semantic", "MRR keyword", "MRR all"]))
    rb, rd = R["BM25"], R[label]
    hit = lambda r: (r > 0) & (r <= 5)
    ov = {"both": int(np.sum(hit(rb) & hit(rd))), "bm25_only": int(np.sum(hit(rb) & ~hit(rd))),
          "dense_only": int(np.sum(~hit(rb) & hit(rd))), "neither": int(np.sum(~hit(rb) & ~hit(rd)))}
    print(f"  top 5 overlap: both found {ov['both']}, only BM25 {ov['bm25_only']}, only dense {ov['dense_only']}, neither {ov['neither']}"
          "  -> they miss DIFFERENT queries, which is why blending can help")
    print(f"  latency per query: BM25 {t_kq * 1000:.1f} ms, dense (embed query + dot products) {t_dq * 1000:.1f} ms")
    card["baselines"], card["overlap"] = base, ov
    card["latency_ms"] = {"bm25": t_kq * 1000, "dense": t_dq * 1000, "embed_chunks_s": t_emb}
    print()

    # 4. weighted blend, alpha sweep
    print("== 4. Weighted blend: alpha * dense + (1 - alpha) * BM25, after per-query normalization ==")
    sw = []
    for norm in (H.minmax, H.zscore):
        for alpha in np.round(np.linspace(0, 1, 11), 1):
            r = first_hit_ranks(H.blend(D, K, alpha, norm), chunks, queries, 10)
            for t, m in by_type(r, qtype).items():
                sw.append({"norm": norm.__name__, "alpha": float(alpha), "qtype": t, **m})
    sdf = pd.DataFrame(sw)
    tab = sdf[sdf.norm == "minmax"].pivot(index="alpha", columns="qtype", values="recall@5")[["semantic", "keyword", "all"]]
    tab["MRR all"] = sdf[(sdf.norm == "minmax") & (sdf.qtype == "all")].set_index("alpha")["mrr@10"]
    tab["R@5 all, zscore"] = sdf[(sdf.norm == "zscore") & (sdf.qtype == "all")].set_index("alpha")["recall@5"]
    print("  min-max normalization (R@5 by query type), plus z-score for comparison:")
    print(tab.to_string(float_format="{:.2f}".format))
    allmm = sdf[(sdf.norm == "minmax") & (sdf.qtype == "all")]
    best = allmm.sort_values(["mrr@10", "recall@5"], ascending=False).iloc[0]
    print(f"  best alpha on all 84 (by MRR): {best.alpha:.1f} -> R@5 {best['recall@5']:.2f}, MRR {best['mrr@10']:.2f}")
    # honest check: pick alpha on one half of the FACTS, score on the other half (both query types of a fact stay together)
    fold = (qdf.fact_id.values % 2 == 0)
    cv = []
    for tr in (fold, ~fold):
        Rs = {al: first_hit_ranks(H.blend(D, K, al, H.minmax), chunks, queries, 10) for al in np.round(np.linspace(0, 1, 11), 1)}
        al = max(Rs, key=lambda x: (metrics(Rs[x][tr])["mrr@10"], -abs(x - 0.5)))
        cv.append({"alpha": float(al), "train_mrr": metrics(Rs[al][tr])["mrr@10"], "test_mrr": metrics(Rs[al][~tr])["mrr@10"],
                   "test_r5": metrics(Rs[al][~tr])["recall@5"]})
    print("  2-fold check (tune alpha on half the facts, score the other half): "
          + "; ".join(f"alpha {c['alpha']:.1f}, train MRR {c['train_mrr']:.2f} -> test MRR {c['test_mrr']:.2f}" for c in cv))
    card["sweep"], card["best_alpha"], card["cv"] = sw, float(best.alpha), cv
    print()

    # 5. RRF
    print("== 5. Reciprocal Rank Fusion: score = 1/(k + rank in BM25) + 1/(k + rank in dense), no score scaling needed ==")
    rr = []
    for k in (1, 10, 60, 200):
        r = first_hit_ranks(H.rrf(D, K, k=k), chunks, queries, 10)
        for t, m in by_type(r, qtype).items():
            rr.append({"k": k, "qtype": t, **m})
    rdf = pd.DataFrame(rr)
    print(rdf[rdf.qtype == "all"].drop(columns="qtype").to_string(index=False, float_format="{:.2f}".format))
    card["rrf"] = rr
    print()

    # 6. rerank the top CAND fused candidates
    F_rrf = H.rrf(D, K, k=60)
    F_bl = H.blend(D, K, 0.5, H.minmax)
    cands = {"RRF k=60": np.argsort(-F_rrf, axis=1, kind="stable")[:, :CAND],
             "blend 0.5": np.argsort(-F_bl, axis=1, kind="stable")[:, :CAND]}
    rer = a.reranker
    ce = None
    if rer in ("auto", "ce"):
        try:
            from sentence_transformers import CrossEncoder
            ce = CrossEncoder(CE_MODEL, device="cpu")
            rer = "ce"
        except Exception as e:
            if a.reranker == "ce":
                raise
            print(f"(cross-encoder not available: {type(e).__name__}; using the lexical MOCK reranker only)")
            rer = "lexical"
    print(f"== 6. Rerank the top {CAND} fused candidates per query ==")
    rk, lat = [], {}
    for cname, cand in cands.items():
        ceil = first_hit_ranks(order_matrix(cand, len(chunks)), chunks, queries, CAND)
        for t, m in by_type(first_hit_ranks(order_matrix(cand, len(chunks)), chunks, queries, 10), qtype).items():
            rk.append({"candidates": cname, "reranker": "none (fused order)", "qtype": t, **m,
                       f"recall@{CAND}": float(np.mean(ceil[qtype == t] > 0)) if t != "all" else float(np.mean(ceil > 0))})
        runs = [("lexical mock", lambda i, o: H.lexical_rerank(qtext[i], [texts[j] for j in o]))]
        if ce is not None:
            runs.append(("cross-encoder", lambda i, o: ce.predict([(qtext[i], texts[j]) for j in o], batch_size=32, show_progress_bar=False)))
        for rname, fn in runs:
            t0 = time.perf_counter()
            orders = [H.rerank(o, fn(i, o)) for i, o in enumerate(cand)]
            lat[(cname, rname)] = (time.perf_counter() - t0) / len(queries) * 1000
            r = first_hit_ranks(order_matrix(orders, len(chunks)), chunks, queries, 10)
            for t, m in by_type(r, qtype).items():
                rk.append({"candidates": cname, "reranker": rname, "qtype": t, **m})
            if cname == "RRF k=60" and rname == ("cross-encoder" if ce is not None else "lexical mock"):
                R["hybrid RRF + rerank"] = r
    kdf = pd.DataFrame(rk)
    show = kdf[kdf.qtype == "all"].drop(columns="qtype")
    print(show.to_string(index=False, float_format="{:.2f}".format, na_rep=""))
    for (cname, rname), ms in lat.items():
        print(f"  {cname} + {rname}: {ms:.1f} ms per query for {CAND} candidates")
    print(f"  recall@{CAND} of the candidate list is the CEILING: a reranker can only reorder what retrieval found")
    card["rerank"], card["reranker"], card["rerank_ms"] = rk, rer, {f"{k[0]} | {k[1]}": v for k, v in lat.items()}
    print()

    # summary table used by the charts
    R["hybrid blend 0.5"] = first_hit_ranks(F_bl, chunks, queries, 10)
    R["hybrid RRF k=60"] = first_hit_ranks(F_rrf, chunks, queries, 10)
    order = ["BM25", label, "hybrid blend 0.5", "hybrid RRF k=60", "hybrid RRF + rerank"]
    summ = []
    for name in order:
        for t, m in by_type(R[name], qtype).items():
            summ.append({"method": name, "qtype": t, **m})
    smd = pd.DataFrame(summ)
    print(f"== Summary (reranker = {'cross-encoder ' + CE_MODEL if ce is not None else 'lexical MOCK'}) ==")
    print(smd[smd.qtype != "all"].pivot(index="method", columns="qtype", values="recall@5").loc[order, ["semantic", "keyword"]]
          .rename(columns={"semantic": "R@5 semantic", "keyword": "R@5 keyword"}).join(smd[smd.qtype == "all"].set_index("method")[["recall@1", "recall@5", "recall@10", "mrr@10"]])
          .to_string(float_format="{:.2f}".format))
    card["summary"] = summ
    pd.DataFrame(sw).to_csv("results_sweep.csv", index=False)
    smd.to_csv("results_summary.csv", index=False)
    print()

    # 7. one query through every stage
    pick = next((i for i in range(len(queries)) if R["BM25"][i] == 0 and 0 < R[label][i] <= 10 and 0 < R["hybrid RRF k=60"][i] <= 10),
                next(i for i in range(len(queries)) if R["BM25"][i] != R[label][i]))
    pick2 = next((i for i in range(len(queries)) if R[label][i] == 0 and 0 < R["BM25"][i] <= 3), None)
    print("== 7. Where the right chunk lands, stage by stage (rank 0 = not in the top 10) ==")
    trace = []
    for i in [pick] + ([pick2] if pick2 is not None else []):
        row = {"qid": int(queries[i]["qid"]), "qtype": queries[i]["qtype"], "query": queries[i]["query"]}
        row |= {name: int(R[name][i]) for name in order}
        trace.append(row)
        print(f"  q{row['qid']} ({row['qtype']}) {row['query']!r}")
        print("    " + "  ".join(f"{n}: {row[n]}" for n in order))
    card["trace"] = trace
    print()

    # 8. Snowflake Cortex Search estimate (SQL in snowflake_cortex_search_note.md, NOT run here)
    sub = [c for c in chunks if c["note_id"] <= 30]
    toks = sum(est_tokens(c["text"]) for c in sub)
    row_bytes = np.mean([len(c["text"].encode()) + 40 for c in sub])  # chunk text + a few attribute columns
    gb = len(sub) * (768 * 4 + row_bytes) / 1e9
    print("== 8. Snowflake Cortex Search estimate (NOT run; SQL in snowflake_cortex_search_note.md) ==")
    print(f"  notes 1-30: {len(sub)} chunks, about {toks:,} tokens to embed once -> about {toks / 1e6 * EMBED_PER_M:.4f} AI credits")
    print(f"  indexed size about {gb * 1000:.2f} MB (768-dim vectors + text) -> serving about {gb * SERVING_PER_GB_MONTH:.4f} AI credits per month "
          f"while RESUMED ({SERVING_PER_GB_MONTH} per GB-month), plus X-Small warehouse refresh time (AUTO_SUSPEND = 60)")
    print("  Cortex Search is hybrid by default (keyword + vector + semantic reranker); scoring_config weights texts / vectors / reranker")
    card["snowflake"] = {"chunks": len(sub), "tokens": toks, "embed_credits": toks / 1e6 * EMBED_PER_M, "index_mb": gb * 1000,
                         "serving_credits_month": gb * SERVING_PER_GB_MONTH, "per_gb_month": SERVING_PER_GB_MONTH}
    json.dump(card, open("hybrid_card.json", "w"), indent=1, default=float)
    print("\nwrote hybrid_card.json, results_sweep.csv, results_summary.csv")


if __name__ == "__main__":
    main()
```

### 3. Unit tests for BM25, fusion and the query set (pytest)
```python
# Day 47: unit tests for BM25, score normalization, blending, RRF, reranking and the query set. No network, no model.
#   pytest -q
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
import hybrid as H
from queries_gen import KEYWORD, build

DOCS = ["furosemide 40 mg twice daily for leg swelling",
        "lactate peaked at 4.8 then cleared",
        "the patient walked in the hallway with nursing and the patient ate lunch",
        "furosemide furosemide furosemide furosemide furosemide"]


def test_tokens_keep_decimals_and_drop_stopwords():
    assert H.bm25_tokens("Lactate peaked at 4.8 in the ICU") == ["lactate", "peaked", "4.8", "icu"]
    assert H.bm25_tokens("units") == ["unit"] and H.bm25_tokens("glass") == ["glass"]


def test_idf_formula_and_rare_terms_weigh_more():
    bm = H.BM25().fit(DOCS)
    N, n = 4, 2  # 'furosemide' is in 2 of 4 docs
    assert bm.idf["furosemide"] == pytest.approx(math.log(1 + (N - n + 0.5) / (n + 0.5)))
    assert bm.idf["lactate"] > bm.idf["furosemide"] > 0


def test_bm25_finds_exact_term_and_unknown_words_score_zero():
    bm = H.BM25().fit(DOCS)
    assert int(np.argmax(bm.score("lactate 4.8"))) == 1
    assert np.all(bm.score("tenecteplase") == 0)


def test_term_frequency_saturates():
    bm = H.BM25(k1=1.2, b=0.0).fit(DOCS)
    s = bm.score("furosemide")
    one = bm.idf["furosemide"] * 1 * 2.2 / (1 + 1.2)
    assert s[0] == pytest.approx(one)
    assert one < s[3] < bm.idf["furosemide"] * 2.2  # 5 copies score more than 1, but never more than idf * (k1 + 1)


def test_length_normalization_b():
    docs = ["aphasia", "aphasia " + "filler " * 30]
    s_b = H.BM25(b=0.75).fit(docs).score("aphasia")
    s_0 = H.BM25(b=0.0).fit(docs).score("aphasia")
    assert s_b[0] > s_b[1] and s_0[0] == pytest.approx(s_0[1])


def test_minmax_and_zscore():
    S = np.array([[2.0, 4.0, 6.0], [5.0, 5.0, 5.0]])
    assert np.allclose(H.minmax(S), [[0, .5, 1], [0, 0, 0]])
    Z = H.zscore(S)
    assert np.allclose(Z[0].mean(), 0) and np.allclose(Z[0].std(), 1) and np.all(Z[1] == 0)


def test_blend_endpoints_match_single_lists():
    rng = np.random.default_rng(0)
    D, K = rng.normal(size=(3, 9)), rng.exponential(size=(3, 9)) * 10
    assert np.array_equal(np.argsort(-H.blend(D, K, 1.0), 1), np.argsort(-D, 1))
    assert np.array_equal(np.argsort(-H.blend(D, K, 0.0), 1), np.argsort(-K, 1))


def test_ranks_of():
    assert H.ranks_of(np.array([0.1, 0.9, 0.5])).tolist() == [[3, 1, 2]]


def test_rrf_by_hand():
    A = np.array([[3.0, 2.0, 1.0]])   # ranks 1, 2, 3
    B = np.array([[1.0, 3.0, 2.0]])   # ranks 3, 1, 2
    F = H.rrf(A, B, k=60)
    assert F[0, 0] == pytest.approx(1 / 61 + 1 / 63)
    assert F[0, 1] == pytest.approx(1 / 62 + 1 / 61)
    assert int(np.argmax(F)) == 1     # second in one list and first in the other beats first and last
    assert H.rrf(A, B, k=60, top=1)[0, 2] == 0


def test_rrf_ignores_score_scale():
    rng = np.random.default_rng(1)
    A, B = rng.normal(size=(2, 7)), rng.normal(size=(2, 7))
    assert np.allclose(H.rrf(A, B), H.rrf(A * 1000, B + 50))


def test_lexical_rerank_and_rerank_order():
    s = H.lexical_rerank("hold metformin contrast", ["metformin was held after CT contrast", "lunch was served",
                                                     "hold metformin for contrast"])
    assert s[2] > s[0] > s[1] == 0
    assert H.rerank([7, 8, 9], [0.1, 0.9, 0.5]).tolist() == [8, 9, 7]


def test_query_set():
    notes, q = build()
    assert len(q) == 84 and (q.qtype == "keyword").sum() == 42 == len(KEYWORD)
    assert q.groupby("fact_id").size().eq(2).all()
    text = notes.set_index("note_id").text
    for r in q.itertuples():
        assert r.key in text[r.note_id]          # every planted fact is really in its note
    for r in q[q.qtype == "keyword"].itertuples():
        assert set(H.bm25_tokens(r.query)) & set(H.bm25_tokens(r.key))  # keyword queries share a term with the fact
```

### 4. Two query types for the same facts (queries_gen.py)
```python
# Day 47: two kinds of questions over the SAME 80 simulated discharge summaries (notes_gen.py from Day 46).
#   semantic  the 42 Day 46 queries: plain-language paraphrases ("water pill dose raised") that share few words with the note
#   keyword   42 short searches written for this lesson, the way a clinician or analyst types into a search box:
#             exact drug names, lab values, rare terms ("furosemide 40 mg", "lactate 4.8", "tenecteplase")
# Each keyword query targets the same planted fact as the semantic query with the same fact_id, so the relevance rule
# is unchanged: right note AND the whole key phrase inside the retrieved chunk.
#   python queries_gen.py   -> discharge_notes.csv, hybrid_queries.csv
import pandas as pd
from notes_gen import generate

KEYWORD = [
    "furosemide 40 mg", "salty soup reunion", "pulmonary rehabilitation", "streptococcus pneumoniae ceftriaxone",
    "penicillin hives", "lactate 4.8", "repeat urine culture", "glargine 22 units", "ran out of insulin",
    "expressive aphasia", "swallow re-evaluation thin liquids", "aspirin stopped bleeding risk", "hemiarthroplasty",
    "staple removal 14 days", "weight gain 3 pounds", "prednisone 40 mg 5 days", "quit smoking March 2026",
    "parapneumonic effusion", "piperacillin-tazobactam", "anion gap 11", "continuous glucose monitor", "tenecteplase",
    "cardioverted 200 joules", "obstructive sleep apnea", "alendronate osteoporosis", "loose rugs",
    "lisinopril 36 hour washout", "BiPAP 18 hours", "cruise Bahamas", "chest X-ray 6 weeks", "creatinine 2.9",
    "15 pound weight loss thirst", "clopidogrel 21 days", "30 day heart rhythm monitor", "amiodarone thyroid",
    "postoperative delirium", "2 gram sodium diet", "tiotropium", "aspiration pneumonia dysphagia", "fever 102.4",
    "hold metformin CT contrast", "vertigo unsteady gait",
]


def build():
    notes, q = generate()
    assert len(q) == len(KEYWORD), (len(q), len(KEYWORD))
    sem = q.assign(fact_id=q.qid, qtype="semantic")
    kw = q.assign(fact_id=q.qid, qtype="keyword", query=KEYWORD)
    allq = pd.concat([sem, kw], ignore_index=True)
    allq["qid"] = range(1, len(allq) + 1)
    return notes, allq[["qid", "fact_id", "qtype", "note_id", "section", "key", "query"]]


if __name__ == "__main__":
    notes, q = build()
    notes.to_csv("discharge_notes.csv", index=False)
    q.to_csv("hybrid_queries.csv", index=False)
    print(f"{len(notes)} notes; {len(q)} queries ({(q.qtype == 'semantic').sum()} semantic, {(q.qtype == 'keyword').sum()} keyword)")
```

### 5. The same idea in Snowflake: Cortex Search with scoring_config weights, reranker off, filters (reference SQL, run in Snowsight)
```sql
-- Day 47: hybrid search with Cortex Search on SIMULATED discharge summaries (reference, not run by the lesson bot)
CREATE WAREHOUSE IF NOT EXISTS DS90_XS
  WAREHOUSE_SIZE = 'XSMALL' AUTO_SUSPEND = 60 AUTO_RESUME = TRUE INITIALLY_SUSPENDED = TRUE;
USE WAREHOUSE DS90_XS;
CREATE SCHEMA IF NOT EXISTS DS90.DAY47;
USE SCHEMA DS90.DAY47;

-- 1. Section-aware chunks for notes 1-30 (one row per section; long sections split at 800 characters)
CREATE OR REPLACE TABLE NOTE_CHUNKS AS
WITH sec AS (
  SELECT n.NOTE_ID, s.INDEX AS SEC_NO,
         TRIM(SPLIT_PART(s.VALUE::VARCHAR, ':', 1)) AS SECTION_HEADER,
         s.VALUE::VARCHAR AS SECTION_TEXT
  FROM DISCHARGE_NOTES n,
       LATERAL FLATTEN(input => SPLIT(REGEXP_REPLACE(n.TEXT, '\n\n([A-Z][A-Z0-9 /()-]+:\n)', '\n\n§\\1'), '§')) s
  WHERE n.NOTE_ID <= 30
)
SELECT sec.NOTE_ID, sec.SEC_NO, c.INDEX AS PART_NO, sec.SECTION_HEADER AS SECTION,
       '[' || sec.SECTION_HEADER || '] ' || c.VALUE::VARCHAR AS CHUNK_TEXT
FROM sec, LATERAL FLATTEN(input => SNOWFLAKE.CORTEX.SPLIT_TEXT_RECURSIVE_CHARACTER(sec.SECTION_TEXT, 'none', 800, 0)) c;

-- 2. The search service: keyword + vector index on CHUNK_TEXT, SECTION and NOTE_ID filterable
CREATE OR REPLACE CORTEX SEARCH SERVICE NOTE_SEARCH
  ON CHUNK_TEXT
  ATTRIBUTES SECTION, NOTE_ID
  WAREHOUSE = DS90_XS
  TARGET_LAG = '1 day'
  EMBEDDING_MODEL = 'snowflake-arctic-embed-m-v1.5'
AS SELECT CHUNK_TEXT, SECTION, NOTE_ID, SEC_NO, PART_NO FROM NOTE_CHUNKS;

-- 3a. Default: hybrid keyword + vector, then the semantic reranker
SELECT r.INDEX + 1 AS RANK, r.VALUE:NOTE_ID::INT AS NOTE_ID, r.VALUE:SECTION::VARCHAR AS SECTION,
       LEFT(r.VALUE:CHUNK_TEXT::VARCHAR, 90) AS PREVIEW
FROM TABLE(FLATTEN(PARSE_JSON(SNOWFLAKE.CORTEX.SEARCH_PREVIEW('DS90.DAY47.NOTE_SEARCH',
  '{"query": "highest lactic acid level during the septic shock admission",
    "columns": ["CHUNK_TEXT", "SECTION", "NOTE_ID"], "limit": 5}'))['results'])) r;

-- 3b. Same query, reranker off, keyword weighted 3 to 1 over vectors (compare the order with 3a)
SELECT r.INDEX + 1 AS RANK, r.VALUE:NOTE_ID::INT AS NOTE_ID, r.VALUE:SECTION::VARCHAR AS SECTION
FROM TABLE(FLATTEN(PARSE_JSON(SNOWFLAKE.CORTEX.SEARCH_PREVIEW('DS90.DAY47.NOTE_SEARCH',
  '{"query": "highest lactic acid level during the septic shock admission",
    "columns": ["CHUNK_TEXT", "SECTION", "NOTE_ID"], "limit": 5,
    "scoring_config": {"weights": {"texts": 3, "vectors": 1, "reranker": 0}, "reranker": "none"}}'))['results'])) r;

-- 3c. Keyword-style query with a section filter (the Day 46 pre-filter, done by the service)
SELECT r.INDEX + 1 AS RANK, r.VALUE:NOTE_ID::INT AS NOTE_ID, LEFT(r.VALUE:CHUNK_TEXT::VARCHAR, 90) AS PREVIEW
FROM TABLE(FLATTEN(PARSE_JSON(SNOWFLAKE.CORTEX.SEARCH_PREVIEW('DS90.DAY47.NOTE_SEARCH',
  '{"query": "glargine 22 units", "columns": ["CHUNK_TEXT", "NOTE_ID"],
    "filter": {"@eq": {"SECTION": "DISCHARGE MEDICATIONS"}}, "limit": 5}'))['results'])) r;

-- 4. Clean up when your numbers are written down: suspend serving first, then drop
ALTER CORTEX SEARCH SERVICE NOTE_SEARCH SUSPEND SERVING;
DROP CORTEX SEARCH SERVICE IF EXISTS NOTE_SEARCH;
ALTER WAREHOUSE DS90_XS SUSPEND;
```

### 6. Score Cortex Search with recall@k and MRR (reference Python, snowflake.core)
```python
# Day 47: score Cortex Search like the local run (reference, not run by the lesson bot). pip install snowflake snowflake-snowpark-python
import pandas as pd
from snowflake.core import Root
from snowflake.snowpark import Session

session = Session.builder.config("connection_name", "ds90").create()  # reads ~/.snowflake/connections.toml on YOUR machine
svc = Root(session).databases["DS90"].schemas["DAY47"].cortex_search_services["NOTE_SEARCH"]
q = pd.read_csv("hybrid_queries.csv").query("note_id <= 30")


def first_rank(row, cfg):
    kw = {"scoring_config": cfg} if cfg else {}  # no scoring_config = the default hybrid + reranker
    hits = svc.search(query=row.query, columns=["CHUNK_TEXT", "NOTE_ID"], limit=10, **kw).results
    for i, h in enumerate(hits, 1):
        if int(h["NOTE_ID"]) == row.note_id and row.key in " ".join(h["CHUNK_TEXT"].split()):
            return i
    return 0


for name, cfg in [("hybrid + reranker (default)", None), ("hybrid, no reranker", {"reranker": "none"}),
                  ("keyword heavy", {"weights": {"texts": 3, "vectors": 1, "reranker": 0}, "reranker": "none"})]:
    r = q.apply(lambda row: first_rank(row, cfg), axis=1)
    print(f"{name:28s} R@5 {((r > 0) & (r <= 5)).mean():.2f}  MRR {(1 / r.where(r > 0)).fillna(0).mean():.2f}")
session.close()
```

### 7. Push to GitHub
```bash
cd ~/ds-genai-90-days
mkdir -p day47        # copy the exercise files, including tests/ and .gitignore, into day47/
cd day47 && pip install -r requirements.txt
python queries_gen.py && python day47_hybrid.py && pytest -q && cd ..
git status            # check: no results_*.csv, .env or keys
git add day47
git commit -m "Day 47: hybrid search on simulated discharge summaries: BM25, weighted blend and RRF fusion, cross-encoder rerank, recall@k and MRR"
git push
```

## Local run output (lesson box)
```
(system Python 3.13: numpy, pandas; no sentence-transformers)
$ python3 queries_gen.py
80 notes; 84 queries (42 semantic, 42 keyword)

$ python3 day47_hybrid.py --dense lsa --reranker lexical
== 3. Keyword vs dense (dense LSA (numpy fallback); chunks embedded in 0.0 s) ==
qtype                      R@5 semantic R@5 keyword R@5 all
method                                                     
BM25                               0.45        1.00    0.73
TF-IDF cosine (Day 44)             0.36        0.98    0.67
dense LSA (numpy fallback)         0.19        0.67    0.43
qtype                      MRR semantic MRR keyword MRR all
method                                                     
BM25                               0.42        1.00    0.71
TF-IDF cosine (Day 44)             0.35        0.96    0.65
dense LSA (numpy fallback)         0.18        0.63    0.40
  top 5 overlap: both found 35, only BM25 26, only dense 1, neither 22  -> they miss DIFFERENT queries, which is why blending can help
  latency per query: BM25 0.1 ms, dense (embed query + dot products) 0.0 ms

== 4. Weighted blend: alpha * dense + (1 - alpha) * BM25, after per-query normalization ==
  min-max normalization (R@5 by query type), plus z-score for comparison:
qtype  semantic  keyword  all  MRR all  R@5 all, zscore
alpha                                                  
0.0        0.45     1.00 0.73     0.71             0.73
0.1        0.45     1.00 0.73     0.71             0.73
0.2        0.45     1.00 0.73     0.70             0.71
0.3        0.36     1.00 0.68     0.68             0.68
0.4        0.33     1.00 0.67     0.67             0.67
0.5        0.29     0.98 0.63     0.61             0.67
0.6        0.24     0.90 0.57     0.53             0.65
0.7        0.24     0.86 0.55     0.51             0.58
0.8        0.21     0.79 0.50     0.48             0.56
0.9        0.19     0.74 0.46     0.44             0.48
1.0        0.19     0.67 0.43     0.40             0.43
  best alpha on all 84 (by MRR): 0.0 -> R@5 0.73, MRR 0.71
  2-fold check (tune alpha on half the facts, score the other half): alpha 0.1, train MRR 0.70 -> test MRR 0.72; alpha 0.1, train MRR 0.72 -> test MRR 0.70

== Summary (reranker = lexical MOCK) ==
                            R@5 semantic  R@5 keyword  recall@1  recall@5  recall@10  mrr@10
method                                                                                      
BM25                                0.45         1.00      0.69      0.73       0.74    0.71
dense LSA (numpy fallback)          0.19         0.67      0.38      0.43       0.44    0.40
hybrid blend 0.5                    0.29         0.98      0.58      0.63       0.65    0.61
hybrid RRF k=60                     0.19         0.81      0.44      0.50       0.62    0.48
hybrid RRF + rerank                 0.26         0.98      0.60      0.62       0.63    0.61

(separate venv: + sentence-transformers 6.3.0, torch 2.15.0 CPU, all-MiniLM-L6-v2, cross-encoder/ms-marco-MiniLM-L6-v2)
$ python day47_hybrid.py
== 1. Data: 80 SIMULATED discharge summaries -> 1144 section-aware chunks (<= 800 chars, [SECTION] prefix) ==
  84 labeled queries: 42 semantic paraphrases (Day 46) + 42 keyword-style searches (new)
  BM25 inverted index: 1,200 distinct terms, 38 terms per chunk on average, built in 41 ms
  semantic q6: 'highest lactic acid level during the septic shock admission' -> BM25 terms ['highest', 'lactic', 'acid', 'level', 'during', 'septic', 'shock', 'admission']
  keyword  q48: 'lactate 4.8' -> BM25 terms ['lactate', '4.8']
  (one query = 0.024 of recall within a 42-query type, 0.012 across all 84)

== 2. BM25 by hand: query 'lactate 4.8', best chunk = note 4 [COURSE], 72 terms ==
   term  chunks_with_term  idf  tf  contribution
lactate                 1 6.64   1          4.77
    4.8                 6 5.17   1          3.71
  total 8.48  (k1 = 1.5, b = 0.75; the rarest term, 'lactate' in 1 chunk(s), adds the most)
  k1 / b grid (all 84 queries): k1=0.9 b=0.0: R@5 0.76  k1=0.9 b=0.75: R@5 0.74  k1=0.9 b=1.0: R@5 0.71  k1=1.5 b=0.0: R@5 0.75  k1=1.5 b=0.75: R@5 0.73  k1=1.5 b=1.0: R@5 0.70

== 3. Keyword vs dense (dense MiniLM; chunks embedded in 4.8 s) ==
qtype                  R@5 semantic R@5 keyword R@5 all
method                                                 
BM25                           0.45        1.00    0.73
TF-IDF cosine (Day 44)         0.36        0.98    0.67
dense MiniLM                   0.40        0.81    0.61
qtype                  MRR semantic MRR keyword MRR all
method                                                 
BM25                           0.42        1.00    0.71
TF-IDF cosine (Day 44)         0.35        0.96    0.65
dense MiniLM                   0.35        0.81    0.58
  top 5 overlap: both found 47, only BM25 14, only dense 4, neither 19  -> they miss DIFFERENT queries, which is why blending can help
  latency per query: BM25 0.1 ms, dense (embed query + dot products) 1.1 ms

== 4. Weighted blend: alpha * dense + (1 - alpha) * BM25, after per-query normalization ==
  min-max normalization (R@5 by query type), plus z-score for comparison:
qtype  semantic  keyword  all  MRR all  R@5 all, zscore
alpha                                                  
0.0        0.45     1.00 0.73     0.71             0.73
0.1        0.45     1.00 0.73     0.71             0.73
0.2        0.45     1.00 0.73     0.71             0.74
0.3        0.45     1.00 0.73     0.71             0.73
0.4        0.48     1.00 0.74     0.73             0.73
0.5        0.48     1.00 0.74     0.73             0.74
0.6        0.50     1.00 0.75     0.74             0.75
0.7        0.50     1.00 0.75     0.74             0.75
0.8        0.50     0.98 0.74     0.70             0.75
0.9        0.45     0.88 0.67     0.64             0.71
1.0        0.40     0.81 0.61     0.58             0.61
  best alpha on all 84 (by MRR): 0.6 -> R@5 0.75, MRR 0.74
  2-fold check (tune alpha on half the facts, score the other half): alpha 0.5, train MRR 0.71 -> test MRR 0.74; alpha 0.7, train MRR 0.77 -> test MRR 0.70

== 5. Reciprocal Rank Fusion: score = 1/(k + rank in BM25) + 1/(k + rank in dense), no score scaling needed ==
  k  recall@1  recall@3  recall@5  recall@10  mrr@10
  1      0.69      0.75      0.76       0.79    0.72
 10      0.67      0.71      0.77       0.79    0.70
 60      0.63      0.68      0.71       0.79    0.67
200      0.62      0.65      0.71       0.75    0.65

== 6. Rerank the top 20 fused candidates per query ==
candidates           reranker  recall@1  recall@3  recall@5  recall@10  mrr@10  recall@20
  RRF k=60 none (fused order)      0.63      0.68      0.71       0.79    0.67       0.83
  RRF k=60       lexical mock      0.67      0.73      0.75       0.76    0.70           
  RRF k=60      cross-encoder      0.76      0.77      0.77       0.79    0.77           
 blend 0.5 none (fused order)      0.71      0.74      0.74       0.74    0.73       0.81
 blend 0.5       lexical mock      0.69      0.75      0.75       0.76    0.72           
 blend 0.5      cross-encoder      0.75      0.76      0.76       0.77    0.76           
  RRF k=60 + lexical mock: 0.5 ms per query for 20 candidates
  RRF k=60 + cross-encoder: 127.9 ms per query for 20 candidates
  blend 0.5 + lexical mock: 0.4 ms per query for 20 candidates
  blend 0.5 + cross-encoder: 135.5 ms per query for 20 candidates
  recall@20 of the candidate list is the CEILING: a reranker can only reorder what retrieval found

== Summary (reranker = cross-encoder cross-encoder/ms-marco-MiniLM-L6-v2) ==
                     R@5 semantic  R@5 keyword  recall@1  recall@5  recall@10  mrr@10
method                                                                               
BM25                         0.45         1.00      0.69      0.73       0.74    0.71
dense MiniLM                 0.40         0.81      0.56      0.61       0.63    0.58
hybrid blend 0.5             0.48         1.00      0.71      0.74       0.74    0.73
hybrid RRF k=60              0.50         0.93      0.63      0.71       0.79    0.67
hybrid RRF + rerank          0.57         0.98      0.76      0.77       0.79    0.77

== 7. Where the right chunk lands, stage by stage (rank 0 = not in the top 10) ==
  q1 (semantic) 'Which patient had the water pill dose raised to twice a day for leg swelling that would not go down?'
    BM25: 0  dense MiniLM: 1  hybrid blend 0.5: 0  hybrid RRF k=60: 1  hybrid RRF + rerank: 1
  q10 (semantic) 'stroke patient who had trouble getting words out'
    BM25: 3  dense MiniLM: 0  hybrid blend 0.5: 0  hybrid RRF k=60: 4  hybrid RRF + rerank: 0

== 8. Snowflake Cortex Search estimate (NOT run; SQL in snowflake_cortex_search_note.md) ==
  notes 1-30: 427 chunks, about 33,386 tokens to embed once -> about 0.0010 AI credits
  indexed size about 1.46 MB (768-dim vectors + text) -> serving about 0.0092 AI credits per month while RESUMED (6.3 per GB-month), plus X-Small warehouse refresh time (AUTO_SUSPEND = 60)
  Cortex Search is hybrid by default (keyword + vector + semantic reranker); scoring_config weights texts / vectors / reranker

wrote hybrid_card.json, results_sweep.csv, results_summary.csv

$ pytest -q
12 passed in 0.33s
```

## What ran, and what did not (note)
Ran on the lesson box: queries_gen.py, then day47_hybrid.py twice, first with system Python (numpy and pandas only: BM25, a numpy LSA dense fallback and the lexical MOCK reranker), then the full run in a separate venv with all-MiniLM-L6-v2 as the dense model and cross-encoder/ms-marco-MiniLM-L6-v2 as a real local reranker (sentence-transformers 6.3.0, torch 2.15.0 CPU), plus pytest (12 passed). The notes and queries are simulated, and the keyword queries were written from the planted facts, so they favor BM25. With 42 queries per type, one query moves recall by 0.024, so treat small gaps as noise. Did not run: any Snowflake query or Cortex Search service (there is no Snowflake connection or config on the lesson box). The Snowflake SQL and Python are reference only.

## Coming up: Days 48-54
Planned outline for Days 48-54 (details may shift):
- Day 48: cost and latency habits: batching embedding calls, caching vectors, timing each search stage.
- Day 49: safety habits: PHI redaction and prompt injection basics.
- Days 50-53: retrieval metrics in depth, RAG answers with citations, evaluation of answers.
- Day 54: mini project, semantic search over simulated clinical documents with an evaluation and a cost log.

## Tomorrow (Day 48)
Cost and latency habits for embeddings and search: batch embedding calls, cache vectors so you never pay for the same text twice, and time each stage of the hybrid pipeline you built today (keyword, dense, fusion, rerank).

## Printables
- Cheat sheet: `day47_v1_cheat_sheet.png`
- Infographic: `day47_v2_infographic.png`
- Code worksheet: `day47_v3_worksheet.png`
- Practice quiz: `day47_v4_quiz.png`
- PDF: `day47_lesson.pdf`

## Podcast script
(Audio: `day47_podcast.mp3`)

Welcome to day forty seven of the Data Analyst to Data Scientist plan. Yesterday you cut long discharge summaries into chunks. Today you search those chunks two ways at once, and then let a second model double check the top results. This is called hybrid search with reranking, and it is how most serious search systems work today.

Start with the old way, keyword search. The classic scoring method is called BM twenty five. It gives a chunk points when it contains the words in your question. Rare words count for much more than common ones, so a word like tenecteplase, which shows up in one note, matters far more than a word like patient. Repeating a word helps, but with diminishing returns, and long chunks get a small penalty so they do not win just by being long. Two knobs control this, called k one and b, and the usual defaults work fine.

Keyword search is great at exact things: drug names, lab values, codes. Its weakness is synonyms. If someone asks who had their water pill dose raised, and the note says furosemide was increased, there is almost no shared word, so keyword search misses it. Dense search with embeddings is the opposite. It matches meaning, so it can connect water pill to furosemide, but it can stumble on exact numbers and rare terms.

To see this, the exercise uses the same eighty simulated notes from yesterday, and two kinds of questions about the same forty two planted facts. Half are plain language paraphrases. The other half are short keyword searches, like lactate four point eight. One honest warning: the keyword searches were written from the facts themselves, so they favor keyword search.

Here is what the lesson computer found. On the paraphrase questions, keyword search found the right chunk in the top five forty five percent of the time, and the local MiniLM model forty percent. Not great either way. But they missed different questions. Fourteen questions were found only by keyword search, and four only by the dense model. When two methods fail on different things, combining them helps.

There are two common ways to combine. The first is a weighted sum. The scores live on different scales, so you first rescale each list per question, for example so the best chunk gets one and the worst gets zero. Then you mix them with a weight, called alpha. On this data, a weight around point six on the dense side worked best, and both extremes were worse. To be fair, the weight was also tuned on half the facts and tested on the other half. The test scores came out at point seven four and point seven, close to keyword search alone, so with only forty two facts, do not read too much into the exact best weight. The second way is called reciprocal rank fusion. It ignores the scores and uses only positions. A chunk earns one over sixty plus its rank in each list, and you add those up. No rescaling, no tuning of scales, and it is hard to break.

Then comes reranking. A cross encoder is a small model that reads the question and one chunk together and judges how well they match. That is more accurate than comparing two separate vectors, but much slower, so you only give it the top twenty candidates. On the lesson computer it added a little over a tenth of a second per question. After fusion plus reranking, paraphrase recall at five rose to fifty seven percent, and the mean reciprocal rank across all eighty four questions went from point seven one for keyword search alone to point seven seven. Remember the ceiling, though. A reranker can only reorder what retrieval already found, which here was eighty three percent in the top twenty. And it is not perfect on every question. In one case it pushed a correct chunk out of the top ten. Always look at the failures, not just the average.

Snowflake Cortex Search, which you met on day thirty eight, does all of this for you. It runs keyword and vector search, merges them, and applies a reranker by default, and you can change the weights or turn the reranker off. That part is reference code only today, because the lesson computer has no Snowflake connection. If you try it, use an extra small warehouse with auto suspend at sixty seconds, keep it to thirty notes, and suspend the service when you are done, since serving costs credits every month it stays on.

Tomorrow, on day forty eight, we look at cost and latency habits: batching embedding calls, caching vectors so you never pay twice, and timing each stage of a search like the one you built today. See you then.
