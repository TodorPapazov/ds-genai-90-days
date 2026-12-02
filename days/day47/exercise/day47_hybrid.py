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
