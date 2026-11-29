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
