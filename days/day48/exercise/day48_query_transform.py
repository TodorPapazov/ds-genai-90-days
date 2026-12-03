# Day 48: query transformation for retrieval on (SIMULATED) discharge summaries.
#   python day48_query_transform.py                 # MiniLM dense if installed (else numpy LSA), MOCK LLM (offline, no key)
#   python day48_query_transform.py --dense lsa     # numpy only, seconds
#   python day48_query_transform.py --llm real      # optional: a real OpenAI-compatible LLM, key in LLM_API_KEY / XAI_API_KEY
# Baseline = the Day 47 hybrid: BM25 + dense, Reciprocal Rank Fusion (k = 60) on the RAW query.
# Sections: 1 data, 2 rewrite by hand, 3 every strategy by query type, 4 multi-query count, 5 HyDE, 6 router,
#           7 cost and latency, 8 one query through every strategy, 9 Snowflake estimate (not run)
import argparse, json, time
import numpy as np
import pandas as pd
import embedders as E
import hybrid as H
import llm_client
import query_transform as T
from chunking import chunk_note
from queries_gen import build
from retrieval_eval import first_hit_ranks

TYPES = ["semantic", "keyword", "abbrev"]
SF_PER_M = 0.132          # AI_COMPLETE llama3.1-8b, AI credits per 1M tokens, input and output (consumption table, Nov 20, 2026)


def metrics(ranks):
    r = np.asarray(ranks)
    out = {f"recall@{k}": float(np.mean((r > 0) & (r <= k))) for k in (1, 3, 5, 10)}
    out["mrr@10"] = float(np.mean(np.where(r > 0, 1.0 / np.maximum(r, 1), 0.0)))
    return out


def by_type(ranks, qtypes):
    qtypes = np.asarray(qtypes)
    return {t: metrics(ranks[qtypes == t]) for t in TYPES} | {"all": metrics(ranks)}


class LSA:
    """numpy dense FALLBACK (same as Day 47): TF-IDF squeezed to 128 dimensions with an SVD. Not a neural model."""
    name = "lsa"

    def fit(self, docs, dim=128):
        self.t = E.TfidfEmbedder().fit(docs)
        _, _, Vt = np.linalg.svd(self.t.embed(docs), full_matrices=False)
        self.V = Vt[:dim].T
        return self

    def embed(self, texts):
        Z = self.t.embed(texts) @ self.V
        return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", default="auto", help="st (MiniLM), lsa (numpy fallback) or auto")
    ap.add_argument("--llm", default="mock", help="mock (default, offline) or real (needs LLM_API_KEY / XAI_API_KEY)")
    a = ap.parse_args()
    notes, qdf = build()
    queries = qdf.to_dict("records")
    qtext, qtype, n = [q["query"] for q in queries], qdf.qtype.values, len(queries)
    chunks = []
    for r in notes.itertuples():
        chunks += chunk_note(r.note_id, r.text, "section", max_chars=800, header_prefix=True)
    texts = [c["embed_text"] for c in chunks]
    card = {"queries": n, "chunks": len(chunks), "notes": len(notes), **{f"n_{t}": int((qtype == t).sum()) for t in TYPES}}

    # 1. data
    print(f"== 1. Data: {len(notes)} SIMULATED discharge summaries -> {len(chunks)} section-aware chunks (<= 800 chars, [SECTION] prefix) ==")
    print(f"  {n} labeled queries: " + ", ".join(f"{card['n_' + t]} {t}" for t in TYPES) + " (same 42 facts, three ways of asking)")
    for r in qdf[qdf.fact_id == 1].itertuples():
        print(f"  {r.qtype:8s} q{r.qid}: {r.query!r}")
    print(f"  relevant = note {queries[0]['note_id']} AND the chunk contains {queries[0]['key']!r}")
    print("  (one query = 0.024 of recall within a 42-query type, 0.008 across all 126)\n")

    # 2. rewrite by hand: rules first, then the LLM
    llm = T.get_llm(a.llm)
    tr = T.Transformer(llm, f"llm_cache_{llm.name}.json" if llm.name != "mock" else None)
    print(f"== 2. Query rewriting and normalization (LLM = {'MOCK, offline, deterministic' if llm.name == 'mock' else 'real ' + llm_client.MODEL}) ==")
    ab = qdf[qdf.qtype == "abbrev"]
    n_hit = int(sum(bool(T.abbreviations_in(q)) for q in ab["query"]))
    print(f"  abbreviation table: {len(T.ABBR)} entries; {n_hit} of {len(ab)} abbrev queries contain at least one known abbreviation")
    ex_ids = [1, 41, 8, 12, 25]
    ex = []
    for f in ex_ids:
        q = ab[ab.fact_id == f]["query"].iloc[0]
        ex.append({"query": q, "rules": T.normalize(q), "llm_rewrite": tr("rewrite", q)})
        print(f"  {q!r}\n     rules -> {ex[-1]['rules']!r}")
        if llm.name != "mock":
            print(f"     LLM   -> {ex[-1]['llm_rewrite']!r}")
    print("  note the last one: a context-free table reads OP as 'outpatient'; here it meant osteoporosis\n")
    card["rewrite_examples"], card["abbr_entries"], card["abbr_hit"] = ex, len(T.ABBR), n_hit

    # every LLM transformation, once per query (cached; the log only counts real calls)
    t0 = time.perf_counter()
    RW = [tr("rewrite", q) for q in qtext]
    MQ = [tr("multi", q) for q in qtext]
    HY = [tr("hyde", q) for q in qtext]
    t_llm = time.perf_counter() - t0
    tr.save()
    pd.DataFrame({"qid": qdf.qid, "qtype": qtype, "query": qtext, "route": [T.route(q) for q in qtext], "rewrite": RW,
                  "multi_1": [m[0] if len(m) > 0 else "" for m in MQ], "multi_2": [m[1] if len(m) > 1 else "" for m in MQ],
                  "multi_3": [m[2] if len(m) > 2 else "" for m in MQ], "hyde": HY}).to_csv("transformed_queries.csv", index=False)

    # dense model + keyword index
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
    label = {"st": "MiniLM", "lsa": "LSA (numpy fallback)"}[dense_name]
    C = emb.embed(texts)
    bm = H.BM25().fit(texts)
    card["dense"], card["dense_label"] = dense_name, label

    def D(strings):
        return emb.embed(list(strings)) @ C.T

    def K(strings):
        return bm.score_many(list(strings))

    def fuse_multi(n_var):
        qs = [[qtext[i]] + MQ[i][:n_var] for i in range(n)]
        flat = [s for q in qs for s in q]
        Df, Kf = D(flat), K(flat)
        S, j = np.zeros((n, len(chunks))), 0
        for i, q in enumerate(qs):
            S[i] = H.rrf(Df[j:j + len(q)], Kf[j:j + len(q)], k=60).sum(axis=0) if len(q) else 0
            j += len(q)
        return S

    # ranks: each strategy timed end to end on the retrieval side (embed + BM25 + fusion); LLM time is separate
    strategies = {
        "BM25 (raw)": lambda: K(qtext),
        f"dense {label} (raw)": lambda: D(qtext),
        "hybrid RRF (Day 47 baseline)": lambda: H.rrf(D(qtext), K(qtext), k=60),
        "rewrite + hybrid": lambda: H.rrf(D(RW), K(RW), k=60),
        "multi-query (3) + RRF": lambda: fuse_multi(3),
        "HyDE + hybrid": lambda: H.rrf(D(HY), K(qtext), k=60),
        "multi-query + HyDE": lambda: fuse_multi(3) + H.rrf(D(HY), k=60),
    }
    R, ms = {}, {}
    for name, fn in strategies.items():
        t0 = time.perf_counter()
        S = fn()
        ms[name] = (time.perf_counter() - t0) / n * 1000
        R[name] = first_hit_ranks(S, chunks, queries, 10)

    # 3. every strategy by query type
    print(f"== 3. Every strategy by query type (dense = {label}; baseline = Day 47 hybrid RRF k=60 on the raw query) ==")
    summ = [{"method": m, "qtype": t, **v} for m, r in R.items() for t, v in by_type(r, qtype).items()]
    smd = pd.DataFrame(summ)
    order = list(R)
    piv = smd.pivot(index="method", columns="qtype", values="recall@5").loc[order, TYPES + ["all"]]
    piv.columns = [f"R@5 {c}" for c in piv.columns]
    piv["MRR all"] = smd[smd.qtype == "all"].set_index("method").loc[order, "mrr@10"]
    print(piv.to_string(float_format="{:.2f}".format))
    mp = smd.pivot(index="method", columns="qtype", values="mrr@10").loc[order, TYPES]
    mp.columns = [f"MRR {c}" for c in mp.columns]
    print(mp.to_string(float_format="{:.2f}".format))
    d47 = metrics(R["hybrid RRF (Day 47 baseline)"][qtype != "abbrev"])
    print(f"  check: baseline on the 84 Day 47 queries only -> R@5 {d47['recall@5']:.2f}, MRR {d47['mrr@10']:.2f} (Day 47 reported 0.71 / 0.67 with MiniLM)")
    base = R["hybrid RRF (Day 47 baseline)"]
    for m in order[3:]:
        up, down = int(np.sum((R[m] > 0) & ((base == 0) | (R[m] < base)))), int(np.sum((base > 0) & ((R[m] == 0) | (R[m] > base))))
        print(f"  {m:24s} vs baseline: first hit moved up for {up} queries, down for {down}")
    card["d47_check"] = d47
    print()

    # 4. how many multi-query variants?
    print("== 4. Multi-query: original + N LLM variants, each searched by BM25 and dense, all lists fused with RRF ==")
    mv = []
    for nv in range(4):
        t0 = time.perf_counter()
        r = first_hit_ranks(fuse_multi(nv), chunks, queries, 10)
        el = (time.perf_counter() - t0) / n * 1000
        for t, v in by_type(r, qtype).items():
            mv.append({"variants": nv, "lists": 2 * (nv + 1), "qtype": t, **v, "ms_per_query": el})
    mvd = pd.DataFrame(mv)
    tab = mvd.pivot(index="variants", columns="qtype", values="recall@5")[TYPES + ["all"]]
    tab.columns = [f"R@5 {c}" for c in tab.columns]
    tab["MRR all"] = mvd[mvd.qtype == "all"].set_index("variants")["mrr@10"]
    tab["lists"] = mvd[mvd.qtype == "all"].set_index("variants")["lists"]
    tab["ms/query"] = mvd[mvd.qtype == "all"].set_index("variants")["ms_per_query"]
    print(tab.to_string(float_format="{:.2f}".format))
    print("  variants = 0 is the Day 47 baseline; each variant adds 2 searches and 1 query embedding, the LLM call is one call for all 3")
    i0 = int(qdf.index[(qdf.fact_id == 1) & (qdf.qtype == "semantic")][0])
    print(f"  variants for q{queries[i0]['qid']}: " + " | ".join(repr(v) for v in MQ[i0]))
    card["multi"] = mv
    print()

    # 5. HyDE
    print("== 5. HyDE: embed a hypothetical answer passage instead of the question ==")
    rd_raw = first_hit_ranks(D(qtext), chunks, queries, 10)
    rd_hy = first_hit_ranks(D(HY), chunks, queries, 10)
    hy = []
    for name, r in [(f"dense {label}, question", rd_raw), (f"dense {label}, HyDE passage", rd_hy),
                    ("hybrid, question (baseline)", base), ("hybrid, HyDE dense + BM25 question", R["HyDE + hybrid"])]:
        for t, v in by_type(r, qtype).items():
            hy.append({"method": name, "qtype": t, **v})
    hyd = pd.DataFrame(hy)
    ho = list(dict.fromkeys(hyd.method))
    tab = hyd.pivot(index="method", columns="qtype", values="recall@5").loc[ho, TYPES + ["all"]]
    tab.columns = [f"R@5 {c}" for c in tab.columns]
    tab["MRR all"] = hyd[hyd.qtype == "all"].set_index("method").loc[ho, "mrr@10"]
    print(tab.to_string(float_format="{:.2f}".format))
    print(f"  q{queries[i0]['qid']} question: {qtext[i0]!r}\n        HyDE passage: {HY[i0]!r}")
    print("  risk: a real LLM may invent details (a dose, a date) that pull in the WRONG patient; keep BM25 on the original words")
    card["hyde"] = hy
    print()

    # 6. router
    print("== 6. Router: rules pick one strategy per query (no LLM call for the decision) ==")
    rt = np.array([T.route(q) for q in qtext])
    cm = pd.crosstab(pd.Series(qtype, name="true type"), pd.Series(rt, name="routed as")).reindex(index=TYPES, columns=TYPES, fill_value=0)
    print(cm.to_string())
    acc = float(np.mean(rt == qtype))
    print(f"  routing accuracy {acc:.2f}; routes: " + "; ".join(f"{k} -> {v}" for k, v in T.ROUTES.items()))
    pick = {"abbrev": "rewrite + hybrid", "keyword": "BM25 (raw)", "semantic": "HyDE + hybrid"}
    R["router (rules)"] = np.array([R[pick[rt[i]]][i] for i in range(n)])
    calls_router = float(np.mean([0 if x == "keyword" else 1 for x in rt]))
    ms["router (rules)"] = float(np.mean([ms[pick[x]] for x in rt]))
    for t, v in by_type(R["router (rules)"], qtype).items():
        summ.append({"method": "router (rules)", "qtype": t, **v})
    smd = pd.DataFrame(summ)
    best_fixed = {t: smd[(smd.qtype == t) & (smd.method != "router (rules)")].sort_values(["mrr@10", "recall@5"], ascending=False).iloc[0] for t in TYPES}
    for t in TYPES:
        rr = smd[(smd.method == "router (rules)") & (smd.qtype == t)].iloc[0]
        bb = smd[(smd.method == "hybrid RRF (Day 47 baseline)") & (smd.qtype == t)].iloc[0]
        print(f"  {t:8s}: router R@5 {rr['recall@5']:.2f} MRR {rr['mrr@10']:.2f} | baseline {bb['recall@5']:.2f} / {bb['mrr@10']:.2f} | "
              f"best fixed (picked after the fact) {best_fixed[t]['method']} {best_fixed[t]['recall@5']:.2f} / {best_fixed[t]['mrr@10']:.2f}")
    ra = metrics(R["router (rules)"])
    print(f"  all: router R@5 {ra['recall@5']:.2f}, MRR {ra['mrr@10']:.2f}, with {calls_router:.2f} LLM calls per query on average")
    card["router"] = {"confusion": cm.to_dict(), "accuracy": acc, "llm_calls": calls_router,
                      "best_fixed": {t: str(best_fixed[t]["method"]) for t in TYPES}}
    print()

    # 7. cost and latency
    print("== 7. Cost and latency per query: what each strategy adds on top of retrieval ==")
    lg = pd.DataFrame(tr.log) if tr.log else pd.DataFrame(columns=["task", "seconds", "prompt_tokens", "completion_tokens"])
    per = {t: lg[lg.task == t][["prompt_tokens", "completion_tokens", "seconds"]].mean() if (lg.task == t).any() else pd.Series(
        {"prompt_tokens": 0.0, "completion_tokens": 0.0, "seconds": 0.0}) for t in ["rewrite", "multi", "hyde"]}
    uses = {"BM25 (raw)": ([], 0), f"dense {label} (raw)": ([], 1), "hybrid RRF (Day 47 baseline)": ([], 1),
            "rewrite + hybrid": (["rewrite"], 1), "multi-query (3) + RRF": (["multi"], 4), "HyDE + hybrid": (["hyde"], 1),
            "multi-query + HyDE": (["multi", "hyde"], 5)}
    share = {t: float(np.mean(rt == t)) for t in TYPES}
    cost = []
    for m in order + ["router (rules)"]:
        if m == "router (rules)":
            pt = share["abbrev"] * per["rewrite"].prompt_tokens + share["semantic"] * per["hyde"].prompt_tokens
            ct = share["abbrev"] * per["rewrite"].completion_tokens + share["semantic"] * per["hyde"].completion_tokens
            calls, embeds = calls_router, share["abbrev"] + share["semantic"]
            llm_s = share["abbrev"] * per["rewrite"].seconds + share["semantic"] * per["hyde"].seconds
        else:
            tasks, embeds = uses[m]
            calls = len(tasks)
            pt = sum(per[t].prompt_tokens for t in tasks)
            ct = sum(per[t].completion_tokens for t in tasks)
            llm_s = sum(per[t].seconds for t in tasks)
        usd = (pt * llm_client.PRICE_IN + ct * llm_client.PRICE_OUT) / 1e6 * 1000
        cost.append({"method": m, "llm_calls": calls, "query_embeds": embeds, "prompt_tokens": pt, "completion_tokens": ct,
                     "retrieval_ms": ms[m], "llm_ms_measured": llm_s * 1000, "usd_per_1k_queries": usd,
                     "sf_credits_per_1k_queries": (pt + ct) / 1e6 * SF_PER_M * 1000,
                     "recall@5": metrics(R[m])["recall@5"], "mrr@10": metrics(R[m])["mrr@10"]})
    cdf = pd.DataFrame(cost)
    print(cdf.to_string(index=False, float_format="{:.2f}".format, formatters={
        "usd_per_1k_queries": "{:.3f}".format, "sf_credits_per_1k_queries": "{:.4f}".format, "llm_ms_measured": "{:.3f}".format}))
    print(f"  tokens are estimates (about 4 characters per token) from the real prompts and the {llm.name} answers; "
          f"USD at ${llm_client.PRICE_IN}/${llm_client.PRICE_OUT} per 1M in/out ({llm_client.MODEL} list price in llm_client.py)")
    if llm.name == "mock":
        print("  llm_ms is the MOCK's time (no network). A real call adds a network round trip per call: run --llm real to measure it")
    print(f"  all LLM transformations for {n} queries took {t_llm:.2f} s ({len(tr.log)} calls; repeats come from the cache for free, and with --llm real the cache is saved to disk)")
    card["cost"], card["price"] = cost, {"in": llm_client.PRICE_IN, "out": llm_client.PRICE_OUT, "model": llm_client.MODEL, "sf_per_m": SF_PER_M}
    print()

    # 8. one query through every strategy
    print("== 8. Where the right chunk lands, strategy by strategy (rank 0 = not in the top 10) ==")
    names = order + ["router (rules)"]
    tr_rows = []
    hurt = next((i for i in range(n) if 0 < base[i] <= 3 and (R["rewrite + hybrid"][i] == 0 or R["rewrite + hybrid"][i] > base[i] + 2)), None)
    helped = next((i for i in range(n) if qtype[i] == "abbrev" and base[i] == 0 and 0 < R["rewrite + hybrid"][i] <= 3), None)
    sem = next((i for i in range(n) if qtype[i] == "semantic" and base[i] == 0 and 0 < R["HyDE + hybrid"][i] <= 5), None)
    for i in [x for x in (helped, sem, hurt) if x is not None]:
        row = {"qid": int(queries[i]["qid"]), "qtype": qtype[i], "query": qtext[i], "rewrite": RW[i], **{m: int(R[m][i]) for m in names}}
        tr_rows.append(row)
        print(f"  q{row['qid']} ({row['qtype']}) {row['query']!r}\n    rewrite: {row['rewrite']!r}")
        print("    " + "  ".join(f"{m}: {row[m]}" for m in names))
    card["trace"] = tr_rows
    print()

    # 9. Snowflake estimate (SQL in snowflake_cortex_query_rewrite_note.md, NOT run here)
    rw_tok = float(per["rewrite"].prompt_tokens + per["rewrite"].completion_tokens)
    print("== 9. Snowflake estimate (NOT run; SQL in snowflake_cortex_query_rewrite_note.md) ==")
    print(f"  rewriting all {n} queries with SNOWFLAKE.CORTEX.COMPLETE('llama3.1-8b', ...): about {rw_tok * n:,.0f} tokens "
          f"-> about {rw_tok * n / 1e6 * SF_PER_M:.4f} AI credits ({SF_PER_M} per 1M tokens), plus X-Small warehouse time (AUTO_SUSPEND = 60)")
    print("  the Cortex Search service itself costs the same as Day 47 (serving per GB-month while resumed): suspend or drop it after")
    card["snowflake"] = {"queries": n, "tokens": rw_tok * n, "credits": rw_tok * n / 1e6 * SF_PER_M, "per_m": SF_PER_M}

    smd.to_csv("results_summary.csv", index=False)
    cdf.to_csv("results_cost.csv", index=False)
    card["summary"] = summ
    card["llm"] = llm.name
    json.dump(card, open("transform_card.json", "w"), indent=1, default=float)
    print("\nwrote transform_card.json, transformed_queries.csv, results_summary.csv, results_cost.csv")


if __name__ == "__main__":
    main()
