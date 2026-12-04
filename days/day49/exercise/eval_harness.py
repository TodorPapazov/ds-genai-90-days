# Day 49: ONE eval harness for every pipeline config. numpy + pandas.
#   recall@k  share of queries with a relevant chunk in the top k
#   MRR@10    mean of 1 / rank of the FIRST relevant chunk (0 if none in the top 10)
#   nDCG@10   rewards ALL relevant chunks near the top: DCG = sum rel_i / log2(i + 1), divided by the best possible DCG
#   latency   local retrieval ms per query (p50, p95), measured one query at a time; LLM time is reported separately
#   cost      LLM calls, tokens and USD per 1,000 queries (token counts from the LLM answers; mock = estimates)
# relevant chunk = right note AND the whole key phrase inside the chunk (Day 46 rule, unchanged)
import numpy as np
import pandas as pd
import llm_client
from pipeline import Pipeline
from retrieval_eval import is_relevant

TYPES = ["semantic", "keyword", "abbrev"]


def ndcg_at_k(rels, n_relevant, k=10):
    """rels: 0/1 list for the returned chunks in rank order. n_relevant: how many relevant chunks exist in the index."""
    rels = np.asarray(rels[:k], dtype=float)
    dcg = float(np.sum(rels / np.log2(np.arange(2, len(rels) + 2)))) if len(rels) else 0.0
    ideal = min(n_relevant, k)
    idcg = float(np.sum(1.0 / np.log2(np.arange(2, ideal + 2)))) if ideal else 0.0
    return dcg / idcg if idcg > 0 else 0.0


def evaluate(cfg, res, queries, price=(llm_client.PRICE_IN, llm_client.PRICE_OUT)):
    """Run one config over every query. One row per query: rank, nDCG, ms, LLM calls, tokens, USD, filter, top-1 hit."""
    pipe = Pipeline(cfg, res)
    chunks = pipe.ix["chunks"]
    by_note = {}
    for j, c in enumerate(chunks):
        by_note.setdefault(c["note_id"], []).append(j)
    rows = []
    pipe.search(queries[0]["query"])  # warm-up (first call loads models and allocates); not timed in the results
    for q in queries:
        plan = pipe.plan(q["query"])
        top, info = pipe.search(q["query"], plan)
        rel = [is_relevant(chunks[j], q) for j in top]
        n_rel = sum(is_relevant(chunks[j], q) for j in by_note[q["note_id"]])
        rank = next((i + 1 for i, r in enumerate(rel) if r), 0)
        pre = next((i + 1 for i, j in enumerate(info["pre"]) if is_relevant(chunks[j], q)), 0)
        pt = ct = 0
        for t in info["tasks"]:
            a, b = res.llm_usage(t, q["query"])
            pt, ct = pt + a, ct + b
        f = info["filter"]
        rows.append({"qid": q["qid"], "qtype": q["qtype"], "query": q["query"], "note_id": q["note_id"], "true_dx": res.dx_of[q["note_id"]],
                     "rank": rank, "pre_rerank_rank": pre, "n_relevant": n_rel, "ndcg@10": ndcg_at_k(rel, n_rel, 10),
                     "ms": info["ms"], "rerank_ms": info["rerank_ms"], "llm_calls": len(info["tasks"]), "tasks": "+".join(info["tasks"]),
                     "prompt_tokens": pt, "completion_tokens": ct, "usd": (pt * price[0] + ct * price[1]) / 1e6,
                     "filter_dx": f.dx if cfg.filter.enabled else None, "filter_section": f.section if cfg.filter.enabled else None,
                     "filter_ok": info["filter_ok"], "n_allowed": info["n_allowed"], "route": info["route"],
                     "top1_note": chunks[top[0]]["note_id"] if len(top) else None,
                     "top1_section": chunks[top[0]]["section"] if len(top) else None})
    return pd.DataFrame(rows)


def summarize(df):
    r = df["rank"].values
    return {"queries": int(len(df)),
            "recall@1": float(np.mean((r > 0) & (r <= 1))), "recall@5": float(np.mean((r > 0) & (r <= 5))),
            "recall@10": float(np.mean((r > 0) & (r <= 10))),
            "mrr@10": float(np.mean(np.where(r > 0, 1.0 / np.maximum(r, 1), 0.0))),
            "ndcg@10": float(df["ndcg@10"].mean()),
            "p50_ms": float(np.percentile(df.ms, 50)), "p95_ms": float(np.percentile(df.ms, 95)),
            "llm_calls": float(df.llm_calls.mean()), "usd_per_1k": float(df.usd.mean() * 1000)}


def by_type(df):
    return {t: summarize(df[df.qtype == t]) for t in TYPES} | {"all": summarize(df)}


def failure_reason(row, filter_on):
    """Sort a miss into one bucket you can act on."""
    if row["n_relevant"] == 0:
        return "no chunk holds the whole fact (chunking split it)"
    if filter_on and isinstance(row["filter_dx"], str) and row["filter_dx"] != row["true_dx"]:
        return f"filter picked {row['filter_dx']}, note is {row['true_dx']}"
    if 0 < row["pre_rerank_rank"] <= 10 and (row["rank"] == 0 or row["rank"] > row["pre_rerank_rank"]):
        return "reranker pushed it down"
    if row["top1_note"] == row["note_id"]:
        return "right note, wrong chunk ranked first"
    return "other patients' chunks ranked higher"


def failures(df, filter_on, worst=12):
    """The worst queries: misses first (rank 0), then the lowest-ranked hits beyond 5. One row each, with a reason."""
    d = df.copy()
    d["sort"] = np.where(d["rank"] == 0, 99, d["rank"])
    d = d[d["sort"] > 5].sort_values(["sort", "qid"], ascending=[False, True])
    d["reason"] = [failure_reason(r, filter_on) for r in d.to_dict("records")]
    return d.head(worst)[["qid", "qtype", "query", "rank", "pre_rerank_rank", "true_dx", "filter_dx", "top1_note", "note_id",
                          "top1_section", "reason"]], d
