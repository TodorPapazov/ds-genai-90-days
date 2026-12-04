# Day 49: Week 7 capstone. One configurable retrieval pipeline (Days 43-48) + one eval harness + ablations + failure table
# + a Pydantic-validated pipeline card + frozen regression thresholds for pytest. All data is SIMULATED.
#   python day49_pipeline_eval.py                       # MiniLM + cross-encoder if installed (numpy fallbacks otherwise), MOCK LLM
#   python day49_pipeline_eval.py --dense lsa --reranker lexical   # numpy only, under a minute
#   python day49_pipeline_eval.py --freeze-thresholds   # ALSO rewrite regression_thresholds.json (only from a run you trust)
#   python day49_pipeline_eval.py --llm real            # optional: real OpenAI-compatible LLM, key in LLM_API_KEY / XAI_API_KEY
# Sections: 1 data, 2 config validation, 3 structured filter, 4 build-up ladder, 5 leave-one-out ablations and swaps,
#           6 by query type, 7 latency and cost, 8 failure analysis, 9 ship a config: card + thresholds, 10 Snowflake estimate
import argparse, json, math, time
from datetime import date
import numpy as np
import pandas as pd
import llm_client
import pipeline as P
import query_transform as T
from eval_harness import TYPES, by_type, evaluate, failures, summarize
from pipeline_config import Metrics, PipelineCard, PipelineConfig, Thresholds
from pydantic import ValidationError
from queries_gen import build

SF_COMPLETE = 0.132   # AI_COMPLETE llama3.1-8b, AI credits per 1M tokens (consumption table, Nov 20, 2026)
SF_EMBED = 0.03       # snowflake-arctic-embed-m-v1.5, AI credits per 1M tokens
SF_SERVE = 6.3        # Cortex Search serving, AI credits per GB-month while the service is resumed
MARGIN = 0.03         # regression floors sit this far below the frozen run (about 4 of 126 queries)

FULL = {"name": "full", "chunking": {"strategy": "section", "max_chars": 800, "header_prefix": True},
        "filter": {"enabled": True, "fields": ["dx"]}, "retrieval": {"bm25": True, "dense": True, "dense_model": "minilm"},
        "transform": {"mode": "multi", "n_variants": 3}, "rerank": {"mode": "cross-encoder", "candidates": 20}, "top_k": 10}
FIXED = {"strategy": "fixed", "max_chars": 500, "overlap": 0, "header_prefix": False}
OFF = {"filter": {"enabled": False}, "transform": {"mode": "none"}, "rerank": {"mode": "none"}}


def merge(base, upd):
    out = json.loads(json.dumps(base))
    for k, v in upd.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def cfg(**upd):
    return PipelineConfig.model_validate(merge(FULL, upd))


LADDER = [  # add one Day at a time
    ("1 dense only, fixed 500 chars (Days 44-45)", cfg(name="ladder1-dense-fixed", chunking=FIXED, retrieval={"bm25": False}, **OFF)),
    ("2 + section-aware chunks (Day 46)", cfg(name="ladder2-section", retrieval={"bm25": False}, **OFF)),
    ("3 + BM25 hybrid, RRF (Day 47)", cfg(name="ladder3-hybrid", **OFF)),
    ("4 + rerank the top 20 (Day 47)", cfg(name="ladder4-rerank", filter={"enabled": False}, transform={"mode": "none"})),
    ("5 + multi-query (Day 48)", cfg(name="ladder5-multi", filter={"enabled": False})),
    ("6 + dx filter, structured output (Days 43, 45)", cfg(name="full")),
]
ABLATE = [  # turn ONE component off, or swap it, starting from the full pipeline
    ("full pipeline", cfg(name="full")),
    ("- dx filter", cfg(name="full-no-filter", filter={"enabled": False})),
    ("- rerank", cfg(name="full-no-rerank", rerank={"mode": "none"})),
    ("- query transform", cfg(name="full-no-transform", transform={"mode": "none"})),
    ("- BM25 (dense only)", cfg(name="full-no-bm25", retrieval={"bm25": False})),
    ("- dense (BM25 only)", cfg(name="full-no-dense", retrieval={"dense": False})),
    ("- section chunks (fixed 500)", cfg(name="full-fixed-chunks", chunking=FIXED)),
    ("swap: router instead of multi", cfg(name="full-router", transform={"mode": "router"})),
    ("swap: HyDE instead of multi", cfg(name="full-hyde", transform={"mode": "hyde"})),
    ("swap: rewrite instead of multi", cfg(name="full-rewrite", transform={"mode": "rewrite"})),
    ("add: section filter too", cfg(name="full-dx-section-filter", filter={"fields": ["dx", "section"]})),
    ("swap: reranker reads the rewrite", cfg(name="full-rerank-rewritten", rerank={"query": "rewritten"})),
    ("CI config: numpy LSA + lexical rerank", cfg(name="ci-numpy", retrieval={"dense_model": "lsa"}, rerank={"mode": "lexical"})),
]


def floor2(x):
    return math.floor(x * 100 + 1e-9) / 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", default="auto", help="auto (MiniLM if installed) or lsa (numpy fallback everywhere)")
    ap.add_argument("--reranker", default="auto", help="auto (cross-encoder if installed) or lexical (numpy MOCK)")
    ap.add_argument("--llm", default="mock", help="mock (default, offline) or real (needs LLM_API_KEY / XAI_API_KEY)")
    ap.add_argument("--freeze-thresholds", action="store_true", help="rewrite regression_thresholds.json from this run")
    a = ap.parse_args()
    notes, qdf = build()
    queries = qdf.to_dict("records")
    n = len(queries)
    llm = P.MockPipelineLLM() if a.llm == "mock" else T.get_llm("real")
    res = P.Resources(notes, llm, f"llm_cache_{llm.name}.json" if llm.name != "mock" else None)
    card = {"notes": len(notes), "queries": n, **{f"n_{t}": int((qdf.qtype == t).sum()) for t in TYPES}, "llm": llm.name}

    # which local models are really available? (fall back instead of crashing)
    dense_ok = a.dense != "lsa"
    if dense_ok:
        try:
            res.minilm()
        except Exception as e:
            print(f"(sentence-transformers not available: {type(e).__name__}; dense = numpy LSA fallback)")
            dense_ok = False
    ce_ok = a.reranker != "lexical" and dense_ok
    if ce_ok:
        try:
            res.cross_encoder()
        except Exception as e:
            print(f"(cross-encoder not available: {type(e).__name__}; reranker = lexical MOCK)")
            ce_ok = False

    def local(c):
        d = c.model_dump()
        if not dense_ok:
            d["retrieval"]["dense_model"] = "lsa"
        if not ce_ok and d["rerank"]["mode"] == "cross-encoder":
            d["rerank"]["mode"] = "lexical"
        return PipelineConfig.model_validate(d)

    dl = "MiniLM" if dense_ok else "LSA (numpy fallback)"
    rl = "cross-encoder" if ce_ok else "lexical MOCK"
    card["dense_label"], card["rerank_label"] = dl, rl

    # 1. data
    full_ix = res.index(local(cfg(name="full")))
    fixed_ix = res.index(local(LADDER[0][1]))
    print(f"== 1. Data: {len(notes)} SIMULATED discharge summaries; {n} labeled queries (" +
          ", ".join(f"{card['n_' + t]} {t}" for t in TYPES) + ") ==")
    print(f"  section-aware chunks (<= 800 chars, [SECTION] prefix): {len(full_ix['chunks'])};  fixed 500-char chunks: {len(fixed_ix['chunks'])}")
    print(f"  dense = {dl}; reranker = {rl} (top 20); LLM = {'MOCK, offline, deterministic' if llm.name == 'mock' else 'real ' + llm_client.MODEL}")
    print(f"  index build: embedding {len(full_ix['chunks'])} chunks took {full_ix['embed_s']:.1f} s (once, shared by every config)\n")
    card["chunks"], card["chunks_fixed"] = len(full_ix["chunks"]), len(fixed_ix["chunks"])

    # 2. the config is a schema: bad configs fail at load time
    print("== 2. Pipeline config = a Pydantic model: a bad config fails LOUDLY when it is loaded ==")
    print("  full pipeline config: " + cfg(name="full").model_dump_json(exclude_defaults=False)[:150] + " ...")
    bad = [("typo in a key", merge(FULL, {"rerank": {"mode": "cross-encoder", "candiates": 20}})),
           ("rerank pool smaller than top_k", merge(FULL, {"rerank": {"candidates": 5}})),
           ("no retrieval leg", merge(FULL, {"retrieval": {"bm25": False, "dense": False}})),
           ("unknown transform", merge(FULL, {"transform": {"mode": "hyde2"}}))]
    vals = []
    for label, d in bad:
        try:
            PipelineConfig.model_validate(d)
            msg = "accepted (unexpected)"
        except ValidationError as e:
            er = e.errors()[0]
            msg = f"{'.'.join(map(str, er['loc'])) or 'config'}: {er['msg']}"
        vals.append({"case": label, "error": msg})
        print(f"  {label:32s} -> ValidationError  {msg[:95]}")
    card["validation_demo"] = vals
    print()

    # 3. the structured filter (Day 43 structured output feeding the Day 45 metadata pre-filter)
    print("== 3. Metadata filter from a STRUCTURED LLM answer: {\"dx\": ..., \"section\": ...} validated by QueryFilter ==")
    for raw in ['{"dx": "Heart Failure", "section": null}', '{"dx": "cardiac", "section": null}', "Sure! The diagnosis is stroke."]:
        f, ok = P.parse_filter(raw)
        print(f"  LLM said {raw!r:45s} -> {f.model_dump()} {'valid' if ok else 'INVALID -> fail open (no filter)'}")
    fx = [P.parse_filter(res.tr("filter", q["query"]))[0] for q in queries]
    dxp = np.array([f.dx or "" for f in fx])
    true = np.array([res.dx_of[q["note_id"]] for q in queries])
    used = dxp != ""
    fs = {"used": float(used.mean()), "correct_when_used": float((dxp[used] == true[used]).mean()),
          "wrong": int((used & (dxp != true)).sum()), "n_used": int(used.sum()),
          "by_type": {t: float(used[qdf.qtype.values == t].mean()) for t in TYPES},
          "sections_used": int(sum(f.section is not None for f in fx))}
    print(f"  mock filter on {n} queries: dx given for {fs['n_used']} ({fs['used']:.2f}); correct when given {fs['correct_when_used']:.2f} "
          f"({fs['wrong']} wrong); section given for {fs['sections_used']}")
    print("  share of queries with a dx filter by type: " + ", ".join(f"{t} {v:.2f}" for t, v in fs["by_type"].items()))
    for i in np.where(used & (dxp != true))[0]:
        print(f"    wrong filter: q{queries[i]['qid']} {queries[i]['query']!r} -> {dxp[i]} (note is {true[i]})")
    card["filter"] = fs
    print()

    runs = {}

    def run(label, c):
        c = local(c)
        if c.name not in runs:
            runs[c.name] = evaluate(c, res, queries)
        return c, runs[c.name]

    def row(label, c, df):
        s = summarize(df)
        return {"label": label, "config": c.name, **s}

    # 4. ladder
    print("== 4. Build-up ladder: add one component at a time (all 126 queries) ==")
    lad = []
    for label, c in LADDER:
        c2, df = run(label, c)
        lad.append(row(label, c2, df))
    ld = pd.DataFrame(lad)
    show = ["label", "recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10", "p50_ms", "p95_ms", "llm_calls", "usd_per_1k"]
    fmt = {"usd_per_1k": "{:.3f}".format, "p50_ms": "{:.1f}".format, "p95_ms": "{:.1f}".format}
    print(ld[show].to_string(index=False, float_format="{:.2f}".format, formatters=fmt))
    print("  ms = local retrieval per query (embed + BM25 + fusion + filter + rerank), one query at a time; the LLM step is extra\n")
    card["ladder"] = lad

    # 5. ablations
    print("== 5. Ablations: from the full pipeline, turn ONE thing off (or swap it) ==")
    ab = []
    for label, c in ABLATE:
        c2, df = run(label, c)
        ab.append(row(label, c2, df))
    abd = pd.DataFrame(ab)
    base = abd.iloc[0]
    for m in ["recall@5", "mrr@10", "ndcg@10"]:
        abd["d_" + m] = abd[m] - base[m]
    print(abd[["label", "recall@5", "mrr@10", "ndcg@10", "d_ndcg@10", "p50_ms", "p95_ms", "llm_calls", "usd_per_1k"]].to_string(
        index=False, float_format="{:.2f}".format, formatters={**fmt, "d_ndcg@10": "{:+.2f}".format}))
    print("  d_ndcg@10 = change vs the full pipeline (negative = that component was helping). One query = 0.008 of recall.")
    card["ablations"] = abd.to_dict("records")
    abd.to_csv("results_ablation.csv", index=False)
    print()

    # 6. by type
    print("== 6. By query type: ladder step 3 (Day 47 hybrid) vs the full pipeline ==")
    bt = []
    for name in ["ladder1-dense-fixed", "ladder3-hybrid", "full", "full-router", "ci-numpy"]:
        for t, v in by_type(runs[name]).items():
            bt.append({"config": name, "qtype": t, **v})
    btd = pd.DataFrame(bt)
    piv = btd.pivot(index="config", columns="qtype", values="recall@5")[TYPES + ["all"]]
    piv.columns = [f"R@5 {c}" for c in piv.columns]
    piv2 = btd.pivot(index="config", columns="qtype", values="ndcg@10")[TYPES]
    piv2.columns = [f"nDCG {c}" for c in piv2.columns]
    print(piv.join(piv2).loc[["ladder1-dense-fixed", "ladder3-hybrid", "full", "full-router", "ci-numpy"]].to_string(float_format="{:.2f}".format))
    card["by_type"] = bt
    print()

    # 7. latency and cost
    print("== 7. Latency and LLM cost (MOCK token counts are estimates; real LLM latency NOT measured) ==")
    lc = []
    for name in ["ladder3-hybrid", "ladder4-rerank", "full-no-rerank", "full", "full-router", "full-hyde", "ci-numpy"]:
        df = runs[name]
        lc.append({"config": name, "p50_ms": float(np.percentile(df.ms, 50)), "p95_ms": float(np.percentile(df.ms, 95)),
                   "rerank_ms_mean": float(df.rerank_ms.mean()), "llm_calls": float(df.llm_calls.mean()),
                   "tokens_per_query": float((df.prompt_tokens + df.completion_tokens).mean()),
                   "usd_per_1k": float(df.usd.mean() * 1000),
                   "sf_credits_per_1k": float((df.prompt_tokens + df.completion_tokens).mean() / 1e6 * SF_COMPLETE * 1000)})
    lcd = pd.DataFrame(lc)
    print(lcd.to_string(index=False, float_format="{:.2f}".format, formatters={"usd_per_1k": "{:.3f}".format, "sf_credits_per_1k": "{:.4f}".format}))
    print(f"  USD at ${llm_client.PRICE_IN}/${llm_client.PRICE_OUT} per 1M in/out tokens ({llm_client.MODEL} list price in llm_client.py); "
          "every query priced as a cache miss")
    print("  a real LLM adds one network round trip per call on top of these ms: run --llm real to measure it\n")
    card["latency_cost"] = lc

    # 8. failure analysis
    print("== 8. Failure analysis: the worst queries of the full pipeline (rank 0 = not in the top 10) ==")
    full_df = runs["full"]
    ft, fall = failures(full_df, True, worst=12)
    with pd.option_context("display.max_colwidth", 42, "display.width", 250):
        print(ft.to_string(index=False))
    rc = fall.reason.value_counts()
    print(f"  {len(fall)} queries ranked worse than 5 (or missed); reasons: " + "; ".join(f"{k}: {v}" for k, v in rc.items()))
    ft.to_csv("failure_analysis.csv", index=False)
    card["failures"] = ft.to_dict("records")
    card["failure_reasons"] = rc.to_dict()
    card["n_failures"] = int(len(fall))
    trace = []
    for qid in list(dict.fromkeys([int(x) for x in ft.qid.head(2)] + [85, 97])):
        i = qid - 1
        trace.append({"qid": qid, "qtype": queries[i]["qtype"], "query": queries[i]["query"],
                      **{c.name: int(runs[local(c).name].iloc[i]["rank"]) for _, c in LADDER}})
    card["trace"] = trace
    print("  one query through the ladder (rank per step):")
    for t in trace:
        print(f"    q{t['qid']} ({t['qtype']}) {t['query'][:60]!r}: " + " ".join(str(t[c.name]) for _, c in LADDER))
    print()

    # 9. ship a config: selection rule, card, thresholds
    print("== 9. Ship one config: eligible = p95 <= 250 ms and <= 2 LLM calls; then the CHEAPEST within 0.01 nDCG of the best ==")
    ok = abd[(abd.p95_ms <= 250) & (abd.llm_calls <= 2) & (abd.config != "ci-numpy")]
    best = ok["ndcg@10"].max()
    near = ok[ok["ndcg@10"] >= best - 0.01]
    print(f"  best eligible nDCG@10 {best:.3f}; within 0.01 (about one query): " +
          ", ".join(f"{r['config']} {r['ndcg@10']:.3f} ({r['llm_calls']:.2f} calls, p95 {r['p95_ms']:.0f} ms)" for _, r in near.iterrows()))
    pick = near.sort_values(["llm_calls", "p95_ms"]).iloc[0]
    ship = local(dict(ABLATE)[pick.label] if pick.label in dict(ABLATE) else cfg(name=pick.config))
    sdf = runs[ship.name]
    s = summarize(sdf)
    print(f"  picked: {ship.name} ({pick.label}): R@5 {s['recall@5']:.2f}, MRR {s['mrr@10']:.2f}, nDCG@10 {s['ndcg@10']:.2f}, "
          f"p95 {s['p95_ms']:.0f} ms, {s['llm_calls']:.2f} LLM calls, ${s['usd_per_1k']:.3f} per 1,000 queries")

    def thresholds(c, sm):
        return Thresholds(config=c.name, min_recall_at_5=floor2(sm["recall@5"] - MARGIN), min_mrr_at_10=floor2(sm["mrr@10"] - MARGIN),
                          min_ndcg_at_10=floor2(sm["ndcg@10"] - MARGIN), max_llm_calls_per_query=math.ceil(sm["llm_calls"] * 100) / 100,
                          max_p95_ms=float(math.ceil(max(3 * sm["p95_ms"], sm["p95_ms"] + 50))), frozen_on=date.today(), margin=MARGIN)

    ci = local(dict(ABLATE)["CI config: numpy LSA + lexical rerank"])
    th_ship, th_ci = thresholds(ship, s), thresholds(ci, summarize(runs[ci.name]))
    bt_ship = {t: {k: round(v, 4) for k, v in d.items()} for t, d in by_type(sdf).items()}
    pc = PipelineCard(
        created=date.today(), purpose="Find the discharge-summary chunk that answers a clinician question (SIMULATED notes, learning project)",
        config=ship, data={"notes": len(notes), "chunks": len(res.index(ship)["chunks"]), "queries": n,
                           "query_types": {t: card["n_" + t] for t in TYPES}, "relevance": "right note AND whole key phrase in the chunk",
                           "simulated": True},
        models={"dense": "sentence-transformers/all-MiniLM-L6-v2" if ship.retrieval.dense_model == "minilm" else "numpy LSA (TF-IDF + SVD 128)",
                "reranker": res.ce_model if ship.rerank.mode == "cross-encoder" else ship.rerank.mode,
                "llm": "mock-query-llm (deterministic)" if llm.name == "mock" else llm_client.MODEL},
        metrics=Metrics(queries=n, recall_at_1=s["recall@1"], recall_at_5=s["recall@5"], recall_at_10=s["recall@10"], mrr_at_10=s["mrr@10"],
                        ndcg_at_10=s["ndcg@10"], p50_ms=s["p50_ms"], p95_ms=s["p95_ms"], llm_calls_per_query=s["llm_calls"],
                        usd_per_1k_queries=s["usd_per_1k"]),
        metrics_by_type=bt_ship, thresholds=th_ship,
        known_failures=[f"q{r['qid']} {r['query']!r}: {r['reason']}" for r in failures(sdf, ship.filter.enabled, 5)[0].to_dict("records")],
        caveats=["Simulated notes and queries; one query = 0.008 of recall over 126.",
                 "MOCK LLM: its glossary was written while looking at these queries, so transform gains are optimistic.",
                 "Thresholds were tuned and checked on the same 126 queries (no held-out set): a guard against drops, not proof of quality.",
                 "Latency is local CPU retrieval only; a real LLM adds a network round trip per call."],
        not_run=["real LLM calls", "Snowflake Cortex Search (reference SQL only)"])
    json.dump(json.loads(pc.model_dump_json()), open("pipeline_card.json", "w"), indent=1)
    PipelineCard.model_validate_json(open("pipeline_card.json").read())   # round trip: the file on disk is valid too
    print(f"  wrote pipeline_card.json (validated by PipelineCard on write and on read back)")
    print(f"  regression floors (measured - {MARGIN}): {ship.name}: R@5 >= {th_ship.min_recall_at_5}, MRR >= {th_ship.min_mrr_at_10}, "
          f"nDCG >= {th_ship.min_ndcg_at_10}, calls <= {th_ship.max_llm_calls_per_query}, p95 <= {th_ship.max_p95_ms:.0f} ms")
    print(f"                                  {ci.name}: R@5 >= {th_ci.min_recall_at_5}, MRR >= {th_ci.min_mrr_at_10}, "
          f"nDCG >= {th_ci.min_ndcg_at_10}, calls <= {th_ci.max_llm_calls_per_query}, p95 <= {th_ci.max_p95_ms:.0f} ms")
    if a.freeze_thresholds:
        json.dump({"configs": {c.name: c.model_dump() for c in (ship, ci)},
                   "thresholds": [json.loads(t.model_dump_json()) for t in (th_ship, th_ci)]}, open("regression_thresholds.json", "w"), indent=1)
        print("  FROZE regression_thresholds.json (commit it; pytest reads it). Do not refreeze just to make a red test green.")
    else:
        print("  regression_thresholds.json NOT changed (use --freeze-thresholds only after a run you trust)")
    card["ship"] = {"config": ship.name, "label": pick.label, **s}
    card["thresholds"] = [json.loads(t.model_dump_json()) for t in (th_ship, th_ci)]
    print()

    # 10. Snowflake estimate
    ch = res.index(ship)["chunks"]
    tok = sum(c["est_tokens"] for c in ch)
    gb = sum(len(c["text"]) + 768 * 4 for c in ch) / 1e9
    llm_tok = float((sdf.prompt_tokens + sdf.completion_tokens).mean())
    print("== 10. Snowflake Cortex Search estimate (NOT run; SQL in snowflake_cortex_search_eval_note.md) ==")
    print(f"  index {len(ch)} chunks, about {tok:,} tokens: embedding about {tok / 1e6 * SF_EMBED:.4f} AI credits (arctic-embed-m-v1.5, {SF_EMBED} per 1M)")
    print(f"  serving about {gb * 1000:.1f} MB (text + 768-dim vectors): about {gb * SF_SERVE:.3f} AI credits per month while RESUMED ({SF_SERVE} per GB-month)")
    print(f"  LLM steps with COMPLETE('llama3.1-8b') for {n} queries: about {llm_tok * n:,.0f} tokens -> about {llm_tok * n / 1e6 * SF_COMPLETE:.4f} AI credits")
    print("  plus X-Small warehouse time (AUTO_SUSPEND = 60, billed per second, 60 s minimum per resume). Suspend, then drop the service.")
    card["snowflake"] = {"chunks": len(ch), "tokens": tok, "embed_credits": tok / 1e6 * SF_EMBED, "mb": gb * 1000,
                         "serve_credits_month": gb * SF_SERVE, "llm_tokens": llm_tok * n, "llm_credits": llm_tok * n / 1e6 * SF_COMPLETE}
    pd.concat([df.assign(config=k) for k, df in runs.items()]).to_csv("results_per_query.csv", index=False)
    json.dump(card, open("eval_card.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("\nwrote eval_card.json, pipeline_card.json, failure_analysis.csv, results_ablation.csv, results_per_query.csv")


if __name__ == "__main__":
    main()
