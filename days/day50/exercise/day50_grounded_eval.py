# Day 50: grounded answers with citations over the chunks the Day 49 pipeline retrieves. All data is SIMULATED.
#   python day50_grounded_eval.py                      # MiniLM + cross-encoder + NLI if installed (numpy fallbacks otherwise), MOCK LLM
#   python day50_grounded_eval.py --fast               # numpy only: LSA dense, lexical rerank, overlap support check
#   python day50_grounded_eval.py --freeze-thresholds  # ALSO rewrite answer_thresholds.json (only from a run you trust)
#   python day50_grounded_eval.py --llm real           # optional: real OpenAI-compatible LLM, key in LLM_API_KEY / XAI_API_KEY
# Sections: 1 data + retrieved context, 2 the grounding prompt, 3 schema rejects bad output, 4 abstention threshold
#           (2-fold), 5 main run, 6 validation + repair, 7 support checks, 8 ablations, 9 by question type,
#           10 failure analysis, 11 tokens, cost, latency + Snowflake estimate, 12 answer card + thresholds
import argparse, json, math, re, time
from datetime import date
import numpy as np
import pandas as pd
import grounding as G
import llm_client
import pipeline as P
from answer_schema import AnswerCard, AnswerMetrics, AnswerThresholds, GroundedAnswer
from pipeline_config import PipelineConfig
from pydantic import ValidationError
from queries50 import build
from retrieval_eval import is_relevant

SF_COMPLETE = 0.132   # AI_COMPLETE / COMPLETE llama3.1-8b, AI credits per 1M tokens (consumption table, Nov 20, 2026)
MARGIN = 0.03         # regression floors sit this far from the frozen run (about 4 of 126 answerable questions)
TAUS = [round(x, 2) for x in np.arange(0.20, 0.81, 0.05)]


def norm(s):
    return " ".join(str(s).split()).lower()


def pct(x, p):
    return float(np.percentile(x, p)) if len(x) else 0.0


def retrieve(pipe, queries):
    """Day 49 pipeline, run once per question: top 10 chunk indices, retrieval ms, LLM calls/tokens of the plan."""
    out = {}
    pipe.search(queries[0]["query"])   # warm-up, not timed
    for q in queries:
        plan = pipe.plan(q["query"])
        top, info = pipe.search(q["query"], plan)
        pt = ct = 0
        for t in info["tasks"]:
            a, b = pipe.res.llm_usage(t, q["query"])
            pt, ct = pt + a, ct + b
        out[q["qid"]] = {"top": [int(j) for j in top], "ms": info["ms"], "calls": len(info["tasks"]), "pt": pt, "ct": ct}
    return out


def context(chunks, idx):
    return [{"id": f"c{j}", "note_id": chunks[j]["note_id"], "section": chunks[j]["section"], "text": chunks[j]["text"]} for j in idx]


def run(queries, R, chunks, llm, k=5, abstain=True, repair=True, support="overlap", nli=None, filt=True, oracle=False,
        price=(llm_client.PRICE_IN, llm_client.PRICE_OUT)):
    """One configuration over every question. One row per question with every check and metric input."""
    gen = G.Generator(llm, abstain=abstain, repair=repair, cache_path=None if llm.name == "mock" else "llm_cache_grounded_real.json")
    text_of = {f"c{j}": c["text"] for j, c in enumerate(chunks)}
    rows = []
    for q in queries:
        top = R[q["qid"]]["top"]
        idx = top[:k]
        ans_q = q["kind"] == "answerable"
        if oracle and ans_q:   # isolate generation: put the gold chunk first, whatever retrieval did
            gold = [j for j, c in enumerate(chunks) if is_relevant(c, q)]
            idx = gold[:1] + [j for j in top if j not in gold[:1]][:k - 1]
        ctx = context(chunks, idx)
        gold_in = ans_q and any(is_relevant(chunks[j], q) for j in idx)
        o = gen(q["query"], ctx)
        a = o["answer"]
        srows, nli_ms = G.support_check(a, text_of, support, nli)
        final = G.keep_supported(a, srows) if filt else a
        bad = set(o["bad_sentences"])
        pre_text, fin_text = norm(a.render()), norm(final.render())
        key = norm(q["key"]) if ans_q else None
        relevant_ids = {f"c{j}" for j in idx if ans_q and is_relevant(chunks[j], q)}
        rows.append({
            "qid": q["qid"], "kind": q["kind"], "qtype": q["qtype"], "query": q["query"], "key": q["key"], "note_id": q["note_id"],
            "ctx_ids": " ".join(c["id"] for c in ctx), "gold_in_ctx": gold_in,
            "fault": o["fault"] or "", "first_error": o["first_error"] or "", "repaired": o["repaired"], "failed_closed": o["failed_closed"],
            "attempts": o["attempts"], "raw_json": o["raw_json"], "raw_n_sent": o["raw_n_sent"], "raw_n_sent_cited": o["raw_n_sent_cited"],
            "raw_n_cited": o["raw_n_cited"], "raw_n_valid": o["raw_n_valid"],
            "status_model": a.status, "n_sent": len(a.sentences), "n_supported": sum(r["supported"] for r in srows),
            "n_supported_overlap": sum(r["overlap"] >= G.OVERLAP_MIN for r in srows),
            "n_supported_nli": sum(r.get("nli", 0) >= G.NLI_MIN for r in srows) if nli is not None else np.nan,
            "n_pairs": sum(len(r["pair_supported"]) for r in srows), "n_pairs_supported": sum(sum(r["pair_supported"]) for r in srows),
            "n_injected": sum(r["text"] in bad for r in srows), "n_injected_caught": sum(r["text"] in bad and not r["supported"] for r in srows),
            "n_clean_flagged": sum(r["text"] not in bad and not r["supported"] for r in srows),
            "n_clean_flagged_overlap": sum(r["text"] not in bad and r["overlap"] < G.OVERLAP_MIN for r in srows),
            "n_clean_flagged_nli": sum(r["text"] not in bad and r.get("nli", 0) < G.NLI_MIN for r in srows) if nli is not None else np.nan,
            "n_injected_caught_overlap": sum(r["text"] in bad and r["overlap"] < G.OVERLAP_MIN for r in srows),
            "n_injected_caught_nli": sum(r["text"] in bad and r.get("nli", 0) < G.NLI_MIN for r in srows) if nli is not None else np.nan,
            "n_clean_flagged_nli_chunk": sum(r["text"] not in bad and r.get("nli_chunk", 0) < G.NLI_MIN for r in srows) if nli is not None else np.nan,
            "n_injected_caught_nli_chunk": sum(r["text"] in bad and r.get("nli_chunk", 0) < G.NLI_MIN for r in srows) if nli is not None else np.nan,
            "unsupported_kept": sum(not r["supported"] for r in srows) if not filt else 0,
            "status": final.status, "answer": final.render(),
            "correct": bool(ans_q and final.status == "answered" and key in fin_text),
            "correct_before_filter": bool(ans_q and a.status == "answered" and key in pre_text),
            "cited_gold": bool(relevant_ids & set(final.cited_ids())),
            "best_coverage": getattr(llm, "last", {}).get("best_coverage", np.nan),
            "prompt_tokens": o["prompt_tokens"], "completion_tokens": o["completion_tokens"],
            "usd": (o["prompt_tokens"] * price[0] + o["completion_tokens"] * price[1]) / 1e6,
            "retr_usd": (R[q["qid"]]["pt"] * price[0] + R[q["qid"]]["ct"] * price[1]) / 1e6,
            "gen_ms": o["gen_ms"], "support_ms": nli_ms, "retr_ms": R[q["qid"]]["ms"]})
    gen.save()
    return pd.DataFrame(rows)


def summarize(d):
    a, u = d[d.kind == "answerable"], d[d.kind == "unanswerable"]
    answered = a[a.status == "answered"]
    s = {"n_answerable": len(a), "n_unanswerable": len(u),
         "correct_rate": a.correct.mean(), "precision_when_answered": answered.correct.mean() if len(answered) else 0.0,
         "false_abstain_rate": (a.status == "not_found").mean(), "correct_not_found_rate": (u.status == "not_found").mean(),
         "hallucinated_rate": (u.status == "answered").mean(),
         "abstain_accuracy": ((a.status == "answered").sum() + (u.status == "not_found").sum()) / len(d),
         "raw_citation_validity": d.raw_n_valid.sum() / max(d.raw_n_cited.sum(), 1),
         "raw_sentence_citation_coverage": d.raw_n_sent_cited.sum() / max(d.raw_n_sent.sum(), 1),
         "first_try_valid": (d.first_error == "").mean(),
         "citation_precision": d.n_pairs_supported.sum() / max(d.n_pairs.sum(), 1),
         "sentence_support_rate_before_filter": d.n_supported.sum() / max(d.n_sent.sum(), 1),
         "unsupported_kept": int(d.unsupported_kept.sum()),
         "cited_gold_rate": a.cited_gold.mean(),
         "prompt_tokens_mean": d.prompt_tokens.mean(), "completion_tokens_mean": d.completion_tokens.mean(),
         "usd_per_1k_questions": d.usd.mean() * 1000, "usd_per_1k_with_retrieval": (d.usd + d.retr_usd).mean() * 1000,
         "repairs": int(d.repaired.sum()), "failed_closed": int(d.failed_closed.sum())}
    return {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in s.items()}


def floor2(x):
    return math.floor(x * 100 + 1e-9) / 100


def ceil2(x):
    return math.ceil(x * 100 - 1e-9) / 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="numpy only: LSA dense, lexical rerank, overlap support")
    ap.add_argument("--llm", default="mock", help="mock (default, offline) or real (needs LLM_API_KEY / XAI_API_KEY)")
    ap.add_argument("--freeze-thresholds", action="store_true")
    a = ap.parse_args()
    notes, qdf = build()
    queries = qdf.to_dict("records")
    na, nu = int((qdf.kind == "answerable").sum()), int((qdf.kind == "unanswerable").sum())
    res = P.Resources(notes, P.MockPipelineLLM())   # Day 49 retrieval LLM steps (dx filter, router) stay on the mock
    ship49 = json.load(open("pipeline_card.json"))["config"]

    # which local models are really available? fall back instead of crashing
    dense_ok = ce_ok = not a.fast
    nli = None
    if dense_ok:
        try:
            res.minilm(); res.cross_encoder()
        except Exception as e:
            print(f"(sentence-transformers not available: {type(e).__name__}; numpy LSA + lexical rerank fallback)")
            dense_ok = ce_ok = False
    if dense_ok:
        try:
            nli = G.NLISupport()
        except Exception as e:
            print(f"(NLI model not available: {type(e).__name__}; support check = token overlap only)")
    support = "both" if nli is not None else "overlap"

    def cfg_of(name, numpy=False):
        d = json.loads(json.dumps(ship49)); d["name"] = name
        if numpy or not dense_ok:
            d["retrieval"]["dense_model"], d["rerank"]["mode"] = "lsa", "lexical"
        return PipelineConfig.model_validate(d)

    ship_cfg, ci_cfg = cfg_of("full-router"), cfg_of("ci-numpy", numpy=True)
    pipe = P.Pipeline(ship_cfg, res)
    chunks = pipe.ix["chunks"]
    R = retrieve(pipe, queries)
    pipe_ci = P.Pipeline(ci_cfg, res)
    R_ci = retrieve(pipe_ci, queries) if ship_cfg.retrieval.dense_model != "lsa" else R
    card = {"notes": len(notes), "chunks": len(chunks), "questions": len(queries), "answerable": na, "unanswerable": nu,
            "retrieval": f"Day 49 {ship_cfg.name}: " + ("MiniLM + BM25, RRF, cross-encoder rerank" if dense_ok else "LSA + BM25, RRF, lexical rerank (numpy fallback)"),
            "support": support, "nli_model": nli.name if nli else None, "llm": a.llm}

    # 1. data
    print(f"== 1. Data: {len(notes)} SIMULATED discharge summaries -> {len(chunks)} section chunks; {len(queries)} questions "
          f"({na} answerable, one planted fact each; {nu} UNANSWERABLE, absence checked in all notes) ==")
    print(f"  retrieval = {card['retrieval']} (dx filter + router, MOCK retrieval LLM); context = top k chunks, ids c<index>")
    print(f"  generator = {'MOCK grounded LLM (deterministic, extractive, NOT a language model)' if a.llm == 'mock' else 'real ' + llm_client.MODEL}")
    print(f"  support check = {support}" + (f" (token overlap >= {G.OVERLAP_MIN} AND {nli.name} entailment >= {G.NLI_MIN})" if nli else f" (token overlap >= {G.OVERLAP_MIN})"))
    ctx_rec = {}
    for k in (3, 5, 8, 10):
        ctx_rec[k] = float(np.mean([any(is_relevant(chunks[j], q) for j in R[q["qid"]]["top"][:k]) for q in queries if q["kind"] == "answerable"]))
    print("  gold chunk in the context (answerable): " + ", ".join(f"k={k}: {v:.3f}" for k, v in ctx_rec.items()))
    rms = [R[q["qid"]]["ms"] for q in queries]
    print(f"  retrieval latency per question: p50 {pct(rms, 50):.0f} ms, p95 {pct(rms, 95):.0f} ms (local CPU)\n")
    card["ctx_recall"], card["retr_p50"], card["retr_p95"] = ctx_rec, pct(rms, 50), pct(rms, 95)

    # 2. the prompt
    q0 = queries[0]
    m = G.build_messages(q0["query"], context(chunks, R[q0["qid"]]["top"][:5]))
    print("== 2. The grounding prompt (system + user; chunk texts cut here for printing) ==")
    print("  SYSTEM: " + m[0]["content"])
    for line in m[1]["content"].split("\n"):
        if line.startswith("<chunk") or line.startswith(("RULES", "1.", "2.", "3.", "4.", "5.", "Return", "<question", "TASK", "<context", "</context")):
            print("  " + line[:150])
    print(f"  prompt size: about {G.est_tokens(m[0]['content'] + m[1]['content'])} tokens for 5 chunks\n")
    card["prompt_example"] = m[1]["content"]

    # 3. schema
    print("== 3. The answer schema rejects bad output (Pydantic, allowed ids = the context ids) ==")
    allowed = {"c12", "c40"}
    tests = [("valid answer", '{"status": "answered", "sentences": [{"text": "Furosemide was increased to 40 mg twice daily.", "citations": ["c12"]}]}'),
             ("valid not_found", '{"status": "not_found", "sentences": []}'),
             ("sentence without a citation", '{"status": "answered", "sentences": [{"text": "Furosemide was increased.", "citations": []}]}'),
             ("cited id not in the context", '{"status": "answered", "sentences": [{"text": "Furosemide was increased.", "citations": ["c99"]}]}'),
             ("id in the wrong format", '{"status": "answered", "sentences": [{"text": "Furosemide was increased.", "citations": ["12"]}]}'),
             ("answered with no sentences", '{"status": "answered", "sentences": []}'),
             ("not_found but has sentences", '{"status": "not_found", "sentences": [{"text": "Maybe sepsis.", "citations": ["c40"]}]}'),
             ("unknown key", '{"status": "answered", "confidence": 0.9, "sentences": [{"text": "Aspirin stopped.", "citations": ["c40"]}]}'),
             ("prose instead of JSON", "The patient had furosemide increased [c12].")]
    schema_rows = []
    for name, txt in tests:
        ans, err = G.parse_answer(txt, allowed)
        schema_rows.append({"case": name, "ok": ans is not None, "error": err or ""})
        print(f"  {name:30s} -> {'ACCEPTED' if ans else 'REJECTED: ' + err[:95]}")
    card["schema_tests"] = schema_rows
    print()

    # 4. abstention threshold: tune on odd qids, check on even qids (always on the MOCK: tau is the mock's abstain knob)
    print("== 4. Abstention threshold tau (mock: abstain when the best sentence covers < tau of the question) ==")
    print("  2-fold: pick tau on ODD qids by balanced score = (correct answers + correct not_found) / 2, check on EVEN qids")
    sweep = []
    for t in TAUS:
        d = run(queries, R, chunks, G.MockGroundedLLM(tau=t), k=5, support=support, nli=nli)
        for fold, sub in (("odd", d[d.qid % 2 == 1]), ("even", d[d.qid % 2 == 0]), ("all", d)):
            s = summarize(sub)
            sweep.append({"tau": t, "fold": fold, "correct_rate": s["correct_rate"], "false_abstain_rate": s["false_abstain_rate"],
                          "correct_not_found_rate": s["correct_not_found_rate"], "balanced": (s["correct_rate"] + s["correct_not_found_rate"]) / 2})
    SW = pd.DataFrame(sweep)
    odd = SW[SW.fold == "odd"].sort_values(["balanced", "tau"], ascending=[False, True])
    tau = float(odd.iloc[0].tau)
    ev = SW[(SW.fold == "even") & (SW.tau == tau)].iloc[0]
    print(SW[SW.fold == "all"][["tau", "correct_rate", "false_abstain_rate", "correct_not_found_rate", "balanced"]].round(3).to_string(index=False))
    print(f"  picked on odd qids: tau = {tau:.2f} (balanced {odd.iloc[0].balanced:.3f}); on even qids: correct {ev.correct_rate:.3f}, "
          f"false abstain {ev.false_abstain_rate:.3f}, correct not_found {ev.correct_not_found_rate:.3f}\n")
    card["sweep"], card["tau"] = SW.to_dict("records"), tau
    card["tau_even"] = {k: float(ev[k]) for k in ("correct_rate", "false_abstain_rate", "correct_not_found_rate", "balanced")}

    # 5. main run
    llm = G.MockGroundedLLM(tau=tau) if a.llm == "mock" else G.get_llm("real")
    if nli is not None:
        nli.cache = {}   # time the support check from a cold cache (the sweep above already filled it)
    t0 = time.perf_counter()
    D = run(queries, R, chunks, llm, k=5, support=support, nli=nli)
    wall = time.perf_counter() - t0
    S = summarize(D)
    print(f"== 5. Main run: k=5, abstain rule ON, one repair retry, support filter ON ({support}), tau={tau:.2f} ==")
    for kk in ["correct_rate", "precision_when_answered", "false_abstain_rate", "correct_not_found_rate", "hallucinated_rate",
               "abstain_accuracy", "first_try_valid", "raw_citation_validity", "raw_sentence_citation_coverage", "citation_precision",
               "sentence_support_rate_before_filter", "cited_gold_rate"]:
        print(f"  {kk:38s} {S[kk]:.3f}")
    fv = []
    for r in D.itertuples():
        ids = set(r.ctx_ids.split())
        cited = re.findall(r"\bc\d+\b", r.answer)
        fv += [c in ids for c in cited]
    S["final_citation_validity"] = float(np.mean(fv)) if fv else 1.0
    print(f"  {'final_citation_validity (after schema)':38s} {S['final_citation_validity']:.3f}  ({len(fv)} citations shown)")
    print(f"  unsupported sentences shown to the user: {S['unsupported_kept']}; wall time {wall:.1f} s for {len(D)} questions\n")
    card["main"] = S

    # 6. validation + repair
    print("== 6. Validation and repair (the mock injects 5 kinds of faults on purpose, chosen by a hash of the question) ==")
    F = D[D.fault != ""].groupby("fault").agg(n=("qid", "size"), first_invalid=("first_error", lambda s: int((s != "").sum())),
                                              repaired=("repaired", "sum"), failed_closed=("failed_closed", "sum")).reset_index()
    print(F.to_string(index=False))
    print(f"  first replies that failed validation: {int((D.first_error != '').sum())} of {len(D)}; repaired by one retry: {S['repairs']}; "
          f"failed closed: {S['failed_closed']}")
    print("  error examples: " + " | ".join(sorted(set(e[:70] for e in D.first_error if e))[:4]))
    print(f"  repair cost: {int((D.attempts == 2).sum())} second calls; tokens of those questions {int(D[D.attempts == 2].prompt_tokens.sum() + D[D.attempts == 2].completion_tokens.sum()):,} "
          f"of {int(D.prompt_tokens.sum() + D.completion_tokens.sum()):,} total\n")
    card["faults"] = F.to_dict("records")
    card["repair_calls"] = int((D.attempts == 2).sum())
    card["first_invalid"] = int((D.first_error != "").sum())

    # 7. support checks
    print("== 7. Support check per sentence: token overlap vs NLI cross-encoder (before the filter) ==")
    inj, clean = int(D.n_injected.sum()), int(D.n_sent.sum() - D.n_injected.sum())
    sup = {"injected": inj, "clean": clean, "caught_overlap": int(D.n_injected_caught_overlap.sum()),
           "flag_clean_overlap": int(D.n_clean_flagged_overlap.sum()), "caught_ship": int(D.n_injected_caught.sum()), "flag_clean_ship": int(D.n_clean_flagged.sum())}
    if nli is not None:
        sup.update({"caught_nli": int(D.n_injected_caught_nli.sum()), "flag_clean_nli": int(D.n_clean_flagged_nli.sum()),
                    "caught_nli_chunk": int(D.n_injected_caught_nli_chunk.sum()), "flag_clean_nli_chunk": int(D.n_clean_flagged_nli_chunk.sum())})
    print(f"  sentences checked: {int(D.n_sent.sum())} ({inj} injected unsupported: wrong chunk cited or an invented extra sentence; {clean} copied from the chunk)")
    names = {"overlap": "token overlap >= 0.75", "nli_chunk": "NLI, whole chunk as premise", "nli": "NLI, best premise sentence",
             "ship": f"shipped rule ({support})"}
    for meth in ["overlap", "nli_chunk", "nli", "ship"]:
        if f"caught_{meth}" in sup:
            print(f"  {names[meth]:30s} caught {sup['caught_' + meth]}/{inj} injected; flagged {sup['flag_clean_' + meth]}/{clean} clean sentences")
    sms = D[D.n_sent > 0].support_ms
    if nli is not None:
        print(f"  NLI latency per answered question: p50 {pct(sms, 50):.0f} ms, p95 {pct(sms, 95):.0f} ms (CPU, batch per question)")
    sup["nli_p50"], sup["nli_p95"] = pct(sms, 50), pct(sms, 95)
    card["support_stats"] = sup
    print(f"  injected sentences by fault: " + ", ".join(f"{k} {int(v)}" for k, v in D.groupby('fault').n_injected.sum().items() if k and v) + "\n")

    # 8. ablations
    print("== 8. Ablations: change ONE thing from the main run ==")
    AB = [("main run (k=5)", {}), ("- abstain rule in prompt", {"abstain": False}), ("- repair retry", {"repair": False}),
          ("- support filter", {"filt": False}), ("k=3 chunks", {"k": 3}), ("k=8 chunks", {"k": 8}),
          ("oracle context (gold chunk first)", {"oracle": True}), ("numpy retrieval (ci-numpy)", {"R": R_ci})]
    ab_rows = []
    for label, kw in AB:
        kw = dict(kw)
        RR = kw.pop("R", R)
        d = D if label.startswith("main") else run(queries, RR, chunks, G.MockGroundedLLM(tau=tau) if a.llm == "mock" else llm,
                                                     support=support, nli=nli, **{"k": 5, **kw})
        s = summarize(d)
        ab_rows.append({"label": label, **{k: s[k] for k in ["correct_rate", "false_abstain_rate", "correct_not_found_rate", "hallucinated_rate",
                        "citation_precision", "unsupported_kept", "prompt_tokens_mean", "usd_per_1k_questions", "failed_closed"]}})
        if label.startswith("numpy"):
            D_ci = d
    ABD = pd.DataFrame(ab_rows)
    print(ABD.round(3).to_string(index=False) + "\n")
    card["ablations"] = ab_rows

    # 9. by type
    print("== 9. By question type (main run) ==")
    bt = []
    for (kind, qt), sub in D.groupby(["kind", "qtype"], sort=False):
        bt.append({"kind": kind, "qtype": qt, "n": len(sub), "correct": sub.correct.mean() if kind == "answerable" else np.nan,
                   "abstained": (sub.status == "not_found").mean(), "gold_in_ctx": sub.gold_in_ctx.mean() if kind == "answerable" else np.nan})
    BT = pd.DataFrame(bt)
    print(BT.round(3).to_string(index=False) + "\n")
    card["by_type"] = BT.where(BT.notna(), None).to_dict("records")

    # 10. failures
    print("== 10. Failure analysis (main run) ==")

    def reason(r):
        if r.kind == "unanswerable":
            return "unanswerable, but answered from a topic match" if r.status == "answered" else None
        if r.correct:
            return None
        if not r.gold_in_ctx:
            return "retrieval miss: gold chunk not in the top 5"
        if r.correct_before_filter and r.fault == "wrong_chunk":
            return "right sentence, wrong chunk cited (injected); support check removed it"
        if r.correct_before_filter:
            return "support check removed a correct sentence"
        if r.status_model == "not_found":
            return "had the gold chunk, abstained"
        return "had the gold chunk, answered with the wrong sentence"
    D["reason"] = [reason(r) for r in D.itertuples()]
    FA = D[D.reason.notna()]
    rc = FA.reason.value_counts().to_dict()
    for k, v in rc.items():
        print(f"  {v:3d}  {k}")
    fa = FA[["qid", "kind", "qtype", "query", "status", "reason", "answer"]].copy()
    fa["answer"] = fa.answer.str.slice(0, 160)
    fa.to_csv("failure_analysis.csv", index=False)
    print("  written: failure_analysis.csv (" + str(len(fa)) + " rows)")
    for r in FA.head(6).itertuples():
        print(f"  q{r.qid} [{r.qtype}] {r.query[:60]} -> {r.answer[:80]}")
    print()
    card["failure_reasons"], card["n_failures"] = rc, len(FA)
    card["failures"] = fa.head(14).to_dict("records")

    # 11. tokens, cost, latency, Snowflake estimate
    print("== 11. Tokens, cost and latency per question (main run; MOCK token estimates at 4 chars per token) ==")
    tot_tok = D.prompt_tokens.sum() + D.completion_tokens.sum()
    lat = {"prompt_tokens_mean": S["prompt_tokens_mean"], "completion_tokens_mean": S["completion_tokens_mean"],
           "usd_per_1k_gen": S["usd_per_1k_questions"], "usd_per_1k_total": S["usd_per_1k_with_retrieval"],
           "retr_p50": pct(D.retr_ms, 50), "retr_p95": pct(D.retr_ms, 95), "gen_p50": pct(D.gen_ms, 50), "gen_p95": pct(D.gen_ms, 95),
           "support_p95": pct(D.support_ms, 95), "sf_tokens": int(tot_tok), "sf_credits": tot_tok / 1e6 * SF_COMPLETE}
    print(f"  prompt tokens mean {lat['prompt_tokens_mean']:.0f}, completion tokens mean {lat['completion_tokens_mean']:.0f}")
    print(f"  USD per 1,000 questions at {llm_client.MODEL} list price (${llm_client.PRICE_IN}/${llm_client.PRICE_OUT} per 1M): answer step "
          f"${lat['usd_per_1k_gen']:.3f}; with the Day 49 retrieval LLM steps ${lat['usd_per_1k_total']:.3f}")
    print(f"  latency ms: retrieval p50 {lat['retr_p50']:.0f} / p95 {lat['retr_p95']:.0f}; mock generation p95 {lat['gen_p95']:.2f} "
          f"(a real LLM takes hundreds of ms to seconds: NOT measured); support check p95 {lat['support_p95']:.0f}")
    print(f"  Snowflake estimate (not run): {len(D)} questions x the same prompts = about {tot_tok:,} tokens; COMPLETE llama3.1-8b "
          f"at {SF_COMPLETE} AI credits per 1M tokens = about {lat['sf_credits']:.4f} AI credits, plus X-Small warehouse time (AUTO_SUSPEND = 60)\n")
    card["latency_cost"] = lat

    # 12. card + thresholds
    print("== 12. Answer card (Pydantic-validated) and regression floors ==")
    S_ci = summarize(D_ci) if ship_cfg.retrieval.dense_model != "lsa" else S
    def th(name, retr, s, sup_mode):
        return AnswerThresholds(config=name, retrieval=retr, support=sup_mode, k=5, tau=tau,
                                min_correct_rate=floor2(s["correct_rate"] - MARGIN), min_correct_not_found=floor2(s["correct_not_found_rate"] - MARGIN * 2),
                                max_false_abstain=ceil2(s["false_abstain_rate"] + MARGIN), max_hallucinated=ceil2(s["hallucinated_rate"] + MARGIN * 2),
                                min_citation_precision=floor2(s["citation_precision"] - MARGIN), max_unsupported_kept=0)
    thr = [th("ship", ship_cfg.name, S, support)]
    if ship_cfg.retrieval.dense_model != "lsa":
        S_ci_overlap = summarize(run(queries, R_ci, chunks, G.MockGroundedLLM(tau=tau), k=5, support="overlap"))
        thr.append(th("ci-numpy", "ci-numpy", S_ci_overlap, "overlap"))
        card["ci_overlap"] = S_ci_overlap
    known = [f"{v} x {k}" for k, v in rc.items()]
    ac = AnswerCard(created=date.today(), purpose="Grounded, cited answers over SIMULATED discharge summaries (learning project)",
                    retrieval_config=card["retrieval"], generator="MOCK grounded LLM (deterministic, extractive)" if a.llm == "mock" else llm_client.MODEL,
                    support_check=support, k=5, tau=tau,
                    data=f"{len(notes)} simulated notes, {len(chunks)} chunks, {na} answerable + {nu} unanswerable questions",
                    metrics=AnswerMetrics(**{k: S[k] for k in AnswerMetrics.model_fields}),
                    thresholds=thr, known_failures=known,
                    caveats=["The generator is a MOCK: extractive, rule-based, and its glossary was written while looking at the Day 48 queries.",
                             "tau was picked on odd qids; even-qid numbers are reported, but floors use all questions (no separate held-out set).",
                             "Faults are injected on purpose by the mock; a real LLM fails in other ways (paraphrase drift, merged facts).",
                             "Token counts are estimates (4 characters per token); real LLM latency was not measured."],
                    not_run=["real LLM API (no key on the lesson box)", "Snowflake Cortex COMPLETE / Cortex Search (no connection on the lesson box)"])
    json.dump(json.loads(ac.model_dump_json()), open("answer_card.json", "w"), indent=1)
    print("  answer_card.json validated and written")
    for t in thr:
        print(f"  floors {t.config}: correct >= {t.min_correct_rate}, correct not_found >= {t.min_correct_not_found}, false abstain <= "
              f"{t.max_false_abstain}, hallucinated <= {t.max_hallucinated}, citation precision >= {t.min_citation_precision}, unsupported shown <= 0")
    if a.freeze_thresholds:
        json.dump({"frozen": str(date.today()), "thresholds": [json.loads(t.model_dump_json()) for t in thr]}, open("answer_thresholds.json", "w"), indent=1)
        print("  answer_thresholds.json frozen from this run")
    card["thresholds"] = [json.loads(t.model_dump_json()) for t in thr]
    D.to_csv("results_per_question.csv", index=False)
    ABD.to_csv("results_ablation.csv", index=False)
    json.dump(card, open("eval_card.json", "w"), indent=1, default=lambda o: None if o is None or (isinstance(o, float) and np.isnan(o)) else (o.item() if hasattr(o, "item") else str(o)))
    print("  written: eval_card.json, results_per_question.csv, results_ablation.csv")


if __name__ == "__main__":
    main()
