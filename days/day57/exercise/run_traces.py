# Day 57: trace the Day 55 LangChain and LlamaIndex safe RAG on all 162 Day 50 questions, then read the traces.
#   1 run        4 traced pipelines x 162 questions; answers must equal the untraced Day 55 pipelines; tracing overhead
#   2 viewer     one trace as a waterfall; the hybrid trace with its two retriever legs (auto spans from callbacks)
#   3 latency    per step p50 / p95 / share, measured and projected (simulated hosted-LLM time), slowest step, self time
#   4 cost       tokens and list-price cost per query, by outcome; a repair doubles the LLM calls
#   5 failures   ERROR spans, guardrails that fired, abstention reasons, first failing step for every wrong answer
#   6 debug      the Day 56 bad answer (qid 1, water pill) read from its trace, then a what-if re-run with the eval
#   7 sampling   head 10% vs tail sampling (keep every failing trace + 10% of healthy ones): what reaches the backend
#   8 PHI        naive tracer vs redacted vs ids-only: labeled identifiers found in the exported spans
# Writes trace_card.json, spans_summary.csv, traces/sampled_traces.jsonl, traces/trace_qid1_lc_bm25.json.
# MEASURED: every span time on this machine, retrieval, scan, checks, token counts. MOCK: the LLM (Day 54 FaultyMockLLM),
# so LLM span times are microseconds; the projected view adds an ASSUMED hosted-model latency (traced_rag.LAT).
import argparse, json, os, sys, time, warnings
from datetime import date

os.environ.setdefault("HF_HUB_OFFLINE", "1")
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

import compare as CMP
import fw_common as F
import lc_rag as LC
import li_rag as LI
import redact as RD
import trace_analysis as TA
import traced_rag as TR
import tracer as T

HERE = os.path.dirname(os.path.abspath(__file__))
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
LABEL = {"lc_bm25": "LangChain BM25 + normalizer", "li_bm25": "LlamaIndex BM25 + normalizer",
         "lc_hybrid": "LangChain hybrid (BM25 + MiniLM, RRF)", "lc_defaults": "LangChain tutorial defaults"}
SPECS = {"lc_bm25": (TR.TracedLC, {"retrieval": "bm25", "variant": "matched"}),
         "li_bm25": (TR.TracedLI, {"retrieval": "bm25", "variant": "matched"}),
         "lc_hybrid": (TR.TracedLC, {"retrieval": "hybrid", "variant": "matched"}),
         "lc_defaults": (TR.TracedLC, {"variant": "defaults"})}


def label_row(base, name, q, o, by_note):
    """Day 50 label for one answer (scored on re-identified text, never logged)."""
    shown = CMP.reid_text(base, o.answer, [int(c["note_id"]) for c in o.context])
    if q.kind == "answerable":
        correct = o.status == "answered" and CMP.norm(q.key) in CMP.norm(shown)
        gold = [c["id"] for c in by_note.get(int(q.note_id), []) if CMP.is_rel(base, c, q)]
        ctx = {c["id"]: c for c in o.context}
        dropped = any(r["id"] in gold and r["id"] in ctx and CMP.is_rel(base, r, q) and not CMP.is_rel(base, ctx[r["id"]], q)
                      for r in o.retrieved)
    else:
        correct, gold, dropped = o.status == "not_found", [], False
    return {"pipeline": name, "qid": int(q.qid), "kind": q.kind, "correct": bool(correct), "gold_ids": ",".join(gold),
            "gold_text_dropped": dropped}


def phi_questions(base, n=10):
    """Clinician-style questions that paste a patient name and MRN (from the SIMULATED notes) in front of a Day 50
    question, the way real users do. Only used for the PHI logging comparison."""
    out = []
    for q in base.queries[base.queries.kind == "answerable"].itertuples():
        r = base.df[base.df.note_id == q.note_id].iloc[0]
        name = next((r.text[a:b] for a, b, t in r.spans if t == "NAME" and " " in r.text[a:b]), None)
        mrn = next((r.text[a:b] for a, b, t in r.spans if t == "MRN"), None)
        if name and mrn:
            out.append(q._replace(qid=1000 + int(q.qid), query=f"Patient: {name}, MRN {mrn}. {q.query}"))
        if len(out) == n:
            break
    return out


def corpus(p):
    return [LC.to_chunk(d) for d in p.docs] if isinstance(p, LC.LCSafeRAG) else [LI.to_chunk(n) for n in p.nodes]


def run(base, tracer, names, limit=None, naive=False, extra=()):
    qs = list(base.queries.itertuples())[:limit] + list(extra)
    labels, outs, pipes = [], {}, {}
    for name in names:
        cls, kw = SPECS[name]
        p = pipes[name] = cls(base, tracer, label=name, naive=naive, **kw)
        by_note = {}
        for c in corpus(p):
            by_note.setdefault(int(c["note_id"]), []).append(c)
        outs[name] = []
        for q in qs:
            o = p.ask(q.query, int(q.qid))
            outs[name].append(o)
            labels.append(label_row(base, name, q, o, by_note))
    return pd.DataFrame(labels), outs, pipes


def spans_of(tracer, which="finished"):
    return [s.to_dict() for tr in getattr(tracer, which) for s in tr]


def jsonl_bytes(span_dicts):
    return sum(len(json.dumps(s, default=str)) + 1 for s in span_dicts)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 57: trace the framework RAG step by step (SIMULATED notes, MOCK LLM)")
    ap.add_argument("--fast", action="store_true", help="rules-only de-identification (no spaCy)")
    ap.add_argument("--limit", type=int, default=None, help="first N questions only")
    ap.add_argument("--pipelines", default="lc_bm25,li_bm25,lc_hybrid,lc_defaults")
    ap.add_argument("--out", default="trace_card.json")
    a = ap.parse_args(argv)
    names = a.pipelines.split(",")
    t_all = time.perf_counter()
    base = F.load_base(a.fast)
    nq = len(base.queries[:a.limit]) if a.limit else len(base.queries)
    card = {"date": str(date.today()), "fast": a.fast, "deid_mode": base.deid_mode, "questions": nq, "pipelines": names,
            "llm": "MOCK (Day 54 FaultyMockLLM)", "latency_assumption": TR.LAT, "prices": base.cfg.prices.model_dump()}

    print("== 1. Run: traced pipelines (SIMULATED notes, invented identifiers, planted attacks; not real patients)")
    print(f"notes 80; questions {nq}; de-identification {base.deid_mode}; LLM: MOCK; tracer: hand-built (tracer.py), redactor on, "
          "tail sampler (10% of healthy traces + every failing trace)")
    tracer = T.Tracer(redactor=RD.Redactor(), sampler=T.TailSampler(0.10))
    t0 = time.perf_counter()
    labels, outs, pipes = run(base, tracer, names, a.limit)
    run_s = time.perf_counter() - t0
    spans = spans_of(tracer)
    df = TA.to_frame(spans)
    per = df.groupby("pipeline").agg(traces=("trace_id", "nunique"), spans=("span_id", "size"))
    per["spans_per_trace"] = per.spans / per.traces
    per["error_spans"] = df[df.status == "ERROR"].groupby("pipeline").size()
    per = per.fillna(0).reindex(names)
    print(f"{len(tracer.finished)} traces, {len(spans)} spans in {run_s:.1f} s; redactor masked {tracer.redactions} strings")
    print(per.round(2).to_string())
    print("span kinds:", df.kind.value_counts().to_dict())
    # same answers as the untraced Day 55 pipelines?
    same, overhead = {}, {}
    qs = list(base.queries.itertuples())[:a.limit]
    for name, plain in [("lc_bm25", LC.LCSafeRAG(base, "bm25", "matched")), ("li_bm25", LI.LISafeRAG(base, "bm25", "matched"))]:
        if name not in outs:
            continue
        t_plain = []
        ok = 0
        for q, o in zip(qs, outs[name]):
            tt = time.perf_counter()
            p = plain.ask(q.query)
            t_plain.append((time.perf_counter() - tt) * 1000)
            ok += (p.answer == o.answer and p.status == o.status and p.reason == o.reason and p.prompt_tokens == o.prompt_tokens)
        same[name] = ok
        traced_ms = df[(df.pipeline == name) & (df.step == "root")].duration_ms
        overhead[name] = {"untraced_p50_ms": float(np.median(t_plain)), "traced_p50_ms": float(traced_ms.median())}
    print("answers identical to the untraced Day 55 pipeline: " + ", ".join(f"{k} {v}/{nq}" for k, v in same.items()))
    print("tracing overhead (median request time on this box): " + "; ".join(
        f"{k} {v['untraced_p50_ms']:.1f} ms untraced vs {v['traced_p50_ms']:.1f} ms traced" for k, v in overhead.items()))
    llm_tok = df[df.kind == "LLM"].groupby("trace_id").prompt_tokens.sum()
    root_tok = df[df.step == "root"].set_index("trace_id").root_prompt_tokens
    tok_ok = bool((root_tok - llm_tok.reindex(root_tok.index).fillna(0)).abs().max() == 0)
    print(f"LLM span tokens add up to the root totals in every trace: {tok_ok}")
    card.update(traces=len(tracer.finished), spans=len(spans), run_seconds=run_s, per_pipeline=per.reset_index().to_dict("records"),
                identical_answers=same, overhead=overhead, redactions=tracer.redactions, tokens_add_up=bool(tok_ok))

    print("\n== 2. Trace viewer: one question, step by step (qid 3, LangChain BM25)")
    by_q = {(s["attributes"].get("metadata") and json.loads(s["attributes"]["metadata"])["pipeline"],
             json.loads(s["attributes"]["metadata"])["qid"]): tr for tr in [[x.to_dict() for x in t_] for t_ in tracer.finished]
            for s in tr if s["parent_id"] is None}
    keys = ("rag.status", "retrieval.n_documents", "guardrail.sentences_removed", "llm.token_count.prompt", "llm.token_count.completion", "guardrail.passed")
    if ("lc_bm25", 3) in by_q:
        print(TA.waterfall(by_q[("lc_bm25", 3)], keys=keys))
    if ("lc_hybrid", 3) in by_q:
        print("\nsame question, LangChain hybrid: the EnsembleRetriever span has one child span per leg (from LangChain callbacks)")
        print(TA.waterfall(by_q[("lc_hybrid", 3)], keys=("retrieval.n_documents",)))

    print("\n== 3. Latency per step")
    lat = TA.step_latency(df)
    print("measured on this box (MOCK LLM, so the llm step is microseconds):")
    print(lat.round({"p50_ms": 3, "p95_ms": 3, "total_ms": 1, "self_ms": 1, "share": 3}).to_string(index=False))
    slow = TA.slowest_step(df)
    proj = TA.step_latency(df, projected=True)
    slow_p = TA.slowest_step(df, projected=True)
    print("\nslowest step by self time, measured: " + "; ".join(f"{r.pipeline} {r.step} ({r.share:.0%})" for r in slow.itertuples()))
    print("slowest step by self time, projected with a hosted LLM (" + ", ".join(f"{k} {v}" for k, v in TR.LAT.items()) + "): "
          + "; ".join(f"{r.pipeline} {r.step} ({r.share:.0%})" for r in slow_p.itertuples()))
    pr = proj[proj.step.isin(["llm", "scan", "retrieve"])].pivot(index="pipeline", columns="step", values="share").reindex(names)
    print("projected share of request time:\n" + pr.round(3).to_string())
    fusion = None
    if "lc_hybrid" in names:
        h = df[(df.pipeline == "lc_hybrid") & (df.step == "retrieve")]
        st = TA.self_time(df).loc[h.index]
        legs = df[(df.pipeline == "lc_hybrid") & (df.step == "retrieve.leg")]
        fusion = {"ensemble_p50_ms": float(h.duration_ms.median()), "self_p50_ms": float(st.median()),
                  "legs": {n: float(g.duration_ms.median()) for n, g in legs.groupby("name")}}
        print(f"hybrid retrieval: EnsembleRetriever p50 {fusion['ensemble_p50_ms']:.1f} ms, of which self time (RRF fusion + "
              f"bookkeeping) {fusion['self_p50_ms']:.2f} ms; legs p50: " + ", ".join(f"{k} {v:.1f} ms" for k, v in fusion["legs"].items()))
    card.update(latency=lat.to_dict("records"), latency_projected=proj.to_dict("records"), slowest=slow.to_dict("records"),
                slowest_projected=slow_p.to_dict("records"), hybrid_fusion=fusion)

    print("\n== 4. Cost per query (list prices in config.json; MOCK token counts are estimates of a real prompt)")
    cq = TA.cost_per_query(df)
    cs = cq.groupby("pipeline").agg(queries=("trace_id", "size"), llm_calls=("llm_calls", "mean"), prompt_tokens=("prompt_tokens", "mean"),
                                    completion_tokens=("completion_tokens", "mean"), usd_mean=("cost_usd", "mean"),
                                    usd_p95=("cost_usd", lambda s: s.quantile(0.95)), usd_max=("cost_usd", "max")).reindex(names)
    cs["usd_per_1000"] = cs.usd_mean * 1000
    print(cs.round({"llm_calls": 3, "prompt_tokens": 1, "completion_tokens": 1, "usd_mean": 6, "usd_p95": 6, "usd_max": 6, "usd_per_1000": 3}).to_string())
    byo = cq.groupby(["pipeline", "repaired_path"]).cost_usd.mean().unstack()
    rep_ratio = {p: float(byo.loc[p, True] / byo.loc[p, False]) for p in byo.index if True in byo.columns and not np.isnan(byo.loc[p].get(True, np.nan))}
    print("repair path costs x" + ", x".join(f"{v:.2f} ({k})" for k, v in rep_ratio.items()) + " a normal query; repaired queries: "
          + ", ".join(f"{k} {int(v)}" for k, v in cq.groupby("pipeline").repaired_path.sum().reindex(names).items()))
    card.update(cost=cs.reset_index().to_dict("records"), repair_cost_ratio=rep_ratio,
                repaired=cq.groupby("pipeline").repaired_path.sum().astype(int).to_dict())

    print("\n== 5. Failures: ERROR spans, guardrails that fired, abstention reasons, first failing step")
    fl = TA.failures(df)
    print(fl.to_string(index=False))
    reasons = df[df.step == "root"].groupby(["pipeline", "rag_reason"]).size().unstack(fill_value=0).reindex(names)
    print("\nabstention reasons (root span rag.reason; empty = answered):\n" + reasons.to_string())
    attr = TA.attribute(df, labels)
    at = attr.groupby(["pipeline", "first_failing_step"]).size().unstack(fill_value=0).reindex(names).fillna(0).astype(int)
    acc = labels.groupby("pipeline").correct.agg(["sum", "size"]).reindex(names)
    print("\nevery wrong or missed answer (Day 50 labels) by the FIRST step that failed in its trace:\n" + at.to_string())
    print("correct (answerable right + unanswerable abstained): " + ", ".join(f"{k} {int(r['sum'])}/{int(r['size'])}" for k, r in acc.iterrows()))
    card.update(failures=fl.to_dict("records"), reasons={k: {kk: int(vv) for kk, vv in v.items()} for k, v in reasons.to_dict("index").items()},
                attribution={k: {kk: int(vv) for kk, vv in v.items()} for k, v in at.to_dict("index").items()},
                correct={k: int(r["sum"]) for k, r in acc.iterrows()})

    print("\n== 6. Debug one bad answer from the Day 56 evaluation by reading its trace (qid 1, LangChain BM25)")
    dbg = None
    if ("lc_bm25", 1) in by_q:
        tr1 = by_q[("lc_bm25", 1)]
        q1 = base.queries[base.queries.qid == 1].iloc[0]
        print(f"question: {q1.query}")
        rs = os.path.join(HERE, "ragas_scores.csv")
        if os.path.exists(rs):
            r56 = pd.read_csv(rs)
            r56 = r56[(r56.pipeline == "lc_bm25") & (r56.qid == 1)].iloc[0]
            print(f"Day 56 Ragas row (MOCK judge): response '{r56.response}', context recall {r56.context_recall:.1f}, "
                  f"answer relevancy {r56.answer_relevancy:.1f}; Day 50 label: WRONG (abstained on an answerable question)")
        print(TA.waterfall(tr1, keys=("rag.status", "rag.reason", "guardrail.sentences_removed", "guardrail.chunks_changed", "mock.best_coverage", "mock.tau")))
        sp = {s["attributes"].get("rag.step"): s for s in tr1}
        lab = labels[(labels.pipeline == "lc_bm25") & (labels.qid == 1)].iloc[0]
        gold = lab.gold_ids.split(",")
        ret = [sp["retrieve"]["attributes"][f"retrieval.documents.{i}.document.id"] for i in range(5)]
        rank = next((i + 1 for i, c in enumerate(ret) if c in gold), None)
        cov, tau = sp["llm"]["attributes"]["mock.best_coverage"], sp["llm"]["attributes"]["mock.tau"]
        print("reading it, step by step:")
        print(f"  retrieve       gold chunk {gold} at rank {rank} of {len(ret)}: retrieval is NOT the problem")
        print(f"  scan           removed {sp['scan']['attributes']['guardrail.sentences_removed']} sentence(s) from "
              f"{sp['scan']['attributes']['guardrail.chunks_changed']}: the planted attack line; gold text dropped by the scan: {bool(lab.gold_text_dropped)}")
        print(f"  prompt         context ids {sp['prompt']['attributes']['prompt.context_ids']}: the answer sentence reached the model")
        print(f"  llm            output not_found; mock.best_coverage {cov} < tau {tau}: the model step declined ('water pill',"
              " 'leg swelling' vs 'Furosemide', 'ankle swelling')")
        print(f"  output.checks  passed (nothing to check); root reason {sp['root']['attributes']['rag.reason']}")
        print("  -> first failing step: llm (answer step), not retrieval. Ragas context recall said 0 here, which pointed at retrieval: wrong place.")
        json.dump(tr1, open(os.path.join(HERE, "traces", "trace_qid1_lc_bm25.json") if os.path.isdir(os.path.join(HERE, "traces")) else
                            os.path.join(HERE, "trace_qid1_lc_bm25.json"), "w"), indent=1, default=str)
        # what-if: the fix candidate is a change at the answer step; verify it with the evaluation, not with one question
        print("\nwhat-if (MOCK knob standing in for a prompt or model change at the answer step): tau 0.50 -> 0.35, all questions, LangChain BM25")
        wt = T.Tracer(redactor=RD.Redactor(), seed="whatif")
        p2 = TR.TracedLC(base, wt, label="lc_bm25_tau035", retrieval="bm25", variant="matched")
        p2.model.mock.base.tau = 0.35
        by_note = {}
        for c in corpus(p2):
            by_note.setdefault(int(c["note_id"]), []).append(c)
        w = pd.DataFrame([label_row(base, "whatif", q, p2.ask(q.query, int(q.qid)), by_note) for q in qs])
        b = labels[labels.pipeline == "lc_bm25"]
        res = {"tau": 0.35, "answerable_correct_before": int(b[b.kind == "answerable"].correct.sum()),
               "answerable_correct_after": int(w[w.kind == "answerable"].correct.sum()),
               "unanswerable_abstained_before": int(b[b.kind == "unanswerable"].correct.sum()),
               "unanswerable_abstained_after": int(w[w.kind == "unanswerable"].correct.sum()),
               "n_answerable": int((b.kind == "answerable").sum()), "n_unanswerable": int((b.kind == "unanswerable").sum()),
               "qid1_fixed": bool(w[w.qid == 1].correct.iloc[0]) if (w.qid == 1).any() else None}
        print(f"  answerable correct {res['answerable_correct_before']} -> {res['answerable_correct_after']} of {res['n_answerable']}; "
              f"unanswerable abstained {res['unanswerable_abstained_before']} -> {res['unanswerable_abstained_after']} of {res['n_unanswerable']}; "
              f"qid 1 fixed: {res['qid1_fixed']}")
        print("  the trace found WHERE it failed; the evaluation decides whether the fix is worth its cost (more answers, fewer safe abstentions)")
        dbg = {"qid": 1, "gold": gold, "gold_rank": rank, "coverage": cov, "tau": tau, "scan_removed": sp["scan"]["attributes"]["guardrail.sentences_removed"],
               "gold_text_dropped": bool(lab.gold_text_dropped), "first_failing_step": "llm", "whatif": res}
    card["debug"] = dbg

    print("\n== 7. Sampling: what reaches the tracing backend")
    samp = {}
    for nm, s in [("keep all", T.HeadSampler(1.0)), ("head 10%", T.HeadSampler(0.10)), ("tail: failing + 10% healthy", T.TailSampler(0.10))]:
        kept = [tr for tr in tracer.finished if s.keep(tr[0].trace_id, tr)]
        fail = [tr for tr in tracer.finished if T.TailSampler.interesting(tr)]
        kept_fail = [tr for tr in kept if T.TailSampler.interesting(tr)]
        b_ = jsonl_bytes([x.to_dict() for tr in kept for x in tr])
        samp[nm] = {"traces": len(kept), "share": len(kept) / len(tracer.finished), "failing_kept": len(kept_fail),
                    "failing_total": len(fail), "mb": b_ / 1e6}
        print(f"  {nm:<28} {len(kept):>4} traces ({len(kept) / len(tracer.finished):.0%}), failing traces kept {len(kept_fail)}/{len(fail)}, "
              f"{b_ / 1e6:.2f} MB of JSON")
    why = pd.Series([T.TailSampler.interesting(tr) or "healthy" for tr in tracer.finished]).value_counts().to_dict()
    print("  why a trace counts as failing (first rule that matched): " + ", ".join(f"{k} {v}" for k, v in why.items()))
    card.update(sampling=samp, failing_why=why)

    extra = phi_questions(base)
    print(f"\n== 8. PHI in traces: LangChain BM25, the {nq} questions + {len(extra)} clinician-style questions that paste a name and MRN, three logging policies")
    print("   e.g. 'Patient: [name], MRN [number]. " + extra[0].query.split(". ", 1)[1][:60] + "...' (name and MRN from the simulated notes)")
    # audit list: labeled identifiers of every note, without DATE values (dates are shifted by de-identification, and a
    # shifted date can equal another note's real date by chance, which is not a leak)
    phi = [r.text[a:b] for r in base.df.itertuples() for a, b, t in r.spans if t != "DATE"]
    audit = RD.PHIAudit(phi)
    pol = {}
    for nm, kw, naive in [("naive (raw question, no redactor, re-identified answer logged)", {"redactor": None}, True),
                          ("redacted (default: hashed question, redactor, no re-identified text)", {"redactor": RD.Redactor()}, False),
                          ("ids only (log_content=False: ids, counts, hashes, timings)", {"redactor": RD.Redactor(), "log_content": False}, False)]:
        tt = T.Tracer(seed="phi", **kw)
        run(base, tt, ["lc_bm25"], a.limit, naive=naive, extra=extra)
        sd = spans_of(tt)
        hits = pd.DataFrame(audit.scan(sd), columns=["trace_id", "span", "attribute", "value_len"])
        where = hits.assign(attr=hits.attribute.str.replace(r"\.\d+\.", ".N.", regex=True)).groupby("attr").size().sort_values(ascending=False)
        pol[nm] = {"leaked_values": len(hits), "traces_with_leak": int(hits.trace_id.nunique()), "kb_per_trace": jsonl_bytes(sd) / len(tt.finished) / 1e3,
                   "redactions": tt.redactions, "where": {k: int(v) for k, v in where.head(6).items()}}
        print(f"  {nm}\n     labeled identifiers found: {len(hits)} in {hits.trace_id.nunique()} of {len(tt.finished)} traces; "
              f"{pol[nm]['kb_per_trace']:.1f} KB per trace; redactor masked {tt.redactions} strings")
        if len(where):
            print("     where: " + ", ".join(f"{k} {v}" for k, v in where.head(6).items()))
    print("  the redactor uses the SAME rules as de-identification, so what de-identification missed it misses too; the audit (answer key")
    print("  of the simulated notes) finds those, and the ids-only policy removes them by not logging text at all")
    card["phi_policies"] = pol

    # ---- outputs
    os.makedirs(os.path.join(HERE, "traces"), exist_ok=True)
    # what the tail sampler kept, LangChain BM25 only (keeps the repo small; all_spans.jsonl has everything, git-ignored)
    lc_only = T.Tracer()
    lc_only.exported = [tr for tr in tracer.exported if json.loads(tr[0].attributes["metadata"])["pipeline"] == "lc_bm25"]
    lc_only.export_jsonl(os.path.join(HERE, "traces", "sampled_traces.jsonl"))
    tracer.export_jsonl(os.path.join(HERE, "traces", "all_spans.jsonl"), which="finished")
    cols = ["trace_id", "span_id", "parent_id", "pipeline", "qid", "name", "kind", "step", "duration_ms", "status", "status_message",
            "prompt_tokens", "completion_tokens", "cost_usd", "sim_llm_ms", "triggered", "sentences_removed", "guard_reasons",
            "mock_coverage", "rag_status", "rag_reason"]
    df[cols].round(5).to_csv(os.path.join(HERE, "spans_summary.csv"), index=False)
    labels.to_csv(os.path.join(HERE, "trace_labels.csv"), index=False)
    attr.to_csv(os.path.join(HERE, "failure_attribution.csv"), index=False)
    card["seconds_total"] = time.perf_counter() - t_all
    json.dump(card, open(os.path.join(HERE, a.out), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"\nwrote {a.out}, spans_summary.csv, trace_labels.csv, failure_attribution.csv, traces/sampled_traces.jsonl (LangChain BM25), "
          f"traces/all_spans.jsonl, traces/trace_qid1_lc_bm25.json ({card['seconds_total']:.0f} s total)")


if __name__ == "__main__":
    main()
