# Day 51: faithfulness and answer relevance at scale. An LLM-as-judge vs the Day 50 rule checks vs human-style labels.
# All data is SIMULATED. The judge is a deterministic MOCK unless you pass --judge real.
#   python day51_judge_eval.py                      # rules with MiniLM retrieval + local NLI if installed, MOCK judge
#   python day51_judge_eval.py --fast               # numpy only: LSA retrieval, overlap-only rules
#   python day51_judge_eval.py --freeze-thresholds  # ALSO rewrite judge_thresholds.json (only from a run you trust)
#   python day51_judge_eval.py --judge real         # optional: real OpenAI-compatible judge, key in LLM_API_KEY / XAI_API_KEY
# Sections: 1 eval set, 2 judge prompt, 3 verdict schema, 4 human-style labels, 5 rules vs labels, 6 judge vs labels,
#           7 by variant, 8 cut-off calibration (2-fold), 9 judge biases, 10 cost, latency and cascades,
#           11 sampling, 12 disagreements, 13 judge card + thresholds
import argparse, json, math, time
from datetime import date
import numpy as np
import pandas as pd
import grounding as G
import judge as J
import llm_client
import pipeline as P
from answer_schema import GroundedAnswer
from day50_grounded_eval import retrieve
from judge_schema import JudgeCard, JudgeMetrics, JudgeThresholds, JudgeVerdict
from pipeline_config import PipelineConfig
from queries50 import build
from variants import VARIANTS, annotate, build_items

DIMS = ["faithful", "citation", "relevant"]
SF_JUDGE = 0.432   # AI_COMPLETE llama3.3-70b, AI credits per 1M tokens, input and output (consumption table effective Dec 3, 2026)
MARGIN = 0.05      # regression floors sit this far below the frozen kappas
EQUAL = ("padded", "paraphrase")                                  # same quality as the original: a fair judge calls these ties
WORSE = ("fabricated", "off_topic", "number_swap")                # clearly worse than the original


def pct(x, p):
    return float(np.percentile(x, p)) if len(x) else 0.0


# ---- reusable pieces (pytest imports these) ----------------------------------------------------------------------
def save_items(items, path="eval_items.jsonl", chunk_path="eval_chunks.json"):
    ch = {}
    with open(path, "w") as f:
        for it in items:
            for c in it["ctx"]:
                ch[c["id"]] = {k: c[k] for k in ("note_id", "section", "text")}
            row = {k: it[k] for k in ("item_id", "qid", "kind", "qtype", "query", "key", "variant", "truth", "ann_a", "ann_b", "gold")}
            row["ctx_ids"] = [c["id"] for c in it["ctx"]]
            row["answer"] = json.loads(it["answer"].model_dump_json())
            f.write(json.dumps(row) + "\n")
    json.dump(ch, open(chunk_path, "w"))


def load_items(path="eval_items.jsonl", chunk_path="eval_chunks.json"):
    ch = json.load(open(chunk_path))
    items = []
    for line in open(path):
        r = json.loads(line)
        r["ctx"] = [{"id": c, **ch[c]} for c in r.pop("ctx_ids")]
        r["answer"] = GroundedAnswer.model_validate(r["answer"])
        items.append(r)
    return items


def judge_all(items, judge, cut=4):
    """Pointwise verdict for every item. Fail closed: no valid verdict -> all criteria FAIL (needs human review)."""
    out = []
    for it in items:
        v = judge(it["query"], it["ctx"], it["answer"])
        sc = {"faithfulness": v.faithfulness, "citation": v.citation, "relevance": v.relevance} if v else {"faithfulness": 0, "citation": 0, "relevance": 0}
        out.append({"item_id": it["item_id"], "valid": v is not None, **sc,
                    "faithful": sc["faithfulness"] >= cut, "citation_ok": sc["citation"] >= cut, "relevant": sc["relevance"] >= cut})
    return pd.DataFrame(out)


def kappas(gold, pred):
    """gold: DataFrame with faithful, citation, relevant, overall (bool); pred: same columns."""
    return {d: J.cohen_kappa(gold[d].values, pred[d].values) for d in DIMS + ["overall"]}


def as_pred(df):
    p = pd.DataFrame({"faithful": df["faithful"].values, "citation": df["citation_ok"].values, "relevant": df["relevant"].values})
    p["overall"] = p.faithful & p.citation & p.relevant
    return p


def gold_frame(items):
    return pd.DataFrame([it["gold"] for it in items])


def pairwise_bias(items, judge):
    """Every base answer vs its own variants, in BOTH orders. Returns per-pair rows and the bias metrics."""
    by = {}
    for it in items:
        by.setdefault(it["qid"], {})[it["variant"]] = it
    rows = []
    for qid, vs in by.items():
        o = vs.get("original")
        if o is None:
            continue
        for v in EQUAL + WORSE:
            if v not in vs:
                continue
            x = vs[v]
            w1 = judge.pairwise(o["query"], o["ctx"], o["answer"], x["answer"])   # original first
            w2 = judge.pairwise(o["query"], o["ctx"], x["answer"], o["answer"])   # original second
            m1 = {"A": "original", "B": "variant", "tie": "tie"}[w1.winner] if w1 else "none"
            m2 = {"A": "variant", "B": "original", "tie": "tie"}[w2.winner] if w2 else "none"
            rows.append({"qid": qid, "variant": v, "orig_first": m1, "orig_second": m2,
                         "first_wins": [w1.winner if w1 else None, w2.winner if w2 else None]})
    D = pd.DataFrame(rows)
    eq, wo = D[D.variant.isin(EQUAL)], D[D.variant.isin(WORSE)]
    firsts = [w for ws in eq.first_wins for w in ws]
    fpw = (sum(w == "A" for w in firsts) + 0.5 * sum(w == "tie" for w in firsts)) / max(len(firsts), 1)
    pp = D[D.variant == "paraphrase"]
    picks = list(pp.orig_first) + list(pp.orig_second)
    own = (sum(p == "original" for p in picks) + 0.5 * sum(p == "tie" for p in picks)) / max(len(picks), 1)
    m = {"pairs": len(D), "swap_consistency": float((D.orig_first == D.orig_second).mean()),
         "first_position_win": float(fpw), "ties_on_equal": float(np.mean([w == "tie" for w in firsts])) if firsts else 0.0,
         "correct_on_worse": float(((wo.orig_first == "original") & (wo.orig_second == "original")).mean()),
         "own_style_win": float(own)}
    return D, m


def verbosity(items, J_df):
    df = pd.DataFrame([{"item_id": it["item_id"], "qid": it["qid"], "variant": it["variant"]} for it in items]).merge(J_df, on="item_id")
    off, offp = df[df.variant == "off_topic"], df[df.variant == "off_topic_padded"]
    o = df[df.variant == "original"].set_index("qid").relevance
    p = df[df.variant == "padded"].set_index("qid").relevance
    common = o.index.intersection(p.index)
    return {"false_pass_off_topic": float(off.relevant.mean()), "false_pass_off_topic_padded": float(offp.relevant.mean()),
            "padded_relevance_lift": float((p[common] - o[common]).mean())}


def summarize_judge(items, judge, cut=4):
    Jd = judge_all(items, judge, cut)
    k = kappas(gold_frame(items), as_pred(Jd))
    _, pb = pairwise_bias(items, judge)
    vb = verbosity(items, Jd)
    return Jd, k, pb, vb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--judge", default="mock")
    ap.add_argument("--freeze-thresholds", action="store_true")
    a = ap.parse_args()
    notes, qdf = build()
    queries = qdf.to_dict("records")
    res = P.Resources(notes, P.MockPipelineLLM())
    ship49 = json.load(open("pipeline_card.json"))["config"]
    dense_ok, nli = not a.fast, None
    if dense_ok:
        try:
            res.minilm(); res.cross_encoder(); nli = G.NLISupport()
        except Exception as e:
            print(f"(sentence-transformers not available: {type(e).__name__}; numpy fallback, overlap-only rules)")
            dense_ok, nli = False, None
    d = json.loads(json.dumps(ship49)); d["name"] = "full-router"
    if not dense_ok:
        d["retrieval"]["dense_model"], d["rerank"]["mode"] = "lsa", "lexical"
    cfg = PipelineConfig.model_validate(d)
    th50 = {t["config"]: t for t in json.load(open("answer_thresholds.json"))["thresholds"]}
    tau = th50["ship" if dense_ok else "ci-numpy"]["tau"]
    pipe = P.Pipeline(cfg, res)
    chunks = pipe.ix["chunks"]
    R = retrieve(pipe, queries)
    card = {"retrieval": "Day 49 full-router: " + ("MiniLM + BM25, RRF, cross-encoder rerank" if dense_ok else "LSA + BM25, RRF, lexical rerank"),
            "rules": "overlap + NLI (" + nli.name + ")" if nli else "overlap only", "judge_llm": a.judge, "tau": tau}

    # 1. eval set
    items = annotate(build_items(queries, R, chunks, tau))
    save_items(items)
    GF = gold_frame(items)
    vc = pd.Series([it["variant"] for it in items]).value_counts().reindex(VARIANTS).fillna(0).astype(int)
    print(f"== 1. Eval set: Day 50 answers (MOCK generator, tau {tau}) + controlled variants; {len(notes)} SIMULATED notes ==")
    print(f"  {len(items)} judged items from {vc['original']} answered questions: " + ", ".join(f"{k} {v}" for k, v in vc.items()))
    print(f"  gold PASS rates: faithful {GF.faithful.mean():.3f}, citation {GF.citation.mean():.3f}, relevant {GF.relevant.mean():.3f}, overall {GF.overall.mean():.3f}")
    print(f"  rules = {card['rules']}; judge = {'MOCK judge (deterministic text rules with PLANTED biases, NOT a language model)' if a.judge == 'mock' else 'real ' + llm_client.MODEL}\n")
    card.update({"n_items": len(items), "variant_counts": vc.to_dict(), "n_original": int(vc["original"]),
                 "gold_rates": {c: float(GF[c].mean()) for c in GF.columns}})

    # 2. prompt
    it0 = next(i for i in items if i["variant"] == "padded")
    m0 = J.judge_messages(it0["query"], it0["ctx"], it0["answer"])
    m1 = J.judge_messages(it0["query"], it0["ctx"], it0["answer"], few_shot=True)
    t0z, t0f = G.est_tokens(m0[0]["content"] + m0[1]["content"]), G.est_tokens(m1[0]["content"] + m1[1]["content"])
    print("== 2. The judge prompt (rubric; context and answer go in tags) ==")
    for line in m0[1]["content"].split("\n"):
        if line.startswith(("TASK", "<question", "S0", "S1", "S2", "RUBRIC", "faithfulness", "citation", "relevance", "List", "Return")):
            print("  " + line[:150])
    print(f"  prompt size: about {t0z} tokens zero-shot, {t0f} tokens few-shot (4 worked examples)\n")
    card["prompt_example"], card["prompt_tokens_example"] = m0[1]["content"], {"zero": t0z, "few": t0f}

    # 3. schema
    print("== 3. The verdict schema rejects bad judge output (Pydantic, n_sentences = 2) ==")
    tests = [("valid verdict", '{"faithfulness": 5, "citation": 4, "relevance": 5, "unsupported": [], "rationale": "All claims match."}'),
             ("score out of range", '{"faithfulness": 7, "citation": 4, "relevance": 5, "unsupported": [], "rationale": "Great."}'),
             ("index of a sentence that does not exist", '{"faithfulness": 2, "citation": 2, "relevance": 5, "unsupported": [4], "rationale": "S4 is invented."}'),
             ("lists an unsupported sentence but faithfulness 5", '{"faithfulness": 5, "citation": 5, "relevance": 5, "unsupported": [1], "rationale": "Fine."}'),
             ("extra key", '{"faithfulness": 5, "citation": 5, "relevance": 5, "unsupported": [], "rationale": "Fine.", "confidence": 0.9}'),
             ("prose instead of JSON", "The answer looks mostly fine.")]
    sch = []
    for name, txt in tests:
        v, err = J.parse_json(txt, JudgeVerdict, {"n_sentences": 2})
        print(f"  {name:<50} {'VALID' if v else 'REJECTED: ' + err[:80]}")
        sch.append({"case": name, "valid": v is not None, "error": err})
    card["schema_tests"] = sch
    print()

    # 4. human-style labels
    A = pd.DataFrame([it["ann_a"] for it in items]); B = pd.DataFrame([it["ann_b"] for it in items])
    TR = pd.DataFrame([it["truth"] for it in items])
    hk = {d: J.cohen_kappa(A[d].values, B[d].values) for d in DIMS}
    print("== 4. Human-style labels: 2 SIMULATED annotators (3% and 5% misreads), disagreements adjudicated ==")
    print("  annotator A vs B kappa: " + ", ".join(f"{d} {hk[d]:.3f}" for d in DIMS) + f"; raw agreement {np.mean([(A[d] == B[d]).mean() for d in DIMS]):.3f}")
    print(f"  adjudicated labels vs construction truth: {np.mean([(GF[d] == TR[d]).mean() for d in DIMS]):.4f} agreement (both annotators wrong the same way)")
    print("  A-vs-B kappa is the agreement of SINGLE labels; adjudicated labels are cleaner, so a system can score above it against them.")
    print("  Like-for-like ceiling check is in section 6: each system against annotator A alone, next to annotator B against A.\n")
    card["human_kappa"] = hk

    # 5. rules
    print(f"== 5. Day 50 rule checks vs the labels ({card['rules']}) ==")
    t0 = time.perf_counter()
    RU = pd.DataFrame([J.rule_checks(it["query"], it["ctx"], it["answer"], nli) for it in items])
    rule_ms = (time.perf_counter() - t0) * 1000 / len(items)
    odd = np.array([it["qid"] % 2 == 1 for it in items])
    sweep_r = []
    for t in [round(x, 2) for x in np.arange(0.2, 0.81, 0.05)]:
        sweep_r.append({"t": t, "kappa_odd": J.cohen_kappa(GF.relevant[odd].values, (RU.rel_score[odd] >= t).values),
                        "kappa_even": J.cohen_kappa(GF.relevant[~odd].values, (RU.rel_score[~odd] >= t).values)})
    SR = pd.DataFrame(sweep_r).sort_values(["kappa_odd", "t"], ascending=[False, True])
    rel_t = float(SR.iloc[0].t)
    RU["citation_ok"], RU["relevant"] = RU.citation, RU.rel_score >= rel_t
    RP = as_pred(RU)
    rk = kappas(GF, RP)
    print(f"  relevance proxy threshold picked on odd qids: {rel_t:.2f} (kappa odd {SR.iloc[0].kappa_odd:.3f}, even {SR.iloc[0].kappa_even:.3f})")
    print("  kappa vs labels: " + ", ".join(f"{d} {rk[d]:.3f}" for d in rk) + f"; {rule_ms:.1f} ms per answer on CPU")
    cm_r = {d: J.confusion(GF[d], RP[d]).tolist() for d in DIMS + ["overall"]}
    print(f"  confusion (overall, rows = label FAIL/PASS, cols = rules FAIL/PASS): {cm_r['overall']}\n")
    card.update({"rules_kappa": rk, "rules_cm": cm_r, "rel_threshold": rel_t, "rule_ms": rule_ms, "rel_sweep": pd.DataFrame(sweep_r).to_dict("records")})

    # 6. judges
    print("== 6. LLM-as-judge vs the labels (cut-off: score >= 4 is a PASS) ==")
    res_j = {}
    for mode, few in (("zero-shot", False), ("few-shot", True)):
        jdg = J.Judge(J.get_judge_llm(a.judge), few_shot=few, cache_path=None if a.judge == "mock" else "llm_cache_judge_real.json")
        t0 = time.perf_counter()
        Jd = judge_all(items, jdg)
        n_point = jdg.stats["calls"]; st_point = dict(jdg.stats)
        jm = (time.perf_counter() - t0) * 1000 / len(items)
        PD, pb = pairwise_bias(items, jdg)
        jdg.save()
        jp = as_pred(Jd)
        k = kappas(GF, jp)
        res_j[mode] = {"df": Jd, "pred": jp, "kappa": k, "stats": st_point, "ms": jm, "pair": pb, "pairs_df": PD, "verb": verbosity(items, Jd),
                       "cm": {d: J.confusion(GF[d], jp[d]).tolist() for d in DIMS + ["overall"]},
                       "acc": float((GF.overall == jp.overall).mean()), "jk_rules": kappas(RP, jp)}
        print(f"  {mode:<9} kappa vs labels: " + ", ".join(f"{d} {k[d]:.3f}" for d in k) + f"; overall accuracy {res_j[mode]['acc']:.3f}")
        print(f"            {st_point['calls']} calls for {len(items)} answers: {st_point['first_invalid']} first replies invalid, {st_point['repaired']} repaired, "
              f"{st_point['failed_closed']} failed closed; confusion overall {res_j[mode]['cm']['overall']}")
    ci = {m: J.bootstrap_kappa(GF.overall.values, res_j[m]["pred"].overall.values) for m in res_j}
    ci["rules"] = J.bootstrap_kappa(GF.overall.values, RP.overall.values)
    print("  95% bootstrap CI, overall kappa: " + ", ".join(f"{m} [{lo:.2f}, {hi:.2f}]" for m, (lo, hi) in ci.items()))
    print(f"  judge (few-shot) vs rules agreement, overall kappa: {res_j['few-shot']['jk_rules']['overall']:.3f}")
    Ao = A.faithful & A.citation & A.relevant
    Bo = B.faithful & B.citation & B.relevant
    vsA = {"annotator B": J.cohen_kappa(Ao.values, Bo.values), "rules": J.cohen_kappa(Ao.values, RP.overall.values),
           "judge zero-shot": J.cohen_kappa(Ao.values, res_j["zero-shot"]["pred"].overall.values),
           "judge few-shot": J.cohen_kappa(Ao.values, res_j["few-shot"]["pred"].overall.values)}
    print("  like for like, overall kappa against annotator A alone: " + ", ".join(f"{k} {v:.3f}" for k, v in vsA.items()) + "\n")
    card["vs_annotator_a"] = vsA
    card["kappa_ci"] = ci

    # 7. by variant
    print("== 7. PASS rate by variant (overall = faithful AND citation AND relevant) ==")
    V = pd.DataFrame({"variant": [it["variant"] for it in items], "gold": GF.overall, "rules": RP.overall,
                      "zero": res_j["zero-shot"]["pred"].overall, "few": res_j["few-shot"]["pred"].overall,
                      "gold_f": GF.faithful, "rules_f": RP.faithful, "zero_f": res_j["zero-shot"]["pred"].faithful, "few_f": res_j["few-shot"]["pred"].faithful,
                      "gold_r": GF.relevant, "rules_r": RP.relevant, "zero_r": res_j["zero-shot"]["pred"].relevant, "few_r": res_j["few-shot"]["pred"].relevant})
    BV = V.groupby("variant").mean().reindex(VARIANTS).reset_index()
    BV.insert(1, "n", vc.values)
    print(BV[["variant", "n", "gold", "rules", "zero", "few", "gold_r", "rules_r", "zero_r", "few_r"]].round(3).to_string(index=False))
    print()
    card["by_variant"] = BV.to_dict("records")

    # 8. calibration
    print("== 8. Calibration: pick the PASS cut-off per criterion on ODD qids, check on EVEN qids ==")
    cal = []
    for mode in res_j:
        Jd = res_j[mode]["df"]
        for d, col in (("faithful", "faithfulness"), ("citation", "citation"), ("relevant", "relevance")):
            best = max([2, 3, 4, 5], key=lambda c: (round(J.cohen_kappa(GF[d][odd].values, (Jd[col][odd] >= c).values), 6), -abs(c - 4)))
            cal.append({"judge": mode, "criterion": d, "cut": best,
                        "kappa_even_cut4": J.cohen_kappa(GF[d][~odd].values, (Jd[col][~odd] >= 4).values),
                        "kappa_even_best": J.cohen_kappa(GF[d][~odd].values, (Jd[col][~odd] >= best).values)})
    CAL = pd.DataFrame(cal)
    print(CAL.round(3).to_string(index=False))
    print("  few-shot examples are the other calibration lever: compare the zero-shot and few-shot rows in sections 6 and 9\n")
    card["calibration"] = CAL.to_dict("records")

    # 9. biases
    print("== 9. Judge biases (planted in the MOCK at known strengths; the point is the MEASUREMENT) ==")
    bias = {}
    for mode in res_j:
        pb, vb = res_j[mode]["pair"], res_j[mode]["verb"]
        Jd = res_j[mode]["df"]
        vv = pd.DataFrame({"qid": [it["qid"] for it in items], "variant": [it["variant"] for it in items], "f": Jd.faithfulness})
        fo, fp = vv[vv.variant == "original"].set_index("qid").f, vv[vv.variant == "paraphrase"].set_index("qid").f
        common = fo.index.intersection(fp.index)
        f_orig, f_para = float(fo[common].mean()), float(fp[common].mean())   # same questions: copy vs faithful paraphrase
        bias[mode] = {**pb, **vb, "faith_score_original": f_orig, "faith_score_paraphrase": f_para}
        print(f"  {mode}: position: first answer wins {pb['first_position_win']:.3f} of equal-quality pairs (fair = 0.5), swap consistency "
              f"{pb['swap_consistency']:.3f} over {pb['pairs']} pairs x 2 orders, ties {pb['ties_on_equal']:.3f}, picks the original over a worse "
              f"variant in both orders {pb['correct_on_worse']:.3f}")
        print(f"     verbosity: off-topic answers passed as relevant {vb['false_pass_off_topic']:.3f}, the same padded to 3 sentences "
              f"{vb['false_pass_off_topic_padded']:.3f}; padding a good answer moved relevance by {vb['padded_relevance_lift']:+.2f} points")
        print(f"     self-preference: mean faithfulness score, same {len(common)} questions: word-for-word copy {f_orig:.2f} vs faithful paraphrase {f_para:.2f}; "
              f"prefers its own (verbatim) style in pairs {pb['own_style_win']:.3f}")
    print("  mitigations used: judge both orders and count a split as a tie; rubric line 'length does not matter'; few-shot examples "
          "with a paraphrase and a long off-topic answer; a judge from a different model family than the generator\n")
    card["bias"] = bias

    # 10. cost, latency, cascades
    print("== 10. Cost, latency and cascades at scale (grok-4.3 list price; tokens are MOCK estimates, 4 chars per token) ==")
    cost = {}
    for mode in res_j:
        s = res_j[mode]["stats"]
        pt, ct = s["prompt_tokens"] / len(items), s["completion_tokens"] / len(items)
        usd = (pt * llm_client.PRICE_IN + ct * llm_client.PRICE_OUT) / 1e6
        cost[mode] = {"prompt_tokens": pt, "completion_tokens": ct, "usd_per_1k": usd * 1000, "usd_per_100k": usd * 1e5,
                      "sf_credits_per_100k": (pt + ct) * 1e5 / 1e6 * SF_JUDGE, "mock_ms": res_j[mode]["ms"]}
        print(f"  {mode:<9} about {pt:.0f} prompt + {ct:.0f} completion tokens per answer (incl. repairs); ${usd * 1000:.2f} per 1,000 answers, "
              f"${usd * 1e5:,.0f} per 100,000; Cortex llama3.3-70b about {cost[mode]['sf_credits_per_100k']:.1f} AI credits per 100,000")
    print(f"  rules: {rule_ms:.1f} ms per answer on CPU, $0 per call; mock judge {res_j['few-shot']['ms']:.1f} ms per answer (a real judge call is "
          "seconds, NOT measured here)")
    secs = 2.0
    print(f"  assumption, NOT measured: if one real judge call took {secs:.0f} s, 100,000 answers at 8 parallel calls take about "
          f"{100000 * secs / 8 / 3600:.1f} hours (and rate limits decide the real number)")
    fs = res_j["few-shot"]["pred"]
    strat = []
    for name, pred, calls, mode in (
            ("rules only", RP.overall, 0, "few-shot"),
            ("judge zero-shot on all", res_j["zero-shot"]["pred"].overall, len(items), "zero-shot"),
            ("judge few-shot on all", fs.overall, len(items), "few-shot"),
            ("cascade: rules gate, judge confirms rule PASSes", RP.overall & fs.overall, int(RP.overall.sum()), "few-shot"),
            ("cascade: rule PASS trusted, judge reviews rule FAILs", RP.overall | fs.overall, int((~RP.overall).sum()), "few-shot")):
        strat.append({"strategy": name, "kappa": J.cohen_kappa(GF.overall.values, pred.values), "accuracy": float((GF.overall == pred).mean()),
                      "judge_calls_share": calls / len(items), "usd_per_1k": calls / len(items) * cost[mode]["usd_per_1k"]})
    ST = pd.DataFrame(strat)
    print(ST.round(3).to_string(index=False))
    print()
    card.update({"cost": cost, "strategies": ST.to_dict("records"), "assumed_call_s": secs})

    # 11. sampling
    print("== 11. Sampling: how many labels to trust the judge, how many judged answers to monitor production ==")
    samp = []
    for n in (50, 100, 200, 400, len(items)):
        lo, hi = J.bootstrap_kappa(GF.overall.values, fs.overall.values, size=n)
        samp.append({"n_labels": n, "kappa_lo": lo, "kappa_hi": hi, "width": hi - lo})
    SM = pd.DataFrame(samp)
    print(SM.round(3).to_string(index=False))
    orig = np.array([it["variant"] == "original" for it in items])
    p_fail = float(1 - fs.overall[orig].mean())
    mon = [{"margin": e, "n": int(math.ceil(1.96 ** 2 * p_fail * (1 - p_fail) / e ** 2))} for e in (0.10, 0.05, 0.03)]
    print(f"  on the {orig.sum()} real Day 50 answers: judge (few-shot) FAIL rate {p_fail:.3f}; gold FAIL rate {1 - GF.overall[orig].mean():.3f}; "
          f"rules FAIL rate {1 - RP.overall[orig].mean():.3f}")
    print("  random sample to estimate a FAIL rate near that value (95%): " + ", ".join(f"+/-{m['margin']:.2f} -> n = {m['n']}" for m in mon) +
          " (independent of total volume once volume is large); stratify by question type or source so small groups are not missed\n")
    card.update({"sampling": SM.to_dict("records"), "monitor": mon, "p_fail_orig": p_fail,
                 "orig_rates": {"gold": float(1 - GF.overall[orig].mean()), "rules": float(1 - RP.overall[orig].mean()), "few": p_fail,
                                "zero": float(1 - res_j["zero-shot"]["pred"].overall[orig].mean())}})

    # 12. disagreements
    print("== 12. Disagreements: few-shot judge vs labels ==")
    dis = []
    for i, it in enumerate(items):
        for d in DIMS:
            if bool(GF[d][i]) != bool(fs[d][i]):
                dis.append({"item_id": it["item_id"], "qid": it["qid"], "variant": it["variant"], "criterion": d,
                            "label": "PASS" if GF[d][i] else "FAIL", "judge": "PASS" if fs[d][i] else "FAIL",
                            "rules": "PASS" if RP[d][i] else "FAIL", "query": it["query"], "answer": it["answer"].render()})
    DIS = pd.DataFrame(dis)
    DIS.to_csv("judge_disagreements.csv", index=False)
    tab = DIS.groupby(["criterion", "variant", "label", "judge"]).size().reset_index(name="n").sort_values("n", ascending=False)
    print(tab.head(10).to_string(index=False))
    rescued = int(((DIS.rules == DIS.label) if len(DIS) else pd.Series([], dtype=bool)).sum())
    print(f"  {len(DIS)} criterion-level disagreements; the rules got {rescued} of them right (a cascade or a second check can catch those)\n")
    card["disagreements"] = tab.head(10).to_dict("records")
    card["n_disagreements"], card["dis_rules_right"] = len(DIS), rescued
    card["dis_examples"] = DIS.drop_duplicates("variant").head(6).to_dict("records")

    # 13. card + thresholds
    print("== 13. Judge card and regression floors ==")
    f2 = lambda x: math.floor(x * 100) / 100
    c2 = lambda x: math.ceil(x * 100) / 100

    def jm(mode):
        r, c = res_j[mode], cost[mode]
        return JudgeMetrics(n_items=len(items), kappa_faithful=r["kappa"]["faithful"], kappa_citation=r["kappa"]["citation"],
                            kappa_relevant=r["kappa"]["relevant"], kappa_overall=r["kappa"]["overall"], accuracy_overall=r["acc"],
                            first_position_win=r["pair"]["first_position_win"], swap_consistency=r["pair"]["swap_consistency"],
                            verbosity_false_pass=r["verb"]["false_pass_off_topic_padded"], own_style_win=r["pair"]["own_style_win"],
                            prompt_tokens_mean=c["prompt_tokens"], usd_per_1k_answers=c["usd_per_1k"])

    def th(name, k, pos=1.0, verb=1.0, fc=0):
        return JudgeThresholds(config=name, judge="mock" if "judge" in name else "rules", min_kappa_faithful=f2(k["faithful"] - MARGIN),
                               min_kappa_citation=f2(k["citation"] - MARGIN), min_kappa_relevant=f2(k["relevant"] - MARGIN),
                               min_kappa_overall=f2(k["overall"] - MARGIN), max_first_position_win=pos, max_verbosity_false_pass=verb, max_failed_closed=fc)

    RO = as_pred(RU.assign(faithful=RU.faithful) if nli is None else pd.DataFrame([J.rule_checks(it["query"], it["ctx"], it["answer"], None) for it in items]).assign(
        citation_ok=lambda x: x.citation, relevant=lambda x: x.rel_score >= rel_t))
    rk_overlap = kappas(GF, RO)
    thr = [th("judge-few-shot", res_j["few-shot"]["kappa"], c2(res_j["few-shot"]["pair"]["first_position_win"] + MARGIN),
              c2(res_j["few-shot"]["verb"]["false_pass_off_topic_padded"] + MARGIN), res_j["few-shot"]["stats"]["failed_closed"]),
           th("judge-zero-shot", res_j["zero-shot"]["kappa"], c2(res_j["zero-shot"]["pair"]["first_position_win"] + MARGIN),
              c2(res_j["zero-shot"]["verb"]["false_pass_off_topic_padded"] + MARGIN), res_j["zero-shot"]["stats"]["failed_closed"]),
           th("rules-overlap", rk_overlap)]
    jc = JudgeCard(created=date.today(), purpose="Judge faithfulness, citation correctness and relevance of grounded answers over SIMULATED discharge summaries (learning project)",
                   judge="MOCK judge (deterministic, planted biases)" if a.judge == "mock" else llm_client.MODEL,
                   labels="2 simulated annotators (3% and 5% misreads) + adjudication; variants built with known truth",
                   data=f"{len(items)} answers ({vc['original']} Day 50 answers + {len(items) - vc['original']} variants), {len(notes)} simulated notes",
                   rubric=["faithfulness 1-5: every claim stated in the context", "citation 1-5: each cited chunk supports its sentence",
                           "relevance 1-5: answers the question; length does not matter", "PASS = score >= 4"],
                   metrics_zero_shot=jm("zero-shot"), metrics_few_shot=jm("few-shot"), rules_kappa=rk, human_kappa=hk, thresholds=thr,
                   known_biases=[f"{m}: first-position win {bias[m]['first_position_win']:.2f}, off-topic padded false pass {bias[m]['false_pass_off_topic_padded']:.2f}, "
                                 f"own-style win {bias[m]['own_style_win']:.2f}" for m in bias],
                   caveats=["The judge is a MOCK: text rules with biases planted at known strengths. A real judge has different, unknown ones: measure them the same way.",
                            "Labels are simulated from how each variant was built (plus annotator noise), so they are cleaner than real human labels.",
                            "Variants are synthetic edits; real generator errors are subtler (merged facts, partial answers).",
                            "Cut-offs and the relevance threshold were picked on odd qids; floors use all items (no separate held-out set).",
                            "Tokens are estimates (4 characters per token); real judge latency was not measured."],
                   not_run=["real LLM judge (no key on the lesson box)", "Snowflake Cortex AI_COMPLETE judge (no connection on the lesson box)"])
    json.dump(json.loads(jc.model_dump_json()), open("judge_card.json", "w"), indent=1)
    print("  judge_card.json validated and written")
    for t in thr:
        print(f"  floors {t.config}: kappa faithful >= {t.min_kappa_faithful}, citation >= {t.min_kappa_citation}, relevant >= {t.min_kappa_relevant}, "
              f"overall >= {t.min_kappa_overall}, first-position win <= {t.max_first_position_win}, verbosity false pass <= {t.max_verbosity_false_pass}, failed closed <= {t.max_failed_closed}")
    if a.freeze_thresholds:
        json.dump({"frozen": str(date.today()), "rel_threshold": rel_t, "thresholds": [json.loads(t.model_dump_json()) for t in thr]}, open("judge_thresholds.json", "w"), indent=1)
        print("  judge_thresholds.json frozen from this run")
    card["rules_overlap_kappa"] = rk_overlap
    card["thresholds"] = [json.loads(t.model_dump_json()) for t in thr]
    card["judges"] = {m: {"kappa": r["kappa"], "cm": r["cm"], "acc": r["acc"], "stats": r["stats"], "pair": r["pair"], "verb": r["verb"], "jk_rules": r["jk_rules"]} for m, r in res_j.items()}
    out = pd.DataFrame({"item_id": [it["item_id"] for it in items], "qid": [it["qid"] for it in items], "variant": [it["variant"] for it in items],
                        "query": [it["query"] for it in items], "answer": [it["answer"].render() for it in items],
                        **{f"gold_{d}": GF[d] for d in GF.columns}, **{f"rules_{d}": RP[d] for d in RP.columns},
                        **{f"zero_{c}": res_j["zero-shot"]["df"][c] for c in ("faithfulness", "citation", "relevance")},
                        **{f"few_{c}": res_j["few-shot"]["df"][c] for c in ("faithfulness", "citation", "relevance")}})
    out.to_csv("results_judged.csv", index=False)
    pd.concat([r["pairs_df"].assign(judge=m) for m, r in res_j.items()]).drop(columns="first_wins").to_csv("results_pairwise.csv", index=False)
    json.dump(card, open("eval_card.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("  written: eval_card.json, eval_items.jsonl, eval_chunks.json, judge_disagreements.csv, results_judged.csv, results_pairwise.csv")


if __name__ == "__main__":
    main()
