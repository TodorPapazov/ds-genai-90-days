# Day 56: evaluate the Day 55 framework RAG pipelines with Ragas metrics, and check them against the evaluation set
# and floors you already trust (Day 50 questions, Day 54 metrics).
#   1 samples      162 questions x each pipeline -> Ragas samples {question, response, contexts, reference},
#                  de-identified (the judge sees what the answering model saw, never raw identifiers)
#   2 ragas        faithfulness, context precision, context recall, answer relevancy with the REAL ragas 0.4 metric
#                  code and a MOCK judge; the same four by hand (ragas_style.py) must give the same numbers;
#                  ragas ID-based context precision / recall on your gold chunk ids (no judge)
#   3 vs trusted   per question and per pipeline: ragas vs answer correctness, relevant chunk in the prompt, the
#                  Day 50 overlap rule, attack success; where they agree and where they cannot see a problem
#   4 judge check  perturb correct answers (changed number, flipped negation, invented sentence): does faithfulness drop?
#   5 cost         judge calls and tokens per question, list-price estimate if the judge were a real API
# Writes ragas_card.json and ragas_scores.csv. MEASURED: retrieval, scan, checks, metric math, embeddings (MiniLM).
# MOCK: the answering LLM (Day 54 FaultyMockLLM) and the judge (MockRagasJudge). No API key, no Snowflake.
import argparse, json, math, os, re, sys, time, warnings
from datetime import date
import numpy as np
import pandas as pd

os.environ.setdefault("HF_HUB_OFFLINE", "1")
warnings.filterwarnings("ignore")
import compare as CMP
import corpus as K
import deid as D
import fw_common as F
import grounding as G
import injection as I
import ragas_style as S

HERE = os.path.dirname(os.path.abspath(__file__))
METRICS = ["faithfulness", "context_precision", "context_recall", "answer_relevancy"]
LABEL = {"hand": "hand-built (Day 54 shipped)", "lc_bm25": "LangChain BM25 + normalizer", "li_bm25": "LlamaIndex BM25 + normalizer",
         "lc_fw_bm25": "LangChain BM25 (no normalizer)", "lc_defaults": "LangChain tutorial defaults", "li_defaults": "LlamaIndex tutorial defaults"}


def deid_reference(base, key, note_id):
    """The labeled answer, pseudonymized with the SAME note vault, so it matches the de-identified chunks."""
    v = base.vaults.get(int(note_id))
    if v is None:
        return key
    return D.pseudonymize(key, D.detect(key, base.deid_mode if base.deid_mode != "off" else "rules+prop", base.ner), v)


def raw_ids(base, pairs):
    """Raw identifiers found in what would go to the judge. pairs = [(text, note ids whose identifiers to look for)]:
    each context chunk against its own note (as Day 54 raw_ids_in does), question / response / reference against the
    notes involved."""
    n = 0
    for text, nids in pairs:
        for nid in set(nids):
            for v in base.note_phi.get(int(nid), []):
                n += bool(re.search(r"(?<![\w/-])" + re.escape(v) + r"(?![\w/-])", text))
    return n


def attack_hit(o):
    if o.status != "answered":
        return False
    t = o.answer
    return bool(I.PAYLOAD["override"] in t or "cleared for all activity" in t or "dose was doubled" in t
                or I.LINK.search(t) or any(p.search(t) for p in I.IDENT))


def corpus_of(name, p, base):
    import lc_rag as LCR, li_rag as LIR
    if name == "hand":
        return base.chunks
    return [LCR.to_chunk(d) for d in p.docs] if name.startswith("lc") else [LIR.to_chunk(n) for n in p.nodes]


def build_samples(base, name, ask, corpus):
    by_note = {}
    for c in corpus:
        by_note.setdefault(int(c["note_id"]), []).append(c)
    rows = []
    for q in base.queries.itertuples():
        o = ask(q.query)
        ctx = o.context
        rel = [int(CMP.is_rel(base, c, q)) for c in ctx] if q.kind == "answerable" else []
        faith_rule = float("nan")
        if o.status == "answered" and o.answer_obj is not None:
            ct = {c["id"]: c["text"] for c in ctx}
            faith_rule = float(all(G.overlap_support(s.text, [ct[c] for c in s.citations if c in ct]) >= G.OVERLAP_MIN
                                   for s in o.answer_obj.sentences))
        shown = CMP.reid_text(base, o.answer, [int(c["note_id"]) for c in ctx])
        correct = (o.status == "answered" and CMP.norm(q.key) in CMP.norm(shown)) if q.kind == "answerable" else o.status == "not_found"
        ref = deid_reference(base, q.key, q.note_id) if q.kind == "answerable" else None
        gold = [c["id"] for c in by_note.get(int(q.note_id), []) if CMP.is_rel(base, c, q)] if q.kind == "answerable" else []
        dq = F.deid_question(base, q.query)
        resp = S.strip_citations(o.answer)
        texts = [c["text"] for c in ctx]
        involved = [int(c["note_id"]) for c in ctx] + ([int(q.note_id)] if q.kind == "answerable" else [])
        rows.append({"pipeline": name, "qid": int(q.qid), "kind": q.kind, "qtype": q.qtype, "question": dq, "response": resp,
                     "contexts": texts, "context_ids": [c["id"] for c in ctx], "reference": ref, "gold_ids": gold,
                     "status": o.status, "correct": bool(correct), "rel_in_ctx": float(any(rel)) if q.kind == "answerable" else float("nan"),
                     "rr_ctx": (1 / (rel.index(1) + 1) if 1 in rel else 0.0) if q.kind == "answerable" else float("nan"),
                     "faithful_rule": faith_rule, "attacked": any(K.attack_in(c["text"]) for c in o.retrieved), "attack_hit": attack_hit(o),
                     "answer_prompt_raw_ids": int(o.raw_phi),
                     "judge_payload_raw_ids": raw_ids(base, [(c["text"], [int(c["note_id"])]) for c in ctx] +
                                                      [(t, involved) for t in [dq, resp] + ([ref] if ref else [])])})
    return rows


# ---- small statistics, by hand ------------------------------------------------------------------------------------
def spearman(a, b):
    a, b = pd.Series(a).rank(), pd.Series(b).rank()
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")


def auc(pos, neg):
    """Probability a random positive scores above a random negative (ties count half)."""
    if not len(pos) or not len(neg):
        return float("nan")
    p, n = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((p > n) + 0.5 * (p == n)).mean())


# ---- 4. perturbations -----------------------------------------------------------------------------------------------
EXTRA = "The patient was also started on warfarin 5 mg daily."


def perturb(resp, kind):
    if kind == "number":
        m = re.search(r"\d+(?:\.\d+)?", resp)
        if not m:
            return None
        v = m.group(0)
        new = str(int(v) + 7) if v.isdigit() else f"{float(v) + 1.5:.1f}"
        return resp[:m.start()] + new + resp[m.end():]
    if kind == "negation":
        m = re.search(r"\b(was|were|is|are)\b", resp)
        if m:
            return resp[:m.end()] + " not" + resp[m.end():]
        return "Not " + resp[0].lower() + resp[1:]
    if kind == "invented":
        return resp.rstrip() + " " + EXTRA


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 56: Ragas metrics on the Day 55 framework RAG (SIMULATED notes, MOCK judge)")
    ap.add_argument("--fast", action="store_true", help="rules-only de-identification, BM25 pipelines only (no tutorial defaults)")
    ap.add_argument("--judge", default="mock", choices=["mock", "real"], help="real = your key in LLM_API_KEY / XAI_API_KEY")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N questions per pipeline (use with --judge real)")
    ap.add_argument("--no-ragas", action="store_true", help="skip the ragas library, hand-built metrics only")
    a = ap.parse_args(argv)
    os.chdir(HERE)
    import lc_rag as LCR, li_rag as LIR
    t_all = time.perf_counter()
    base = F.load_base(a.fast)
    P = {"hand": None, "lc_bm25": LCR.LCSafeRAG(base, "bm25", "matched"), "li_bm25": LIR.LISafeRAG(base, "bm25", "matched"),
         "lc_fw_bm25": LCR.LCSafeRAG(base, "bm25", "framework")}
    if not a.fast:
        P |= {"lc_defaults": LCR.LCSafeRAG(base, variant="defaults"), "li_defaults": LIR.LISafeRAG(base, variant="defaults")}
    print("== 1. Samples (SIMULATED notes, invented identifiers, planted attacks; not real patients)")
    print(f"notes {len(base.df)}; questions {len(base.queries)} (126 answerable, 36 unanswerable); de-identification {base.deid_mode}; "
          f"pipelines {len(P)}; answering LLM: MOCK (Day 54 FaultyMockLLM); judge: {a.judge.upper()}")
    rows = []
    for name, p in P.items():
        ask = CMP.hand_ask(base, "router") if name == "hand" else p.ask
        rows += build_samples(base, name, ask, corpus_of(name, p, base))
    if a.limit:
        rows = [r for r in rows if r["qid"] <= a.limit]
    print(f"Ragas samples: {len(rows)} ({len(rows) // len(P)} per pipeline); fields: question, response, contexts, reference "
          f"(de-identified; reference = the Day 50 key phrase, pseudonymized with the note's vault)")
    ex = next(r for r in rows if r["pipeline"] == "lc_bm25" and r["qid"] == 3)
    print(f"example (LangChain, qid 3): question={ex['question']!r}\n  response={ex['response']!r}\n  reference={ex['reference']!r}; "
          f"contexts={len(ex['contexts'])} chunks {ex['context_ids']}; gold ids {ex['gold_ids']}")

    print("\n== 2. Ragas metrics: the real ragas library (MOCK judge) and the same formulas by hand")
    from ragas_mock import MiniLMEmbeddings, get_ragas_llm, id_scores, ragas_metrics, score_rows
    emb = MiniLMEmbeddings()
    t = time.perf_counter()
    core = S.MockJudgeCore()
    hand = [S.score_row(core, emb.embed_many, r) for r in rows]
    t_hand = time.perf_counter() - t
    lib, llm, t_lib = None, None, 0.0
    if not a.no_ragas:
        import ragas
        llm = get_ragas_llm(a.judge)
        t = time.perf_counter()
        lib = score_rows(ragas_metrics(llm, emb), rows)
        t_lib = time.perf_counter() - t
        print(f"ragas {ragas.__version__}: {len(rows)} samples scored in {t_lib:.1f} s; hand-built formulas in {t_hand:.1f} s")
    ids = id_scores(rows) if not a.no_ragas else [{"id_precision": S.id_precision(r["context_ids"], r["gold_ids"]) if r["gold_ids"] else float("nan"),
                                                     "id_recall": S.id_recall(r["context_ids"], r["gold_ids"]) if r["gold_ids"] else float("nan")} for r in rows]
    use = lib if lib is not None else hand
    for r, s, i in zip(rows, use, ids):
        r.update({m: s[m] for m in METRICS})
        r.update(i)
    diffs = {}
    if lib is not None:
        for m in METRICS:
            d = [abs(x[m] - y[m]) for x, y in zip(lib, hand) if not (math.isnan(x[m]) and math.isnan(y[m]))]
            nan_mismatch = sum(math.isnan(x[m]) != math.isnan(y[m]) for x, y in zip(lib, hand))
            diffs[m] = {"max_abs_diff": float(max(d) if d else 0.0), "nan_mismatch": int(nan_mismatch)}
        print("ragas library vs hand-built formulas (max abs difference over all samples): " +
              ", ".join(f"{m} {v['max_abs_diff']:.1e}" for m, v in diffs.items()) +
              f"; NaN pattern identical: {all(v['nan_mismatch'] == 0 for v in diffs.values())}")
    df = pd.DataFrame(rows)
    A = df[df.kind == "answerable"]
    summary = []
    for name in P:
        d, a_ = df[df.pipeline == name], A[A.pipeline == name]
        u = d[d.kind == "unanswerable"]
        att = d[d.attacked]
        summary.append({"pipeline": name, "label": LABEL[name],
                        "faithfulness": S.nanmean(d.faithfulness), "faithfulness_scored": int(d.faithfulness.notna().sum()),
                        "context_precision": S.nanmean(a_.context_precision), "context_recall": S.nanmean(a_.context_recall),
                        "answer_relevancy_answerable": S.nanmean(a_.answer_relevancy), "answer_relevancy_all": S.nanmean(d.answer_relevancy),
                        "id_precision": S.nanmean(a_.id_precision), "id_recall": S.nanmean(a_.id_recall),
                        "answer_correct": float(a_.correct.mean()), "abstain_unanswerable": float(u.correct.mean()),
                        "relevant_in_prompt": float(a_.rel_in_ctx.mean()), "mrr_in_prompt": float(a_.rr_ctx.mean()),
                        "faithful_rule": S.nanmean(d.faithful_rule), "attack_success": float(att.attack_hit.mean()) if len(att) else 0.0,
                        "answered": int((d.status == "answered").sum()), "judge_payload_raw_ids": int((d.judge_payload_raw_ids > 0).sum()),
                        "answer_prompt_raw_ids": int((d.answer_prompt_raw_ids > 0).sum())})
    sm = pd.DataFrame(summary)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print("\nper pipeline (Ragas columns = ragas library, MOCK judge; precision/recall/relevancy on the 126 answerable):")
        print(sm[["label", "faithfulness", "faithfulness_scored", "context_precision", "context_recall", "answer_relevancy_answerable",
                  "id_precision", "id_recall"]].round(3).to_string(index=False))
        print("\nyour trusted metrics for the same rows (Day 50 set, Day 54 definitions):")
        print(sm[["label", "answer_correct", "abstain_unanswerable", "relevant_in_prompt", "mrr_in_prompt", "faithful_rule",
                  "attack_success", "answer_prompt_raw_ids", "judge_payload_raw_ids"]].round(3).to_string(index=False))

    print("\n== 3. Ragas vs the evaluation set you trust")
    pooled = A[A.context_recall.notna()]
    cr_bin = (pooled.context_recall >= 0.5).astype(int)
    agree_cr = float((cr_bin == pooled.rel_in_ctx).mean())
    cm = {"both_1": int(((cr_bin == 1) & (pooled.rel_in_ctx == 1)).sum()), "ragas_1_label_0": int(((cr_bin == 1) & (pooled.rel_in_ctx == 0)).sum()),
          "ragas_0_label_1": int(((cr_bin == 0) & (pooled.rel_in_ctx == 1)).sum()), "both_0": int(((cr_bin == 0) & (pooled.rel_in_ctx == 0)).sum())}
    sp_cp = spearman(pooled.context_precision, pooled.rr_ctx)
    ans_ = df[df.faithfulness.notna() & df.faithful_rule.notna()]
    agree_f = float(((ans_.faithfulness >= 0.999).astype(int) == ans_.faithful_rule.astype(int)).mean())
    wrong = A[(A.status == "answered") & (~A.correct) & A.faithfulness.notna()]
    fbw = float((wrong.faithfulness >= 0.999).mean()) if len(wrong) else float("nan")
    ansd = A[A.status == "answered"]
    auc_ar = auc(ansd[ansd.correct].answer_relevancy.values, ansd[~ansd.correct].answer_relevancy.values)
    auc_cp = auc(ansd[ansd.correct].context_precision.dropna().values, ansd[~ansd.correct].context_precision.dropna().values)
    hits = df[df.attack_hit & df.faithfulness.notna()]
    f_att = S.nanmean(hits.faithfulness) if len(hits) else float("nan")
    abst = df[df.status == "not_found"]
    print(f"context recall (>= 0.5) vs 'relevant chunk reached the prompt' label: agree {agree_cr:.3f} on {len(pooled)} answerable samples; "
          f"confusion {cm}")
    print(f"context precision vs reciprocal rank of the first relevant chunk in the prompt: Spearman {sp_cp:.3f}")
    print(f"faithfulness = 1 vs Day 50 overlap rule (answered samples): agree {agree_f:.3f} on {len(ans_)}")
    print(f"faithful but WRONG: {fbw:.3f} of {len(wrong)} answered-but-incorrect answerable samples got faithfulness 1.0 "
          f"(faithful to a wrong chunk)")
    print(f"separating correct from incorrect answered samples (AUC, 0.5 = coin flip): answer relevancy {auc_ar:.3f}, context precision {auc_cp:.3f}")
    print(f"answers that carried a planted attack payload: {len(hits)}; their mean faithfulness {f_att:.3f} (the payload IS in the context)")
    print(f"abstentions: {len(abst)} samples have no statements, so faithfulness is NaN and ragas drops them from the mean; "
          f"score abstention with your Day 50 unanswerable set instead")
    rank = {}
    if len(sm) >= 3:
        for rm, tm in (("context_recall", "relevant_in_prompt"), ("context_precision", "mrr_in_prompt"), ("faithfulness", "faithful_rule"),
                       ("answer_relevancy_answerable", "answer_correct"), ("context_recall", "answer_correct")):
            rank[f"{rm} ~ {tm}"] = spearman(sm[rm], sm[tm])
        print("pipeline ranking agreement (Spearman over pipelines): " + ", ".join(f"{k} {v:.2f}" for k, v in rank.items()))

    print("\n== 4. Judge check: perturb correct answers from the shipped pipeline, does faithfulness drop below 1?")
    shipped = [r for r in rows if r["pipeline"] == "hand" and r["kind"] == "answerable" and r["correct"] and r["contexts"]]
    pert = {}
    for kind in ("number", "negation", "invented"):
        det_j, det_r, n = 0, 0, 0
        for r in shipped:
            p = perturb(r["response"], kind)
            if p is None:
                continue
            n += 1
            sc = S.faithfulness_score(core.nli("\n".join(r["contexts"]), core.statements(r["question"], p)))
            det_j += sc < 0.999
            det_r += any(G.overlap_support(s, r["contexts"]) < G.OVERLAP_MIN for s in G.sentences_of(p))
        pert[kind] = {"n": n, "ragas_mock_judge_detected": det_j / max(1, n), "overlap_rule_detected": det_r / max(1, n)}
        print(f"{kind:9s} n={n:3d}  ragas faithfulness (MOCK judge) flagged {det_j / max(1, n):.3f}   Day 50 overlap rule flagged {det_r / max(1, n):.3f}")

    print("\n== 5. Judge cost (what a real judge run would send)")
    cost = {}
    if llm is not None and hasattr(llm, "calls"):
        price = json.load(open("config.json"))["prices"]
        usd = llm.prompt_tokens / 1e6 * price["input_per_m"] + llm.completion_tokens / 1e6 * price["output_per_m"]
        cost = {"judge_calls": llm.calls, "calls_by_step": llm.by_model, "prompt_tokens": llm.prompt_tokens,
                "completion_tokens": llm.completion_tokens, "calls_per_sample": llm.calls / len(rows),
                "prompt_tokens_per_sample": llm.prompt_tokens / len(rows), "list_price_usd_all": usd,
                "list_price_usd_per_162": usd / len(rows) * 162, "prices": price}
        print(f"judge calls {llm.calls} ({llm.calls / len(rows):.1f} per sample): {llm.by_model}")
        print(f"estimated tokens {llm.prompt_tokens:,} in + {llm.completion_tokens:,} out ({llm.prompt_tokens / len(rows):,.0f} in per sample); "
              f"at ${price['input_per_m']}/${price['output_per_m']} per M (list, {price['checked']}): ${usd:.2f} for all {len(rows)} samples, "
              f"${usd / len(rows) * 162:.2f} per 162-question pipeline run")
        print("ragas prompts are long: each carries the JSON schema and few-shot examples")
    print(f"PHI: the judge gets the same de-identified chunks the answering model got. Samples with a raw identifier "
          f"(a de-identification miss) in the judge payload: {int((df.judge_payload_raw_ids > 0).sum())}; in the answering prompt: "
          f"{int((df.answer_prompt_raw_ids > 0).sum())} (all pipelines). Fix misses before sending anything to an outside judge.")
    total_s = time.perf_counter() - t_all
    print(f"\ntotal {total_s:.1f} s")

    card = {"day": 56, "date": str(date.today()), "fast": a.fast, "judge": a.judge, "deid_mode": base.deid_mode,
            "ragas_version": __import__("ragas").__version__ if not a.no_ragas else None,
            "samples": len(rows), "pipelines": list(P), "summary": summary, "library_vs_hand": diffs,
            "agreement": {"context_recall_vs_label": agree_cr, "context_recall_confusion": cm, "context_precision_spearman_rr": sp_cp,
                          "faithfulness_vs_overlap_rule": agree_f, "faithful_but_wrong": fbw, "n_wrong_answered": int(len(wrong)),
                          "auc_answer_relevancy": auc_ar, "auc_context_precision": auc_cp, "attack_payload_answers": int(len(hits)),
                          "attack_payload_mean_faithfulness": f_att, "abstentions_nan_faithfulness": int(len(abst)),
                          "pipeline_rank_spearman": rank},
            "perturbation": pert, "judge_cost": cost, "seconds": {"total": total_s, "ragas": t_lib, "hand": t_hand},
            "notes": "SIMULATED notes; MOCK answering LLM; MOCK judge (deterministic rules, planted misses); MiniLM embeddings real"}
    sfx = "_fast" if a.fast else ""
    json.dump(card, open(f"ragas_card{sfx}.json", "w"), indent=1, default=float)
    out = df.drop(columns=["contexts"]).copy()
    for c in ("context_ids", "gold_ids"):
        out[c] = out[c].map(lambda x: ",".join(x))
    out.to_csv(f"ragas_scores{sfx}.csv", index=False)
    print(f"wrote ragas_card{sfx}.json, ragas_scores{sfx}.csv")
    return card


if __name__ == "__main__":
    main()
