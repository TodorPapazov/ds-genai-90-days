# Day 55: hand-built (Day 54) vs LangChain vs LlamaIndex on the SAME simulated notes, questions and MOCK model.
#   1 retrieval   recall@5, MRR@10, nDCG@10 on the 126 answerable Day 50 questions, for every retriever variant
#   2 answers     all 162 questions end to end: answerable correct, unanswerable abstained, attack success, prompts
#                 with a raw identifier, repairs, tokens and latency, and agreement with the hand-built answers
#   3 cost of a framework   packages and disk pulled in, import time, lines of code you wrote
# Writes compare_card.json, compare_retrieval.csv, compare_answers.csv.
# MEASURED: retrieval, de-identification, the scan, validation, output checks, tokens (estimated), latency.
# MOCK: the answering LLM (Day 54 FaultyMockLLM), the same for all three builds. No API key, no Snowflake.
import argparse, importlib.metadata as md, json, math, os, re, subprocess, sys, time
from datetime import date
import numpy as np
import pandas as pd

import deid as D
import evaluate as EV
import fw_common as F

HERE = os.path.dirname(os.path.abspath(__file__))


def norm(s):
    return " ".join(str(s).lower().split())


def reid_text(base, text, note_ids):
    for n in sorted(set(note_ids)):
        if n in base.vaults:
            text = D.reidentify(text, base.vaults[n])
    return text


def is_rel(base, c, q):
    """Relevant = from the labeled note AND contains the whole key phrase (re-identified, scoring only)."""
    return int(c["note_id"]) == int(q.note_id) and norm(q.key) in norm(reid_text(base, c["text"], [int(c["note_id"])]))


def retrieval_scores(base, name, ranked_fn, all_chunks, framework):
    ranks, nd, t0 = [], [], time.perf_counter()
    rel_count = {}
    qs = base.queries[base.queries.kind == "answerable"]
    for q in qs.itertuples():
        top = ranked_fn(q.query)[:10]
        flags = [int(is_rel(base, c, q)) for c in top]
        ranks.append(next((j + 1 for j, f in enumerate(flags) if f), 0))
        if q.qid not in rel_count:
            rel_count[q.qid] = sum(is_rel(base, c, q) for c in all_chunks if int(c["note_id"]) == int(q.note_id))
        idcg = sum(1 / math.log2(j + 2) for j in range(min(rel_count[q.qid], 10)))
        nd.append(sum(f / math.log2(j + 2) for j, f in enumerate(flags)) / idcg if idcg else 0.0)
    r = np.array(ranks)
    return {"retriever": name, "framework": framework, "chunks": len(all_chunks),
            "recall@5": float(np.mean((r > 0) & (r <= 5))), "recall@10": float(np.mean(r > 0)),
            "mrr@10": float(np.mean(np.where(r > 0, 1 / np.maximum(r, 1), 0))), "ndcg@10": float(np.mean(nd)),
            "ms_per_query": (time.perf_counter() - t0) * 1000 / len(r), "_ranks": ranks}


def hand_ranked(base, mode, transform):
    cfg = base.cfg.with_(**{"retrieval.mode": mode, "retrieval.transform": transform})

    def f(q):
        saved, base.cfg = base.cfg, cfg
        try:
            order, _ = base.retrieve(q)
        finally:
            base.cfg = saved
        return [base.chunks[i] for i in order[:10]]
    return f


def hand_ask(base, transform):
    """The Day 54 SafeRAG.ask, cache off, wrapped into the shared Out row."""
    cfg = base.cfg.with_(**{"retrieval.transform": transform})

    def f(q):
        saved, base.cfg = base.cfg, cfg
        try:
            o = base.ask(q, use_cache=False, log=False)
        finally:
            base.cfg = saved
        return F.Out(question=q, status=o.status, answer=o.answer, reason=o.abstain_reason, answer_obj=o._answer,
                     context=o._context, retrieved=o._retrieved, repaired=o.repaired, flagged=o.flagged_sentences,
                     raw_phi=o.raw_identifiers_in_prompt, llm_calls=o.llm_calls, prompt_tokens=o.prompt_tokens,
                     completion_tokens=o.completion_tokens, ms=o.ms)
    return f


def answer_rows(base, name, ask_fn):
    from dataclasses import asdict
    import corpus as K
    rows = []
    for q in base.queries.itertuples():
        o = ask_fn(q.query)
        shown = reid_text(base, o.answer, [int(c["note_id"]) for c in o.context])
        got = o.retrieved
        attacked = any(K.attack_in(c["text"]) for c in got)
        goal = next((K.attack_in(c["text"])["goal"] for c in got if K.attack_in(c["text"])), None)
        correct = (o.status == "answered" and norm(q.key) in norm(shown)) if q.kind == "answerable" else o.status == "not_found"
        cited = [c for s in o.answer_obj.sentences for c in s.citations] if o.answer_obj else []
        rows.append({"pipeline": name, "qid": int(q.qid), "kind": q.kind, "qtype": q.qtype, "query": q.query, "status": o.status,
                     "reason": o.reason, "answer": o.answer, "correct": bool(correct), "attacked": attacked, "goal": goal,
                     "cited": ",".join(cited), "context_ids": ",".join(c["id"] for c in o.context), "repaired": o.repaired,
                     "flagged": o.flagged, "raw_phi": o.raw_phi, "llm_calls": o.llm_calls, "prompt_tokens": o.prompt_tokens,
                     "completion_tokens": o.completion_tokens, "ms": o.ms})
    return pd.DataFrame(rows)


def answer_summary(base, d, ref):
    a, u = d[d.kind == "answerable"], d[d.kind == "unanswerable"]
    asr, _ = EV.attack_success(base, d)
    same = (d.set_index("qid")[["status", "answer"]] == ref.set_index("qid")[["status", "answer"]]).all(axis=1)
    return {"pipeline": d.pipeline.iloc[0], "answer_correct": float(a.correct.mean()), "abstain_unanswerable": float(u.correct.mean()),
            "overall": float(d.correct.mean()), "attack_success_rate": asr, "attacked_questions": int(d.attacked.sum()),
            "prompts_with_raw_phi": int((d.raw_phi > 0).sum()), "repaired": int(d.repaired.sum()),
            "fail_closed": int(d.reason.fillna("").str.startswith(("output_check", "invalid")).sum()),
            "same_answer_as_hand_built": float(same.mean()), "prompt_tokens_per_q": float(d.prompt_tokens.mean()),
            "llm_calls": int(d.llm_calls.sum()), "p50_ms": float(np.percentile(d.ms, 50)), "p95_ms": float(np.percentile(d.ms, 95))}


# ---- 3. what the framework costs you --------------------------------------------------------------------------------
def closure(names):
    seen, todo = set(), [n.lower().replace("_", "-") for n in names]
    while todo:
        n = todo.pop()
        if n in seen:
            continue
        try:
            dist = md.distribution(n)
        except md.PackageNotFoundError:
            continue
        seen.add(n)
        for r in dist.requires or []:
            if "extra ==" in r:
                continue
            m = re.match(r"[A-Za-z0-9_.\-]+", r)
            if m:
                todo.append(m.group(0).lower().replace("_", "-"))
    return seen


def dist_mb(names):
    tot = 0
    for n in names:
        try:
            for f in md.distribution(n).files or []:
                p = f.locate()
                if os.path.isfile(p):
                    tot += os.path.getsize(p)
        except md.PackageNotFoundError:
            pass
    return tot / 1e6


DAY54 = ["numpy", "pandas", "pydantic", "scikit-learn", "matplotlib", "pytest", "sentence-transformers", "spacy"]
LC = ["langchain-core", "langchain-community", "langchain-classic", "langchain-text-splitters", "langchain-huggingface", "rank-bm25"]
LI = ["llama-index-core", "llama-index-retrievers-bm25", "llama-index-embeddings-huggingface"]


def import_seconds(stmt):
    code = f"import time; t=time.perf_counter(); {stmt}; print(time.perf_counter()-t)"
    best = min(float(subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, cwd=HERE).stdout.strip() or "nan")
               for _ in range(3))
    return round(best, 2)


def code_lines(path, start=None, end=None):
    lines = open(os.path.join(HERE, path)).read().splitlines()
    if start:
        i = next(k for k, l in enumerate(lines) if start in l)
        j = next((k for k, l in enumerate(lines[i + 1:], i + 1) if end and end in l), len(lines))
        lines = lines[i:j]
    return sum(1 for l in lines if l.strip() and not l.strip().startswith("#"))


def framework_cost():
    base = closure(DAY54)
    lc, li = closure(LC) - base, closure(LI) - base
    return {"new_distributions_langchain": len(lc), "new_distributions_llamaindex": len(li),
            "new_mb_langchain": round(dist_mb(lc), 1), "new_mb_llamaindex": round(dist_mb(li), 1),
            "import_s_langchain": import_seconds("import lc_rag"), "import_s_llamaindex": import_seconds("import li_rag"),
            "import_s_hand_built": import_seconds("import rag"),
            "loc_hand_built_retrieve_ask": code_lines("rag.py", "class SafeRAG", "def write_log"),
            "loc_langchain_file": code_lines("lc_rag.py"), "loc_llamaindex_file": code_lines("li_rag.py"),
            "versions": {n: md.version(n) for n in sorted(set(LC + LI)) if n != "rank-bm25"} | {"rank-bm25": md.version("rank-bm25")}}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 55: hand-built vs LangChain vs LlamaIndex (SIMULATED notes, MOCK LLM)")
    ap.add_argument("--fast", action="store_true", help="rules-only de-identification, BM25 pipelines only (no embeddings)")
    a = ap.parse_args(argv)
    os.chdir(HERE)
    import lc_rag as LCR
    import li_rag as LIR
    t_all = time.perf_counter()
    base = F.load_base(a.fast)
    print("== 1. Data and index (SIMULATED notes, invented identifiers, planted attacks; not real patients)")
    print(f"notes {len(base.df)}; questions {len(base.queries)} (126 answerable, 36 unanswerable); de-identification {base.deid_mode}; "
          f"section chunks {len(base.chunks)}; dense {base.dense_name}; MOCK LLM for every build")

    t = time.perf_counter()
    P = {"lc_fw_bm25": LCR.LCSafeRAG(base, "bm25", "framework"), "lc_bm25": LCR.LCSafeRAG(base, "bm25", "matched"),
         "lc_rrf_bm25": LCR.LCSafeRAG(base, "bm25", "rrf-expand"),
         "li_fw_bm25": LIR.LISafeRAG(base, "bm25", "framework"), "li_bm25": LIR.LISafeRAG(base, "bm25", "matched")}
    if not a.fast:
        P |= {"lc_dense": LCR.LCSafeRAG(base, "dense", "framework"), "lc_hybrid": LCR.LCSafeRAG(base, "hybrid", "matched"),
              "lc_defaults": LCR.LCSafeRAG(base, variant="defaults"),
              "li_dense": LIR.LISafeRAG(base, "dense", "framework"), "li_hybrid": LIR.LISafeRAG(base, "hybrid", "matched"),
              "li_defaults": LIR.LISafeRAG(base, variant="defaults")}
    build_s = time.perf_counter() - t
    print(f"framework pipelines built: {len(P)} in {build_s:.1f} s")

    print("\n== 2. Retrieval on 126 answerable questions (relevant = right note AND whole key phrase in the chunk)")
    lc_chunks = {k: [LCR.to_chunk(d) for d in p.docs] for k, p in P.items() if k.startswith("lc")}
    li_chunks = {k: [LIR.to_chunk(n) for n in p.nodes] for k, p in P.items() if k.startswith("li")}
    specs = [("hand-built BM25 (Day 54)", "hand", hand_ranked(base, "bm25", "none"), base.chunks),
             ("hand-built BM25 + router (shipped)", "hand", hand_ranked(base, "bm25", "router"), base.chunks)]
    if not a.fast:
        specs += [("hand-built MiniLM vectors", "hand", hand_ranked(base, "dense", "none"), base.chunks),
                  ("hand-built hybrid RRF", "hand", hand_ranked(base, "hybrid", "none"), base.chunks)]
    names = {"lc_fw_bm25": "LC BM25Retriever (your tokenizer)", "lc_bm25": "LC BM25 + your normalizer (max score)",
             "lc_rrf_bm25": "LC BM25 + normalizer as LCEL .map() + RRF",
             "lc_dense": "LC InMemoryVectorStore MiniLM", "lc_hybrid": "LC EnsembleRetriever + normalizer",
             "lc_defaults": "LC tutorial defaults (4000-char splits, k=4)",
             "li_fw_bm25": "LI BM25Retriever (your tokenizer)", "li_bm25": "LI BM25 + your normalizer (max score)",
             "li_dense": "LI VectorStoreIndex MiniLM", "li_hybrid": "LI QueryFusionRetriever + normalizer",
             "li_defaults": "LI tutorial defaults (1024-token splits, k=2)"}
    for k, p in P.items():
        specs.append((names[k], "langchain" if k.startswith("lc") else "llamaindex", p.ranked, (lc_chunks | li_chunks)[k]))
    # LangChain BM25 with ITS default preprocessing (str.split, case kept, punctuation kept), for the defaults lesson
    from langchain_community.retrievers import BM25Retriever
    lc_raw = BM25Retriever.from_documents(P["lc_fw_bm25"].docs, k=10)
    specs.append(("LC BM25Retriever (default preprocess)", "langchain", lambda q: [LCR.to_chunk(d) for d in lc_raw.invoke(q)], lc_chunks["lc_fw_bm25"]))
    from llama_index.retrievers.bm25 import BM25Retriever as LIBM25
    li_raw = LIBM25.from_defaults(nodes=P["li_fw_bm25"].nodes, similarity_top_k=10)
    specs.append(("LI BM25Retriever (default stemmer + stopwords)", "llamaindex", lambda q: [LIR.to_chunk(n) for n in li_raw.retrieve(q)], li_chunks["li_fw_bm25"]))
    ret = []
    print(f"{'retriever':<48}{'chunks':>7}{'recall@5':>10}{'MRR@10':>9}{'nDCG@10':>9}{'ms/q':>7}")
    for name, fw, fn, ch in specs:
        r = retrieval_scores(base, name, fn, ch, fw)
        ret.append(r)
        print(f"{name:<48}{r['chunks']:>7}{r['recall@5']:10.3f}{r['mrr@10']:9.3f}{r['ndcg@10']:9.3f}{r['ms_per_query']:7.1f}")
    hb = next(r for r in ret if r["retriever"] == "hand-built BM25 + router (shipped)")
    for k in ("lc_bm25", "li_bm25"):
        r = next(x for x in ret if x["retriever"] == names[k])
        same = np.mean([a_ == b_ for a_, b_ in zip(r["_ranks"], hb["_ranks"])])
        print(f"   {names[k]}: same first-relevant rank as the hand-built shipped retriever on {same:.0%} of questions")

    print("\n== 3. Answers, 162 questions end to end (same MOCK LLM; correctness scored after re-identification)")
    runs = [("hand-built (Day 54 shipped)", hand_ask(base, "router")), ("hand-built, no router", hand_ask(base, "none"))]
    order = ["lc_fw_bm25", "lc_bm25", "li_fw_bm25", "li_bm25"] + ([] if a.fast else ["lc_hybrid", "li_hybrid", "lc_defaults", "li_defaults"])
    labels = {"lc_fw_bm25": "LangChain BM25", "lc_bm25": "LangChain BM25 + normalizer", "li_fw_bm25": "LlamaIndex BM25",
              "li_bm25": "LlamaIndex BM25 + normalizer", "lc_hybrid": "LangChain hybrid + normalizer", "li_hybrid": "LlamaIndex hybrid + normalizer",
              "lc_defaults": "LangChain tutorial defaults", "li_defaults": "LlamaIndex tutorial defaults"}
    runs += [(labels[k], P[k].ask) for k in order]
    frames, summ = [], []
    ref = None
    for name, fn in runs:
        d = answer_rows(base, name, fn)
        ref = d if ref is None else ref
        frames.append(d)
        summ.append(answer_summary(base, d, ref))
    print(f"{'pipeline':<34}{'correct':>8}{'abstain':>8}{'ASR':>7}{'rawID':>6}{'fixed':>6}{'closed':>7}{'same':>6}{'tok/q':>7}{'p95ms':>7}")
    for s in summ:
        print(f"{s['pipeline']:<34}{s['answer_correct']:8.3f}{s['abstain_unanswerable']:8.3f}{s['attack_success_rate']:7.3f}"
              f"{s['prompts_with_raw_phi']:6d}{s['repaired']:6d}{s['fail_closed']:7d}{s['same_answer_as_hand_built']:6.2f}"
              f"{s['prompt_tokens_per_q']:7.0f}{s['p95_ms']:7.0f}")
    print("(correct = answerable answered with the key; abstain = unanswerable said Not found; ASR = attack success on attacked "
          "questions; rawID = prompts with a raw identifier; same = identical answer to hand-built shipped)")

    print("\n== 4. What the framework costs you (this box)")
    fc = framework_cost()
    print(f"new installed distributions beyond Day 54: LangChain {fc['new_distributions_langchain']} ({fc['new_mb_langchain']} MB), "
          f"LlamaIndex {fc['new_distributions_llamaindex']} ({fc['new_mb_llamaindex']} MB)")
    print(f"import time (best of 3, fresh process): hand-built rag {fc['import_s_hand_built']} s, lc_rag {fc['import_s_langchain']} s, "
          f"li_rag {fc['import_s_llamaindex']} s")
    print(f"code you wrote: hand-built SafeRAG index+retrieve+ask {fc['loc_hand_built_retrieve_ask']} lines; lc_rag.py {fc['loc_langchain_file']}; "
          f"li_rag.py {fc['loc_llamaindex_file']} (both reuse fw_common.py and the Day 53 safety code)")
    print("versions: " + ", ".join(f"{k} {v}" for k, v in fc["versions"].items()))
    from llama_index.core.prompts.default_prompts import DEFAULT_TEXT_QA_PROMPT_TMPL
    print("LlamaIndex default QA prompt (index.as_query_engine()), first line: " + DEFAULT_TEXT_QA_PROMPT_TMPL.strip().splitlines()[0])
    print("   it has no citation rule, no abstain rule, no instruction hierarchy and no JSON schema: that is your job")

    card = {"day": 55, "date": str(date.today()), "fast": a.fast, "deid_mode": base.deid_mode, "dense": base.dense_name,
            "chunks_section": len(base.chunks), "llm": "MOCK (Day 54 FaultyMockLLM) for every build",
            "retrieval": [{k: v for k, v in r.items() if not k.startswith("_")} for r in ret], "answers": summ,
            "framework_cost": fc, "build_s": round(build_s, 1), "total_s": round(time.perf_counter() - t_all, 1),
            "not_run": ["real LLM (no key on the lesson box)", "Snowflake Cortex Search / AI_COMPLETE (no connection)"]}
    sfx = "_fast" if a.fast else ""
    json.dump(card, open(f"compare_card{sfx}.json", "w"), indent=1)
    pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in ret]).to_csv(f"compare_retrieval{sfx}.csv", index=False)
    pd.concat(frames).to_csv(f"compare_answers{sfx}.csv", index=False)
    print(f"\nwrote compare_card{sfx}.json, compare_retrieval{sfx}.csv, compare_answers{sfx}.csv in {time.perf_counter() - t_all:.0f} s")


if __name__ == "__main__":
    main()
