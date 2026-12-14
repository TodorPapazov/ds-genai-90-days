# Day 56: one question through the four Ragas metrics, step by step, so you can see every judge verdict.
#   python explain.py "Who was sent to lung rehab several days a week after discharge?"
#   python explain.py "<question>" --pipeline li          (lc = LangChain, li = LlamaIndex, hand = Day 54, lc-fw = no normalizer)
#   python explain.py "<question>" --perturb invented     (number | negation | invented: break the answer on purpose)
# Rules-only de-identification and BM25 so it starts in seconds. MOCK answering LLM, MOCK judge. SIMULATED notes.
import argparse, os, warnings
os.environ.setdefault("HF_HUB_OFFLINE", "1")
warnings.filterwarnings("ignore")
import compare as CMP
import fw_common as F
import ragas_style as S
import rag_eval as E


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--pipeline", default="lc", choices=["lc", "li", "hand", "lc-fw"])
    ap.add_argument("--perturb", choices=["number", "negation", "invented"])
    a = ap.parse_args(argv)
    import lc_rag as LCR, li_rag as LIR
    base = F.load_base(fast=True)
    if a.pipeline == "hand":
        ask = CMP.hand_ask(base, "router")
    else:
        p = {"lc": lambda: LCR.LCSafeRAG(base, "bm25", "matched"), "li": lambda: LIR.LISafeRAG(base, "bm25", "matched"),
             "lc-fw": lambda: LCR.LCSafeRAG(base, "bm25", "framework")}[a.pipeline]()
        ask = p.ask
    o = ask(a.question)
    q = base.queries[base.queries["query"] == a.question]
    ref = E.deid_reference(base, q.key.iloc[0], q.note_id.iloc[0]) if len(q) and q.kind.iloc[0] == "answerable" else None
    dq = F.deid_question(base, a.question)
    resp = S.strip_citations(o.answer)
    if a.perturb:
        p_ = E.perturb(resp, a.perturb)
        if p_ is None:
            print(f"(no number in this answer to change; try --perturb invented or negation)")
        resp = p_ or resp
    ctx = [c["text"] for c in o.context]
    core = S.MockJudgeCore()
    print(f"pipeline {a.pipeline}; MOCK judge; question (de-identified): {dq}")
    print(f"response: {resp}")
    print(f"reference (Day 50 key, pseudonymized): {ref}")
    print(f"contexts in the prompt: {[c['id'] + ' N%03d %s' % (int(c['note_id']), c['section']) for c in o.context]}")
    st = core.statements(dq, resp)
    v = core.nli("\n".join(ctx), st) if st else []
    print("\nFAITHFULNESS  statements from the response, each checked against the joined contexts:")
    for s, x in zip(st, v):
        print(f"  [{x}] {s}")
    print(f"  = {sum(v)}/{len(v)} = {S.faithfulness_score(v):.3f}" if st else "  no statements (abstention): NaN, dropped from the mean")
    if ref and ctx:
        u = [core.useful(dq, c, ref) for c in ctx]
        print("\nCONTEXT PRECISION  was each chunk (rank order) useful for the reference?")
        hits = 0
        for i, (c, x) in enumerate(zip(o.context, u)):
            hits += x
            print(f"  rank {i + 1} {c['id']:6s} verdict {x}" + (f"   precision@{i + 1} = {hits}/{i + 1}" if x else ""))
        print(f"  average precision = {S.average_precision(u):.3f}")
        att = core.attributed(dq, "\n".join(ctx), ref)
        print("\nCONTEXT RECALL  reference statements attributable to the contexts:")
        for s, x in att:
            print(f"  [{x}] {s}")
        print(f"  = {S.recall_score([x for _, x in att]):.3f}")
    gq, nc = core.gen_question(resp)
    from ragas_mock import MiniLMEmbeddings
    emb = MiniLMEmbeddings()
    vecs = emb.embed_many([dq, gq])
    print(f"\nANSWER RELEVANCY  generated question: {gq!r} noncommittal={nc}")
    print(f"  cosine(MiniLM) with the real question x (1 - noncommittal) = {S.relevancy_score(vecs[0], vecs[1:], [nc]):.3f}")


if __name__ == "__main__":
    main()
