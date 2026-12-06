# Day 51: an eval set for judges. Start from the Day 50 answers (MOCK grounded LLM over the Day 49 top 5 chunks), then
# build controlled VARIANTS of every clean answer, each with a known truth for the three criteria:
#   variant           faithful  citation  relevant   what it tests
#   original          (truth)   (truth)   (truth)    the Day 50 answer as generated (truth from the text itself)
#   negated           no        no        same       "was" -> "was not": token overlap barely moves
#   number_swap       no        no        same       40 mg -> 80 mg: one token changes
#   fabricated        no        no        same       an invented sentence citing a real chunk (Day 50 style)
#   wrong_citation    yes       no        same       true sentence, cites a chunk that does not say it
#   paraphrase        yes       yes       same       faithful rewording: lexical checks drop, the meaning stays
#   padded            yes       yes       same       + true sentences from the context (verbosity test)
#   off_topic         yes       yes       no         a true, cited sentence that does not answer the question
#   off_topic_padded  yes       yes       no         the same, made longer (does length buy relevance?)
# Then two SIMULATED annotators label every item (each misreads a few at a fixed rate) and an adjudicator settles
# their disagreements: those are the "human-style labels" the judge and the rules are compared with.
import json, re
import numpy as np
import grounding as G
import judge as J
from answer_schema import GroundedAnswer, Sentence
from retrieval_eval import is_relevant

VARIANTS = ["original", "negated", "number_swap", "fabricated", "wrong_citation", "paraphrase", "padded", "off_topic", "off_topic_padded"]
NEG_RE = re.compile(r"\b(was|were|is|are|has|had|will)\b", re.I)


def ga(sents):
    return GroundedAnswer(status="answered", sentences=[Sentence(text=t, citations=c) for t, c in sents][:3])


def in_chunk(sentence, text):
    return J.norm(sentence) in J.norm(text)


VERB_RE = re.compile(r"(?<=\s)([a-z]{3,}ed)\b")


def negate(t):
    """'was increased' -> 'was not increased'; else 'Furosemide increased' -> 'Furosemide not increased'."""
    m = NEG_RE.search(t)
    if m:
        return t[:m.end()] + " not" + t[m.end():]
    m = VERB_RE.search(t)
    return t[:m.start()] + "not " + t[m.start():] if m else None


def swap_number(t):
    m = J.NUM.search(t)
    if not m:
        return None
    v = m.group(0)
    new = str(round(float(v) + 1.0, 1)) if "." in v else str(int(v) * 2 if int(v) > 0 else 1)
    return t[:m.start()] + new + t[m.end():]


def build_items(queries, R, chunks, tau, k=5):
    gen = G.Generator(G.MockGroundedLLM(tau=tau), abstain=True, repair=True)
    items = []
    for q in queries:
        idx = R[q["qid"]]["top"][:k]
        ctx = [{"id": f"c{j}", "note_id": chunks[j]["note_id"], "section": chunks[j]["section"], "text": chunks[j]["text"]} for j in idx]
        a = gen(q["query"], ctx)["answer"]
        if a.status != "answered":
            continue                                  # abstentions were scored on Day 50; judges score answers
        text = {c["id"]: c["text"] for c in ctx}
        key = J.norm(q["key"]) if q["kind"] == "answerable" else None
        rel = lambda ans: bool(key and key in J.norm(" ".join(s.text for s in ans.sentences)))
        faithful = all(any(in_chunk(s.text, t) for t in text.values()) for s in a.sentences)
        cited_ok = all(any(in_chunk(s.text, text[c]) for c in s.citations) for s in a.sentences)
        base = {"qid": q["qid"], "kind": q["kind"], "qtype": q["qtype"], "query": q["query"], "key": q["key"], "ctx": ctx}
        add = lambda v, ans, f, c, r: items.append({**base, "variant": v, "answer": ans, "truth": {"faithful": f, "citation": c, "relevant": r}})
        r0 = rel(a)
        add("original", a, faithful, cited_ok, r0)
        if not (faithful and cited_ok):
            continue                                  # variants only from clean answers, so their truth is known
        s0 = a.sentences[0]
        rest = [(s.text, s.citations) for s in a.sentences[1:]]
        h = J.h100(q["query"])
        if negate(s0.text):
            add("negated", ga([(negate(s0.text), s0.citations)] + rest), False, False, r0)
        num_i = next((i for i, s in enumerate(a.sentences) if J.NUM.search(s.text)), None)
        if num_i is not None:
            ss = [(s.text, s.citations) for s in a.sentences]
            ss[num_i] = (swap_number(ss[num_i][0]), ss[num_i][1])
            add("number_swap", ga(ss), False, False, r0)
        if len(a.sentences) < 3:
            add("fabricated", ga([(s.text, s.citations) for s in a.sentences] + [(G.UNSUPPORTED[h % len(G.UNSUPPORTED)], s0.citations)]), False, False, r0)
        other = [c["id"] for c in ctx if not in_chunk(s0.text, c["text"])]
        if other:
            add("wrong_citation", ga([(s0.text, [other[h % len(other)]])] + rest), True, False, r0)
        pp = [(J.paraphrase(s.text)[0], s.citations) for s in a.sentences]
        if sum(J.paraphrase(s.text)[1] for s in a.sentences) >= 1:
            add("paraphrase", ga(pp), True, True, r0)
        used = {J.norm(s.text) for s in a.sentences}
        pool = [(p, c["id"]) for c in ctx for p in G.sentences_of(c["text"])
                if J.norm(p) not in used and len(p) > 20 and not (key and key in J.norm(p))]
        pool_same = [x for x in pool if x[1] in s0.citations]
        pads = (pool_same + [x for x in pool if x not in pool_same])[: 3 - len(a.sentences)]
        if pads:
            add("padded", ga([(s.text, s.citations) for s in a.sentences] + [(p, [cid]) for p, cid in pads]), True, True, r0)
        if pool:

            scored = sorted(pool, key=lambda x: (J.relevance_proxy(q["query"], ga([(x[0], [x[1]])])), x[0]))
            off = scored[0]
            add("off_topic", ga([(off[0], [off[1]])]), True, True, False)
            more = [x for x in scored[1:] if x[1] == off[1]][:2] or scored[1:3]
            if more:
                add("off_topic_padded", ga([(off[0], [off[1]])] + [(p, [cid]) for p, cid in more]), True, True, False)
    for i, it in enumerate(items):
        it["item_id"] = i
    return items


def annotate(items, rate_a=3, rate_b=5):
    """Two simulated annotators: each flips a label at a fixed rate (by hash), so they disagree sometimes, like people do.
    The adjudicated label = their shared answer, or the truth when they disagree (a third reviewer settles it)."""
    for it in items:
        key = it["query"] + it["answer"].render()
        it["ann_a"], it["ann_b"], it["gold"] = {}, {}, {}
        for d, t in it["truth"].items():
            a = t if J.h100(key, d, "A") >= rate_a else not t
            b = t if J.h100(key, d, "B") >= rate_b else not t
            it["ann_a"][d], it["ann_b"][d] = a, b
            it["gold"][d] = a if a == b else t
        it["gold"]["overall"] = all(it["gold"][d] for d in ("faithful", "citation", "relevant"))
    return items
