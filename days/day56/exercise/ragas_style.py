# Day 56: Ragas-style RAG metrics written by hand (no ragas import), plus the MOCK judge that both versions share.
# The four metrics, as Ragas defines them (ragas 0.4 metric code read on the lesson box):
#   faithfulness       split the RESPONSE into statements; share of statements the RETRIEVED CONTEXT supports (NLI)
#   context precision  for each retrieved chunk in rank order: was it useful for the REFERENCE answer? (0/1 verdicts)
#                      score = average precision = sum over useful positions of precision@k, divided by useful chunks
#   context recall     split the REFERENCE into statements; share the retrieved context can be attributed to
#   answer relevancy   generate questions from the RESPONSE; mean cosine with the real question (embeddings);
#                      0 if every generated question is marked noncommittal ("I don't know", "Not found")
# Which inputs each needs:   faithfulness: question, response, contexts      (no reference: works on live traffic)
#                            answer relevancy: question, response            (no reference)
#                            context precision / recall: question, contexts, reference (needs a labeled answer)
# The judge here is a MOCK, NOT a language model: deterministic text rules (Day 51 MockJudgeLLM support check,
# few-shot strength: misses about 8% of changed numbers and 3% of flipped negations, ON PURPOSE) so everything runs
# offline. A real judge plugs in through ragas_mock.get_ragas_llm("real") with your key in the environment.
# All data is SIMULATED. De-identified text only: the judge never sees raw identifiers (tested).
import math, re
import numpy as np

import grounding as G
import judge as J

CITE = re.compile(r"\s*\[(?:c\d+(?:,\s*)?)+\]")
NOT_FOUND = "not found in the retrieved notes"


def strip_citations(text):
    """'Referred to ... [c24]' -> 'Referred to ...'. The judge grades claims, not chunk ids."""
    return CITE.sub("", text).strip()


class MockJudgeCore:
    """The judging steps a Ragas LLM judge performs, as deterministic rules (NOT an LLM).
    statements()  answer -> atomic statements (here: sentences without citations; abstentions give none)
    supported()   does this context support this statement? (Day 51 MockJudgeLLM._supported, few-shot setting)
    useful()      was this ONE chunk useful for the reference answer?  (context precision verdict)
    attributed()  reference statements -> can each be attributed to the joined context? (context recall)
    gen_question() response -> a question it answers + noncommittal flag (answer relevancy)"""
    name = "mock-ragas-judge"

    def __init__(self):
        self.j = J.MockJudgeLLM()

    @staticmethod
    def statements(question, answer):
        a = strip_citations(answer)
        if not a or NOT_FOUND in a.lower():
            return []
        return [s for s in G.sentences_of(a)]

    def supported(self, statement, context, key=""):
        ok, _, _ = self.j._supported(statement, [context], True, key + "|" + statement)
        return int(ok)

    def nli(self, context, statements):
        return [self.supported(s, context, "nli") for s in statements]

    def useful(self, question, context, reference):
        refs = G.sentences_of(reference) or [reference]
        return int(all(self.supported(s, context, "cp|" + question) for s in refs))

    def attributed(self, question, context, reference):
        refs = G.sentences_of(reference) or [reference]
        return [(s, self.supported(s, context, "cr|" + question)) for s in refs]

    @staticmethod
    def gen_question(response):
        r = strip_citations(response)
        if not r or NOT_FOUND in r.lower():
            return "What information is available?", 1
        first = G.sentences_of(r)[0] if G.sentences_of(r) else r
        return "Which patient note says: " + first.rstrip(".") + "?", 0


# ---- the four formulas -------------------------------------------------------------------------------------------
def faithfulness_score(verdicts):
    return sum(verdicts) / len(verdicts) if verdicts else float("nan")


def average_precision(verdicts):
    """Ragas context precision: sum of precision@k at each useful position / number of useful chunks."""
    hits, num = 0, 0.0
    for i, v in enumerate(verdicts):
        hits += v
        if v:
            num += hits / (i + 1)
    return num / (hits + 1e-10)


def recall_score(flags):
    return sum(flags) / len(flags) if flags else float("nan")


def relevancy_score(q_vec, gen_vecs, noncommittal):
    q = np.asarray(q_vec, dtype=float)
    g = np.asarray(gen_vecs, dtype=float).reshape(len(gen_vecs), -1)
    cos = g @ q / (np.linalg.norm(g, axis=1) * np.linalg.norm(q))
    return float(cos.mean() * int(not all(noncommittal)))


def id_precision(retrieved_ids, reference_ids):
    """Ragas IDBasedContextPrecision: share of retrieved ids that are gold ids (no judge)."""
    r = set(map(str, retrieved_ids))
    return len(r & set(map(str, reference_ids))) / len(r) if r else float("nan")


def id_recall(retrieved_ids, reference_ids):
    """Ragas IDBasedContextRecall: share of gold ids that were retrieved (no judge)."""
    g = set(map(str, reference_ids))
    return len(g & set(map(str, retrieved_ids))) / len(g) if g else float("nan")


def score_row(core, embed, row, strictness=3):
    """Hand-built scores for one sample: {question, response, contexts, reference} -> the four metrics.
    embed(texts) -> vectors. Same judge steps the ragas library asks for, so the numbers must match (tested)."""
    q, resp, ctx, ref = row["question"], row["response"], row["contexts"], row.get("reference")
    out = {}
    st = core.statements(q, resp)
    out["faithfulness"] = faithfulness_score(core.nli("\n".join(ctx), st)) if st and ctx else float("nan")
    gens = [core.gen_question(resp) for _ in range(strictness)]
    vecs = embed([q] + [g for g, _ in gens])
    out["answer_relevancy"] = relevancy_score(vecs[0], vecs[1:], [n for _, n in gens])
    if ref and ctx:
        out["context_precision"] = average_precision([core.useful(q, c, ref) for c in ctx])
        out["context_recall"] = recall_score([a for _, a in core.attributed(q, "\n".join(ctx), ref)])
    else:
        out["context_precision"] = out["context_recall"] = float("nan")
    return out


def nanmean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(xs)) if xs else float("nan")
