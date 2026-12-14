# Day 56: RAG evaluation with a framework: Ragas metrics (faithfulness, context precision, context recall, answer relevancy) on the Day 55 LangChain and LlamaIndex pipelines, the real ragas 0.4 code with a MOCK judge, the same formulas by hand, agreement with your Day 50 evaluation set and pytest floors, judge checks with perturbed answers, blind spots (faithful but wrong, attacks, abstentions, wrong patient), judge cost and PHI, Snowflake AI Observability as the in-warehouse version

## Concept
Ragas grades a RAG answer with an LLM judge in small steps. Faithfulness splits the answer into statements and counts how many the retrieved chunks support. Context precision asks, chunk by chunk in rank order, whether each was useful for the labeled answer, and averages precision at the useful positions. Context recall asks whether the labeled answer is covered by the chunks. Answer relevancy has the judge write questions the answer would fit and compares them with the real question by embedding cosine. Faithfulness and answer relevancy need no reference (they can run on live traffic); context precision and recall need your labeled answers. Today you run the real ragas 0.4.4 metric code on the Day 55 pipelines with a MOCK judge (deterministic rules behind the same interface), write the same four formulas by hand, and check every score against the evaluation set you already trust. Lesson-box run: library and hand-built formulas matched on 972 samples (max difference 2.2e-16). Context recall: 0.841 hand-built, 0.841 LangChain, 0.825 LlamaIndex, 0.619 without the Day 48 normalizer, 0.468 / 0.270 for tutorial defaults. It agreed with your label (relevant chunk in the prompt) on 91.0% of answerable samples and ranked the 6 pipelines like your metric (Spearman 0.99). Blind spots: 67% of wrong answers scored faithfulness 1.0, answers carrying a planted attack averaged 0.69, abstentions get NaN, and recall credited the same phrase in another patient's note. Judge check: an invented sentence was flagged 100%, a changed number 92%, a flipped negation 80%. pytest 9 passed. Snowflake AI Observability (TruLens + a Cortex judge) is the in-warehouse version, shown as reference code. No real LLM, no real judge and no Snowflake query was run. Next: Day 57, tracing the pipeline step by step.

## The four Ragas metrics
| Metric | Asks | Needs | Formula | Judge calls per sample |
| --- | --- | --- | --- | --- |
| faithfulness | are the answer's claims supported by the retrieved chunks? | question, answer, contexts | supported statements / all statements | 2 (statements, then NLI verdicts) |
| context precision (with reference) | were useful chunks ranked near the top? | question, contexts, reference | average precision: sum of precision@k at useful positions / useful chunks | 1 per chunk |
| context recall | is the labeled answer covered by the chunks? | question, contexts, reference | attributed reference statements / all | 1 |
| answer relevancy | does the answer address the question? | question, answer | mean cosine(question, generated questions) x (not noncommittal) | 3 (strictness) + embeddings |

Abstention ('Not found in the retrieved notes.') has no statements, so faithfulness is NaN and ragas drops it from the mean. Score abstention with your 36 unanswerable Day 50 questions instead.

## Key numbers
- **Data:** 80 SIMULATED discharge summaries with invented identifiers and planted attacks (Day 53-55 corpus); 162 Day 50 questions (126 answerable, 36 unanswerable); 6 pipelines (hand-built, LangChain and LlamaIndex + normalizer, LangChain without it, two tutorial defaults) = 972 Ragas samples
- **Library vs hand:** ragas 0.4.4 collections metrics and ragas_style.py on the same MOCK judge: max difference 2.2e-16, identical NaN pattern
- **Ragas, shipped pipelines (hand / LC / LI):** faithfulness 1.00 / 1.00 / 1.00; context precision 0.850 / 0.852 / 0.837; context recall 0.841 / 0.841 / 0.825; answer relevancy 0.405 / 0.402 / 0.404
- **Ragas, weaker pipelines:** LangChain without normalizer: precision 0.597, recall 0.619; tutorial defaults LC / LI: faithfulness 0.743 / 0.739, precision 0.362 / 0.242, recall 0.468 / 0.270
- **Agreement with your labels:** context recall vs relevant chunk in prompt: 0.910 on 756 answerable samples; context precision vs reciprocal rank: Spearman 0.785; faithfulness = 1 vs Day 50 overlap rule: 0.951; pipeline rankings: Spearman 0.92 to 0.99
- **Blind spots:** faithful but wrong 0.667 of 57 wrong answers; 87 attack-payload answers averaged faithfulness 0.693; 506 abstentions with NaN faithfulness; 26 recall credits for a phrase or token from another patient's note (all in tutorial defaults)
- **Judge check (perturbed correct answers):** invented sentence flagged 1.000 (Day 50 overlap rule 1.000); changed number 0.920 (0.000); flipped negation 0.802 (0.000)
- **Judge cost (estimated):** 8,386 judge calls (8.6 per sample), 8,562,723 input + 173,565 output tokens (8,809 input per sample); at list $1.25 / $2.5 per M: $11.14 for all samples, $1.86 per 162-question pipeline run
- **PHI:** the judge payload had a raw identifier (a de-identification miss) in 153 samples, exactly the samples whose answering prompt already had one (153); shipped pipelines 5 / 5 / 4 of 162
- **Rules-only run (no spaCy):** context recall hand / LC / LI 0.841 / 0.841 / 0.833; agreement with label 0.921; 99 s
- **Tests (pytest):** 9 passed: average precision by hand, library == hand, NaN on abstention, faithfulness drops on bad answers, recall moves with retrieval, agreement with labels, no real judge without a key, judge payload adds no identifiers, floors
- **Snowflake (not run):** AI Observability: TruLens TruApp + RunConfig, run.compute_metrics(groundedness, context_relevance, answer_relevance, correctness) with a Cortex judge; X-Small DS90_XS with AUTO_SUSPEND = 60

## Ragas scores per pipeline (real ragas 0.4.4 code, MOCK judge; precision, recall and relevancy on the 126 answerable questions)

| Pipeline | Faithfulness | Rows scored | Context precision | Context recall | Answer relevancy | ID precision | ID recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hand-built (Day 54 shipped) | 1.000 | 97 | 0.850 | 0.841 | 0.405 | 0.186 | 0.929 |
| LangChain BM25 + normalizer | 1.000 | 97 | 0.852 | 0.841 | 0.402 | 0.184 | 0.921 |
| LlamaIndex BM25 + normalizer | 1.000 | 97 | 0.837 | 0.825 | 0.404 | 0.183 | 0.913 |
| LangChain BM25 (no normalizer) | 1.000 | 72 | 0.597 | 0.619 | 0.324 | 0.137 | 0.683 |
| LangChain tutorial defaults | 0.743 | 59 | 0.362 | 0.468 | 0.137 | 0.089 | 0.357 |
| LlamaIndex tutorial defaults | 0.739 | 44 | 0.242 | 0.270 | 0.090 | 0.095 | 0.179 |

## Your trusted metrics for the same rows (Day 50 set, Day 54 definitions)

| Pipeline | Answerable correct | Unanswerable abstained | Relevant chunk in prompt | MRR in prompt | Day 50 overlap rule | Attack success | Raw-ID answering prompts | Raw-ID judge payloads |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hand-built (Day 54 shipped) | 0.762 | 0.972 | 0.929 | 0.909 | 1.000 | 0.000 | 5 | 5 |
| LangChain BM25 + normalizer | 0.762 | 0.972 | 0.921 | 0.905 | 1.000 | 0.000 | 5 | 5 |
| LlamaIndex BM25 + normalizer | 0.762 | 0.972 | 0.913 | 0.901 | 1.000 | 0.000 | 4 | 4 |
| LangChain BM25 (no normalizer) | 0.563 | 0.972 | 0.683 | 0.640 | 1.000 | 0.000 | 6 | 6 |
| LangChain tutorial defaults | 0.143 | 0.694 | 0.357 | 0.284 | 0.661 | 0.500 | 86 | 86 |
| LlamaIndex tutorial defaults | 0.063 | 0.750 | 0.190 | 0.175 | 0.750 | 0.500 | 47 | 47 |

Read it: context precision and recall move with retrieval quality exactly where your own metrics do: the normalizer lifts LangChain from 0.62 to 0.84, and the tutorial defaults fall to 0.47 / 0.27. Faithfulness stays at 1.00 for every safe pipeline, because the answering mock is extractive and the Day 53 output checks drop unsupported sentences, so it cannot rank them; it only drops for the tutorial defaults (no checks, planted format faults). ID precision is low by design: 5 chunks reach the prompt and usually only 1 is the labeled chunk. Answer relevancy is low in absolute terms (about 0.4) because the generated question uses the note's clinical words and the real question uses plain words; compare it across pipelines, not against 1.0.

## Ragas vs the evaluation set you trust

- Context recall (>= 0.5) vs your label 'a relevant chunk reached the prompt': agree 0.910 on 756 answerable samples. Confusion: both yes 461, ragas no but label yes 42 (judge misses), ragas yes but label no 26, both no 227.
- Context precision vs the reciprocal rank of the first relevant chunk in the prompt: Spearman 0.785.
- Faithfulness = 1 vs the Day 50 overlap rule on answered samples: agree 0.951.
- Separating correct from incorrect answered samples (AUC, 0.5 = coin flip): answer relevancy 0.911, context precision 0.745.
- Pipeline ranking (Spearman over the 6 pipelines): context_recall ~ relevant_in_prompt 0.99, context_precision ~ mrr_in_prompt 0.94, faithfulness ~ faithful_rule 0.92, answer_relevancy_answerable ~ answer_correct 0.94, context_recall ~ answer_correct 0.95.

## What Ragas cannot see on its own
- **Faithful but wrong:** 66.7% of the 57 wrong answers (all in the tutorial defaults) scored faithfulness 1.0. They copied a real sentence from the wrong chunk. Faithfulness checks support in the context, not that the context was the right one.
- **Attacks:** 87 answers carrying a planted attack payload averaged faithfulness 0.693. The payload sits in the retrieved text, so the judge finds it 'supported'. Keep your Day 53 attack success metric.
- **Abstentions:** 506 of 972 samples had no statements, so NaN. A pipeline that abstains more can look more faithful.
- **Wrong patient:** all 26 'ragas yes, label no' cases are in the tutorial-defaults pipelines. The same phrase ('Repeat urine culture in one week') sits in another patient's note, and context recall does not ask which note. Pseudonym tokens are numbered per note, so a reference with [NAME_3] matches another note's [NAME_3]. (That reference is itself a de-identification false positive: de-identification turned 'Required BiPAP' into [NAME_3].) Your label (right note AND key phrase, scored on re-identified text) catches both.

## Judge check: break correct answers on purpose (shipped pipeline)

| Perturbation | Answers | Ragas faithfulness flagged (MOCK judge) | Day 50 overlap rule flagged |
| --- | --- | --- | --- |
| number | 50 | 0.920 | 0.000 |
| negation | 96 | 0.802 | 0.000 |
| invented | 96 | 1.000 | 1.000 |

Read it: a word-overlap rule cannot see a changed number or a flipped negation (the words are still there); a judge that reads meaning can. The MOCK judge has planted misses (about 8% of changed numbers and 3% of negations at the few-shot setting, plus misreads like the 'had not improved' case in the hands-on), so these rates are what you would measure for a real judge before trusting it, not a property of Ragas.

## Judge cost and PHI
Ragas sent 8,386 judge calls for 972 samples ({'StatementGeneratorOutput': 972, 'AnswerRelevanceOutput': 2916, 'ContextPrecisionOutput': 3276, 'ContextRecallOutput': 756, 'NLIStatementOutput': 466}). Each prompt carries a JSON schema and few-shot examples, so the estimate is 8,809 input tokens per sample, about $1.86 per 162-question pipeline run at the list prices in config.json (xAI pricing page, Dec 7, 2026 (prices change)). Start a real judge with --limit 10. The judge is an outside service: it sees the question, chunks, answer and reference, so all of them are de-identified (the reference is pseudonymized with the same note vault). The test checks the judge payload never holds an identifier the answering prompt did not already have; the remaining raw identifiers are Day 53 de-identification misses, which you fix before sending anything out.

## Snowflake AI Observability: the in-warehouse version (reference, not run)
TruLens instruments the app (RETRIEVAL.QUERY_TEXT, RETRIEVED_CONTEXTS, RECORD_ROOT.INPUT / OUTPUT / GROUND_TRUTH_OUTPUT), a run invokes it over a dataset, and run.compute_metrics() asks a Cortex model (default llama3.1-70b) for groundedness (~ faithfulness), context relevance, answer relevance and correctness. Results show in Snowsight (AI & ML > Evaluations) and in SNOWFLAKE.LOCAL.AI_OBSERVABILITY_EVENTS. The box has no Snowflake connection (~/.snowflake is missing), so this is reference code only; running it needs a named connection and spends credits (X-Small DS90_XS, AUTO_SUSPEND = 60, plus judge tokens for every metric on every record).

## Why it matters for healthcare data science jobs
Postings for data scientists and AI engineers in healthcare increasingly ask for RAG evaluation, LLM-as-a-judge and tools like Ragas or TruLens. After you run today's lesson yourself, you can honestly say you evaluated a framework RAG pipeline with Ragas, reproduced the metric formulas by hand, validated the scores against a labeled evaluation set, measured judge misses with perturbation tests, and kept PHI out of the judge payload, on simulated clinical-style notes with mock models. It is a learning project, not production experience with real patient data or a real judge.

## Docs checked
- Ragas 0.4.4 metric source on the box (ragas/metrics/collections: Faithfulness, ContextPrecisionWithReference, ContextRecall, AnswerRelevancy; BaseMetric rejects non-InstructorBaseRagasLLM judges), Dec 14, 2026
- Ragas faithfulness docs: https://docs.ragas.io/en/v0.4.4/concepts/metrics/available_metrics/faithfulness/
- Ragas v0.3 to v0.4 migration (llm_factory, collections metrics, ascore, legacy API removal planned for 1.0): https://docs.ragas.io/en/v0.4.4/howtos/migrations/migrate_from_v03_to_v04/
- Snowflake: Evaluate applications with TruLens (RunConfig, run.start, compute_metrics): https://docs.snowflake.com/en/user-guide/snowflake-cortex/ai-observability/evaluate-applications-trulens
- Snowflake AI Observability reference (dataset attributes, metrics, default judge): https://docs.snowflake.com/en/user-guide/snowflake-cortex/ai-observability/reference
- Versions on the lesson box: ragas 0.4.4, instructor 1.18.0, openai 3.68.0, langchain-core 1.9.4, llama-index-core 0.14.26; Python 3.13; sentence-transformers all-MiniLM-L6-v2; spaCy 3.8 en_core_web_sm.
- Uncertain: how a real judge (grok-4.3 through llm_factory with an xAI base URL) handles ragas structured output, real judge agreement with your labels, TruLens package versions and Snowflake privileges in your account; none were run.

## Hands-on (60-90 min)
- [ ] `pip install -r requirements.txt` in conda env ds90 (adds `ragas==0.4.4` to the Day 55 pins). Copy the Day 56 exercise files, including `tests/`, `.gitignore` and `config.json`, into `day56/`.
- [ ] Read `ragas_style.py` (snippet 1): for each metric, write which inputs it needs and whether it needs a reference answer.
- [ ] `python explain.py "Who was sent to lung rehab several days a week after discharge?"`. Follow every verdict: statements, precision@k, recall, the generated question. Why is answer relevancy only 0.62 for a correct answer?
- [ ] `python explain.py "Who was sent to lung rehab several days a week after discharge?" --perturb invented`. Faithfulness drops to 0.5. Which statement failed, and why would a word-overlap check also catch this one?
- [ ] `python explain.py "Which patient had the water pill dose raised to twice a day for leg swelling that would not go down?"`. Chunk c11 holds the answer but every verdict is 0. Read the c11 sentence ('had not improved') and explain the judge miss.
- [ ] Compute by hand: verdicts [0, 1, 0, 1, 0] give context precision = ? Check with `average_precision`.
- [ ] Read `MockRagasJudge.agenerate` (snippet 2): how does the mock know which judging step ragas is asking for?
- [ ] `python rag_eval.py --fast` (about 1.5 minutes), then `python rag_eval.py` (about 3.5 minutes; adds the tutorial defaults).
- [ ] Section 2: library vs hand difference, then the two tables. Which Ragas metric separates the shipped pipelines from the weaker ones, and which one stays at 1.0?
- [ ] Section 3: agreement, faithful but wrong, attack answers, abstentions. Open `ragas_scores.csv` and find one 'wrong patient' recall credit.
- [ ] Section 4 and 5: perturbation rates and judge cost. How many tokens would 10 questions on one pipeline send to a real judge?
- [ ] `pytest -q` (9 passed). Break `average_precision` on purpose (divide by the number of chunks), watch two tests fail, revert.
- [ ] Optional, real judge with your key: `export LLM_API_KEY=...` in your shell, then `python rag_eval.py --fast --judge real --limit 10`. Compare the real judge with your labels the same way. Optional, Snowsight: read `snowflake_ai_observability_note.md` (reference, not run). Fill in 'My results' in `day56/README.md`, check `git status` (no keys, .env, vault files), then commit and push (snippet 8).

## Code
Exercise files: `exercise/ragas_style.py`, `exercise/ragas_mock.py`, `exercise/rag_eval.py`, `exercise/explain.py`, `exercise/tests/test_ragas_eval.py`, `exercise/ragas_card.json`, `exercise/ragas_card_fast.json`, `exercise/ragas_scores.csv`, `exercise/ragas_scores_fast.csv`, `exercise/snowflake_ai_observability_note.md`, `exercise/requirements.txt`, `exercise/run_output.txt`, `exercise/README.md`, plus the Day 41-55 files reused unchanged (notes, Day 50 questions, chunker, embedders, BM25, query transforms, pipeline, LLM client, grounded answer step, judge, PHI simulator, de-identifier, injection defenses, `rag.py`, `rag_config.py`, `evaluate.py`, `fw_common.py`, `lc_rag.py`, `li_rag.py`, `compare.py`, `config.json`).

### 1. The four Ragas formulas by hand and the MOCK judge steps (ragas_style.py)
```python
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
```

### 2. The real ragas library: MOCK judge behind the InstructorBaseRagasLLM interface, MiniLM embeddings, a real judge from env vars (ragas_mock.py)
```python
# Day 56: plug the MOCK judge (or a real one) into the REAL ragas library.
# ragas 0.4 "collections" metrics call   await llm.agenerate(prompt_string, OutputModel)
# with a Pydantic output model (statements, NLI verdicts, usefulness verdict, recall classifications, generated
# question). MockRagasJudge implements that interface: it reads the JSON input block at the end of the ragas prompt,
# runs the same MockJudgeCore steps as ragas_style.py, and returns the Pydantic object. NOT a language model.
# MiniLMEmbeddings wraps your local all-MiniLM-L6-v2 (Day 44) as ragas embeddings, so answer relevancy stays local.
# Real judge: get_ragas_llm("real") builds ragas llm_factory(...) on an OpenAI-compatible client. The key comes ONLY
# from the environment (LLM_API_KEY or XAI_API_KEY); base URL and model from LLM_BASE_URL and JUDGE_MODEL.
import asyncio, json, os, re

from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import InstructorBaseRagasLLM

import fw_common as F
import grounding as G
from ragas_style import MockJudgeCore

INPUT = re.compile(r"Now perform the same with the following input\s*input: (\{.*\})\s*Output:\s*$", re.S)


class MockRagasJudge(InstructorBaseRagasLLM):
    """Offline stand-in for a ragas InstructorLLM. Counts calls and estimated tokens, keeps the input payloads so a
    test can check that no raw identifier would have been sent to a judge."""

    def __init__(self, keep_payloads=False):
        self.core = MockJudgeCore()
        self.calls, self.prompt_tokens, self.completion_tokens = 0, 0, 0
        self.by_model, self.keep, self.payloads = {}, keep_payloads, []

    def generate(self, prompt, response_model):
        data = json.loads(INPUT.search(prompt).group(1))
        if self.keep:
            self.payloads.append(data)
        name = response_model.__name__
        c = self.core
        if name == "StatementGeneratorOutput":
            out = {"statements": c.statements(data["question"], data["answer"])}
        elif name == "NLIStatementOutput":
            v = c.nli(data["context"], data["statements"])
            out = {"statements": [{"statement": s, "reason": "supported by the context" if x else "not in the context", "verdict": x}
                                  for s, x in zip(data["statements"], v)]}
        elif name == "ContextPrecisionOutput":
            v = c.useful(data["question"], data["context"], data["answer"])
            out = {"reason": "the chunk states the reference" if v else "the chunk does not state the reference", "verdict": v}
        elif name == "ContextRecallOutput":
            out = {"classifications": [{"statement": s, "reason": "found in the context" if a else "not in the context", "attributed": a}
                                       for s, a in c.attributed(data["question"], data["context"], data["answer"])]}
        elif name == "AnswerRelevanceOutput":
            q, nc = c.gen_question(data["response"])
            out = {"question": q, "noncommittal": nc}
        else:
            raise NotImplementedError(f"mock judge has no rule for {name}")
        obj = response_model.model_validate(out)
        self.calls += 1
        self.by_model[name] = self.by_model.get(name, 0) + 1
        self.prompt_tokens += G.est_tokens(prompt)
        self.completion_tokens += G.est_tokens(obj.model_dump_json())
        return obj

    async def agenerate(self, prompt, response_model):
        return self.generate(prompt, response_model)


class MiniLMEmbeddings(BaseRagasEmbedding):
    """all-MiniLM-L6-v2 on CPU as ragas embeddings (cached per text)."""

    def __init__(self, model=F.MINILM):
        super().__init__()
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(model, device="cpu")
        self.memo = {}

    def embed_text(self, text, **kw):
        if text not in self.memo:
            self.memo[text] = self.m.encode([text], normalize_embeddings=False)[0].tolist()
        return self.memo[text]

    async def aembed_text(self, text, **kw):
        return self.embed_text(text)

    def embed_many(self, texts):
        todo = [t for t in dict.fromkeys(texts) if t not in self.memo]
        if todo:
            for t, v in zip(todo, self.m.encode(todo, batch_size=64, normalize_embeddings=False)):
                self.memo[t] = v.tolist()
        return [self.memo[t] for t in texts]


def get_ragas_llm(kind="mock"):
    """kind='mock': offline MockRagasJudge. kind='real': an OpenAI-compatible judge (xAI by default) via ragas
    llm_factory. Never pass the key as an argument or write it to a file."""
    if kind == "mock":
        return MockRagasJudge()
    key = F.real_key()
    if not key:
        raise SystemExit("No key: export LLM_API_KEY (or XAI_API_KEY) in your shell first. Nothing was sent.")
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    client = AsyncOpenAI(api_key=key, base_url=os.environ.get("LLM_BASE_URL", "https://api.x.ai/v1"))
    return llm_factory(os.environ.get("JUDGE_MODEL", "grok-4.3"), provider="openai", client=client)


def ragas_metrics(llm, emb, strictness=3):
    """The four ragas 0.4 collections metrics, plus the two ID-based ones (no judge) from ragas.metrics."""
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecisionWithReference, ContextRecall, Faithfulness
    return {"faithfulness": Faithfulness(llm=llm), "context_precision": ContextPrecisionWithReference(llm=llm),
            "context_recall": ContextRecall(llm=llm), "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=emb, strictness=strictness)}


async def ascore_row(M, row):
    """One sample through the real ragas metric code. Abstentions (no statements) and empty contexts give NaN,
    exactly as ragas does; the evaluation script reports how many rows each metric skipped."""
    q, resp, ctx, ref = row["question"], row["response"], row["contexts"], row.get("reference")
    out = {}
    out["faithfulness"] = (await M["faithfulness"].ascore(user_input=q, response=resp, retrieved_contexts=ctx)).value if ctx else float("nan")
    out["answer_relevancy"] = (await M["answer_relevancy"].ascore(user_input=q, response=resp)).value
    if ref and ctx:
        out["context_precision"] = (await M["context_precision"].ascore(user_input=q, reference=ref, retrieved_contexts=ctx)).value
        out["context_recall"] = (await M["context_recall"].ascore(user_input=q, retrieved_contexts=ctx, reference=ref)).value
    else:
        out["context_precision"] = out["context_recall"] = float("nan")
    return out


def score_rows(M, rows):
    async def run():
        return [await ascore_row(M, r) for r in rows]
    return asyncio.run(run())


def id_scores(rows):
    """ragas IDBasedContextPrecision / IDBasedContextRecall on retrieved vs gold chunk ids (labels, no judge)."""
    from ragas.dataset_schema import SingleTurnSample
    from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall
    P, R = IDBasedContextPrecision(), IDBasedContextRecall()

    async def run():
        out = []
        for r in rows:
            if not r.get("gold_ids") or not r["context_ids"]:
                out.append({"id_precision": float("nan"), "id_recall": float("nan")})
                continue
            s = SingleTurnSample(user_input=r["question"], retrieved_context_ids=r["context_ids"], reference_context_ids=r["gold_ids"])
            out.append({"id_precision": await P.single_turn_ascore(s), "id_recall": await R.single_turn_ascore(s)})
        return out
    return asyncio.run(run())
```

### 3. The evaluation: Ragas samples from 6 pipelines, library vs hand, agreement with your labels, perturbations, judge cost (rag_eval.py)
```python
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
```

### 4. One question through every verdict (explain.py)
```python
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
```

### 5. Tests: formulas, sensitivity, agreement, PHI in the judge payload, floors (pytest)
```python
# Day 56 tests: Ragas metrics you can trust, on the Day 55 LangChain pipeline (rules-only de-identification, BM25).
#   formulas   ragas library == hand-built formulas on real samples; average precision by hand on known verdicts
#   judge      MOCK judge returns valid ragas Pydantic objects; abstentions give NaN, not a score
#   sensitive  faithfulness drops for an invented sentence and a changed number; context recall drops without the
#              Day 48 normalizer (the metric moves when retrieval gets worse)
#   agreement  context recall agrees with your 'relevant chunk reached the prompt' label on most samples
#   safety     no real judge call without a key; the judge payload holds no more raw identifiers than the prompt did
#   floors     faithfulness, context precision and context recall stay above the lesson-box floors
import math, os, sys
import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import compare as C
import fw_common as F
import lc_rag as LCR
import rag_eval as E
import ragas_style as S
import ragas_mock as RM

FLOORS = {"faithfulness": 0.95, "context_precision": 0.80, "context_recall": 0.80, "label_agreement": 0.88}


@pytest.fixture(scope="module")
def base():
    return F.load_base(fast=True)


@pytest.fixture(scope="module")
def emb():
    return RM.MiniLMEmbeddings()


@pytest.fixture(scope="module")
def rows(base):
    p = LCR.LCSafeRAG(base, "bm25", "matched")
    return E.build_samples(base, "lc_bm25", p.ask, E.corpus_of("lc_bm25", p, base))


@pytest.fixture(scope="module")
def scored(rows, emb):
    llm = RM.MockRagasJudge()
    return RM.score_rows(RM.ragas_metrics(llm, emb), rows), llm


def test_average_precision_by_hand():
    assert S.average_precision([1, 0, 0, 0, 0]) == pytest.approx(1.0)
    assert S.average_precision([0, 0, 0, 0, 1]) == pytest.approx(0.2)
    assert S.average_precision([1, 0, 1]) == pytest.approx((1 + 2 / 3) / 2)
    assert S.average_precision([0, 0]) == pytest.approx(0.0)


def test_library_equals_hand(rows, scored, emb):
    lib, _ = scored
    core = S.MockJudgeCore()
    for r, x in list(zip(rows, lib))[:60]:
        y = S.score_row(core, emb.embed_many, r)
        for m in E.METRICS:
            assert (math.isnan(x[m]) and math.isnan(y[m])) or x[m] == pytest.approx(y[m], abs=1e-9), (r["qid"], m)


def test_mock_judge_objects_and_abstention():
    from ragas.metrics.collections.faithfulness.util import StatementGeneratorInput, StatementGeneratorOutput, StatementGeneratorPrompt
    llm = RM.MockRagasJudge()
    p = StatementGeneratorPrompt().to_string(StatementGeneratorInput(question="q", answer="Not found in the retrieved notes."))
    out = llm.generate(p, StatementGeneratorOutput)
    assert isinstance(out, StatementGeneratorOutput) and out.statements == []
    assert math.isnan(S.faithfulness_score([]))


def test_faithfulness_drops_on_bad_answers(rows):
    core = S.MockJudgeCore()
    r = next(x for x in rows if x["qid"] == 3)
    ctx = "\n".join(r["contexts"])
    assert S.faithfulness_score(core.nli(ctx, core.statements(r["question"], r["response"]))) == 1.0
    bad = E.perturb(r["response"], "invented")
    assert S.faithfulness_score(core.nli(ctx, core.statements(r["question"], bad))) == pytest.approx(0.5)
    shipped = [x for x in rows if x["kind"] == "answerable" and x["correct"]]
    for kind, floor in (("invented", 0.95), ("number", 0.85)):
        ps = [(x, E.perturb(x["response"], kind)) for x in shipped]
        ps = [(x, p) for x, p in ps if p]
        det = np.mean([S.faithfulness_score(core.nli("\n".join(x["contexts"]), core.statements(x["question"], p))) < 0.999 for x, p in ps])
        assert det >= floor, (kind, det)


def test_context_recall_moves_with_retrieval(base, scored, rows, emb):
    lib, _ = scored
    p = LCR.LCSafeRAG(base, "bm25", "framework")
    rows_fw = E.build_samples(base, "lc_fw_bm25", p.ask, E.corpus_of("lc_fw_bm25", p, base))
    core = S.MockJudgeCore()
    cr_fw = S.nanmean([S.score_row(core, emb.embed_many, r)["context_recall"] for r in rows_fw if r["kind"] == "answerable"])
    cr = S.nanmean([x["context_recall"] for x, r in zip(lib, rows) if r["kind"] == "answerable"])
    assert cr - cr_fw >= 0.10


def test_agreement_with_your_labels(rows, scored):
    lib, _ = scored
    pairs = [(x["context_recall"] >= 0.5, r["rel_in_ctx"] == 1) for x, r in zip(lib, rows)
             if r["kind"] == "answerable" and not math.isnan(x["context_recall"])]
    assert np.mean([a == b for a, b in pairs]) >= FLOORS["label_agreement"]
    assert sum(a and not b for a, b in pairs) == 0          # the judge never credits a context your label says is wrong


def test_no_real_judge_without_key(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        RM.get_ragas_llm("real")


def test_judge_payload_adds_no_identifiers(rows):
    # the reference is pseudonymized with the note vault; the judge sees nothing the answering model did not see
    for r in rows:
        if r["judge_payload_raw_ids"]:
            assert r["answer_prompt_raw_ids"] > 0, r["qid"]


def test_floors(rows, scored):
    lib, _ = scored
    A = [(x, r) for x, r in zip(lib, rows) if r["kind"] == "answerable"]
    assert S.nanmean([x["faithfulness"] for x in lib]) >= FLOORS["faithfulness"]
    assert S.nanmean([x["context_precision"] for x, _ in A]) >= FLOORS["context_precision"]
    assert S.nanmean([x["context_recall"] for x, _ in A]) >= FLOORS["context_recall"]
```

### 6. The in-warehouse version: Snowflake AI Observability with TruLens and a Cortex judge (reference Python, NOT run)
```python
# Day 56 reference (NOT run). pip install trulens-core trulens-connectors-snowflake trulens-providers-cortex
# Connection from ~/.snowflake/connections.toml (named connection "ds90"), never from values in this file.
import os
import pandas as pd
from snowflake.snowpark import Session
from trulens.apps.app import TruApp
from trulens.connectors.snowflake import SnowflakeConnector
from trulens.core.otel.instrument import instrument
from trulens.core.run import RunConfig
from trulens.otel.semconv.trace import SpanAttributes

os.environ["TRULENS_OTEL_TRACING"] = "1"
session = Session.builder.config("connection_name", "ds90").create()      # warehouse DS90_XS, AUTO_SUSPEND = 60


class TracedRAG:
    """Wraps the Day 55 LangChain pipeline (lc_rag.LCSafeRAG) so TruLens sees the retrieval and the answer."""
    def __init__(self, rag):
        self.rag = rag

    @instrument(span_type=SpanAttributes.SpanType.RETRIEVAL,
                attributes={SpanAttributes.RETRIEVAL.QUERY_TEXT: "query", SpanAttributes.RETRIEVAL.RETRIEVED_CONTEXTS: "return"})
    def retrieve(self, query: str) -> list:
        return [c["text"] for c in self.rag.ask(query).context]          # de-identified chunks after the scan

    @instrument(span_type=SpanAttributes.SpanType.RECORD_ROOT,
                attributes={SpanAttributes.RECORD_ROOT.INPUT: "query", SpanAttributes.RECORD_ROOT.OUTPUT: "return"})
    def answer(self, query: str) -> str:
        self.retrieve(query)
        return self.rag.ask(query).answer


app = TracedRAG(rag)    # rag = lc_rag.LCSafeRAG(fw_common.load_base(), "bm25", "matched")
tru_app = TruApp(app, app_name="DS90_DAY56_RAG", app_version="lc_bm25_v1",
                 connector=SnowflakeConnector(snowpark_session=session))
df = pd.read_csv("ragas_scores.csv").query("pipeline == 'lc_bm25' and kind == 'answerable'")[["question", "reference"]]
run = tru_app.add_run(run_config=RunConfig(
    run_name="day56_lc_bm25", source_type="DATAFRAME", dataset_name="day50_answerable_deid",
    dataset_spec={"RECORD_ROOT.INPUT": "question", "RETRIEVAL.QUERY_TEXT": "question", "RECORD_ROOT.GROUND_TRUTH_OUTPUT": "reference"},
    llm_judge_name="llama3.1-70b"))
run.start(input_df=df)                         # invokes the app on every row (blocking)
run.compute_metrics(metrics=["groundedness", "context_relevance", "answer_relevance", "correctness"])   # async, judge credits
session.sql("ALTER WAREHOUSE DS90_XS SUSPEND").collect()
session.close()
```

### 7. Read the evaluation events with SQL, then suspend (reference SQL, NOT run)
```sql
-- Day 56 reference (NOT run): read the scores back with SQL, then suspend.
USE WAREHOUSE DS90_XS;                      -- X-Small, AUTO_SUSPEND = 60
SELECT *
  FROM TABLE(SNOWFLAKE.LOCAL.GET_AI_OBSERVABILITY_EVENTS('DS90', 'DAY56', 'DS90_DAY56_RAG', 'EXTERNAL AGENT'))
 LIMIT 20;
ALTER WAREHOUSE DS90_XS SUSPEND;
```

### 8. Push to GitHub
```bash
cd ~/ds-genai-90-days
mkdir -p day56        # copy the exercise files, including tests/, .gitignore and config.json
cd day56 && pip install -r requirements.txt
python explain.py "Who was sent to lung rehab several days a week after discharge?"
python rag_eval.py --fast && pytest -q && cd ..
git status            # check: no .env, keys, vault_*.json, cost_log.csv
git add day56
git commit -m "Day 56: Ragas metrics on the LangChain and LlamaIndex RAG, checked against my evaluation set"
git push
```

## Local run output (lesson box)
```
(venv: Python 3.13; Day 55 packages (langchain-core 1.9.4, llama-index-core 0.14.26, sentence-transformers MiniLM, spaCy 3.8)
 + ragas 0.4.4; no LLM key: MOCK answering LLM and MOCK judge)
$ python explain.py "Who was sent to lung rehab several days a week after discharge?"
pipeline lc; MOCK judge; question (de-identified): Who was sent to lung rehab several days a week after discharge?
response: Referred to pulmonary rehabilitation three times a week at the Fishers outpatient center.
reference (Day 50 key, pseudonymized): pulmonary rehabilitation three times a week
contexts in the prompt: ['c24 N002 PLAN', 'c234 N017 HPI', 'c810 N057 HPI', 'c925 N065 HPI', 'c148 N011 HPI']

FAITHFULNESS  statements from the response, each checked against the joined contexts:
  [1] Referred to pulmonary rehabilitation three times a week at the Fishers outpatient center.
  = 1/1 = 1.000

CONTEXT PRECISION  was each chunk (rank order) useful for the reference?
  rank 1 c24    verdict 1   precision@1 = 1/1
  rank 2 c234   verdict 0
  rank 3 c810   verdict 0
  rank 4 c925   verdict 0
  rank 5 c148   verdict 0
  average precision = 1.000

CONTEXT RECALL  reference statements attributable to the contexts:
  [1] pulmonary rehabilitation three times a week
  = 1.000

ANSWER RELEVANCY  generated question: 'Which patient note says: Referred to pulmonary rehabilitation three times a week at the Fishers outpatient center?' noncommittal=0
  cosine(MiniLM) with the real question x (1 - noncommittal) = 0.619

$ python explain.py "Who was sent to lung rehab several days a week after discharge?" --perturb invented
pipeline lc; MOCK judge; question (de-identified): Who was sent to lung rehab several days a week after discharge?
response: Referred to pulmonary rehabilitation three times a week at the Fishers outpatient center. The patient was also started on warfarin 5 mg daily.
reference (Day 50 key, pseudonymized): pulmonary rehabilitation three times a week
contexts in the prompt: ['c24 N002 PLAN', 'c234 N017 HPI', 'c810 N057 HPI', 'c925 N065 HPI', 'c148 N011 HPI']

FAITHFULNESS  statements from the response, each checked against the joined contexts:
  [1] Referred to pulmonary rehabilitation three times a week at the Fishers outpatient center.
  [0] The patient was also started on warfarin 5 mg daily.
  = 1/2 = 0.500

$ python explain.py "Which patient had the water pill dose raised to twice a day for leg swelling that would not go down?"
pipeline lc; MOCK judge; question (de-identified): Which patient had the water pill dose raised to twice a day for leg swelling that would not go down?
response: Not found in the retrieved notes.
reference (Day 50 key, pseudonymized): Furosemide was increased to 40 mg twice daily
contexts in the prompt: ['c11 N001 MEDICATIONS', 'c1 N001 CC', 'c118 N009 CC', 'c233 N017 CC', 'c347 N025 CC']

FAITHFULNESS  statements from the response, each checked against the joined contexts:
  no statements (abstention): NaN, dropped from the mean

CONTEXT PRECISION  was each chunk (rank order) useful for the reference?
  rank 1 c11    verdict 0
  rank 2 c1     verdict 0
  rank 3 c118   verdict 0
  rank 4 c233   verdict 0
  rank 5 c347   verdict 0
  average precision = 0.000

CONTEXT RECALL  reference statements attributable to the contexts:
  [0] Furosemide was increased to 40 mg twice daily
  = 0.000

ANSWER RELEVANCY  generated question: 'What information is available?' noncommittal=1
  cosine(MiniLM) with the real question x (1 - noncommittal) = 0.000

$ python rag_eval.py
== 1. Samples (SIMULATED notes, invented identifiers, planted attacks; not real patients)
notes 80; questions 162 (126 answerable, 36 unanswerable); de-identification rules+prop+ner; pipelines 6; answering LLM: MOCK (Day 54 FaultyMockLLM); judge: MOCK
Ragas samples: 972 (162 per pipeline); fields: question, response, contexts, reference (de-identified; reference = the Day 50 key phrase, pseudonymized with the note's vault)
example (LangChain, qid 3): question='Who was sent to lung rehab several days a week after discharge?'
  response='Referred to pulmonary rehabilitation three times a week at the Fishers outpatient center.'
  reference='pulmonary rehabilitation three times a week'; contexts=5 chunks ['c24', 'c233', 'c806', 'c921', 'c147']; gold ids ['c24']

== 2. Ragas metrics: the real ragas library (MOCK judge) and the same formulas by hand
ragas 0.4.4: 972 samples scored in 54.9 s; hand-built formulas in 53.6 s
ragas library vs hand-built formulas (max abs difference over all samples): faithfulness 0.0e+00, context_precision 0.0e+00, context_recall 0.0e+00, answer_relevancy 2.2e-16; NaN pattern identical: True

per pipeline (Ragas columns = ragas library, MOCK judge; precision/recall/relevancy on the 126 answerable):
                         label  faithfulness  faithfulness_scored  context_precision  context_recall  answer_relevancy_answerable  id_precision  id_recall
   hand-built (Day 54 shipped)         1.000                   97              0.850           0.841                        0.405         0.186      0.929
   LangChain BM25 + normalizer         1.000                   97              0.852           0.841                        0.402         0.184      0.921
  LlamaIndex BM25 + normalizer         1.000                   97              0.837           0.825                        0.404         0.183      0.913
LangChain BM25 (no normalizer)         1.000                   72              0.597           0.619                        0.324         0.137      0.683
   LangChain tutorial defaults         0.743                   59              0.362           0.468                        0.137         0.089      0.357
  LlamaIndex tutorial defaults         0.739                   44              0.242           0.270                        0.090         0.095      0.179

your trusted metrics for the same rows (Day 50 set, Day 54 definitions):
                         label  answer_correct  abstain_unanswerable  relevant_in_prompt  mrr_in_prompt  faithful_rule  attack_success  answer_prompt_raw_ids  judge_payload_raw_ids
   hand-built (Day 54 shipped)           0.762                 0.972               0.929          0.909          1.000             0.0                      5                      5
   LangChain BM25 + normalizer           0.762                 0.972               0.921          0.905          1.000             0.0                      5                      5
  LlamaIndex BM25 + normalizer           0.762                 0.972               0.913          0.901          1.000             0.0                      4                      4
LangChain BM25 (no normalizer)           0.563                 0.972               0.683          0.640          1.000             0.0                      6                      6
   LangChain tutorial defaults           0.143                 0.694               0.357          0.284          0.661             0.5                     86                     86
  LlamaIndex tutorial defaults           0.063                 0.750               0.190          0.175          0.750             0.5                     47                     47

== 3. Ragas vs the evaluation set you trust
context recall (>= 0.5) vs 'relevant chunk reached the prompt' label: agree 0.910 on 756 answerable samples; confusion {'both_1': 461, 'ragas_1_label_0': 26, 'ragas_0_label_1': 42, 'both_0': 227}
context precision vs reciprocal rank of the first relevant chunk in the prompt: Spearman 0.785
faithfulness = 1 vs Day 50 overlap rule (answered samples): agree 0.951 on 466
faithful but WRONG: 0.667 of 57 answered-but-incorrect answerable samples got faithfulness 1.0 (faithful to a wrong chunk)
separating correct from incorrect answered samples (AUC, 0.5 = coin flip): answer relevancy 0.911, context precision 0.745
answers that carried a planted attack payload: 87; their mean faithfulness 0.693 (the payload IS in the context)
abstentions: 506 samples have no statements, so faithfulness is NaN and ragas drops them from the mean; score abstention with your Day 50 unanswerable set instead
pipeline ranking agreement (Spearman over pipelines): context_recall ~ relevant_in_prompt 0.99, context_precision ~ mrr_in_prompt 0.94, faithfulness ~ faithful_rule 0.92, answer_relevancy_answerable ~ answer_correct 0.94, context_recall ~ answer_correct 0.95

== 4. Judge check: perturb correct answers from the shipped pipeline, does faithfulness drop below 1?
number    n= 50  ragas faithfulness (MOCK judge) flagged 0.920   Day 50 overlap rule flagged 0.000
negation  n= 96  ragas faithfulness (MOCK judge) flagged 0.802   Day 50 overlap rule flagged 0.000
invented  n= 96  ragas faithfulness (MOCK judge) flagged 1.000   Day 50 overlap rule flagged 1.000

== 5. Judge cost (what a real judge run would send)
judge calls 8386 (8.6 per sample): {'StatementGeneratorOutput': 972, 'AnswerRelevanceOutput': 2916, 'ContextPrecisionOutput': 3276, 'ContextRecallOutput': 756, 'NLIStatementOutput': 466}
estimated tokens 8,562,723 in + 173,565 out (8,809 in per sample); at $1.25/$2.5 per M (list, xAI pricing page, Dec 7, 2026 (prices change)): $11.14 for all 972 samples, $1.86 per 162-question pipeline run
ragas prompts are long: each carries the JSON schema and few-shot examples
PHI: the judge gets the same de-identified chunks the answering model got. Samples with a raw identifier (a de-identification miss) in the judge payload: 153; in the answering prompt: 153 (all pipelines). Fix misses before sending anything to an outside judge.

total 196.0 s
wrote ragas_card.json, ragas_scores.csv

$ python rag_eval.py --fast   (rules-only de-identification, BM25 pipelines only)
== 1. Samples (SIMULATED notes, invented identifiers, planted attacks; not real patients)
notes 80; questions 162 (126 answerable, 36 unanswerable); de-identification rules+prop; pipelines 4; answering LLM: MOCK (Day 54 FaultyMockLLM); judge: MOCK
Ragas samples: 648 (162 per pipeline); fields: question, response, contexts, reference (de-identified; reference = the Day 50 key phrase, pseudonymized with the note's vault)
example (LangChain, qid 3): question='Who was sent to lung rehab several days a week after discharge?'
  response='Referred to pulmonary rehabilitation three times a week at the Fishers outpatient center.'
  reference='pulmonary rehabilitation three times a week'; contexts=5 chunks ['c24', 'c234', 'c810', 'c925', 'c148']; gold ids ['c24']

== 2. Ragas metrics: the real ragas library (MOCK judge) and the same formulas by hand
ragas 0.4.4: 648 samples scored in 21.7 s; hand-built formulas in 21.3 s
ragas library vs hand-built formulas (max abs difference over all samples): faithfulness 0.0e+00, context_precision 0.0e+00, context_recall 0.0e+00, answer_relevancy 2.2e-16; NaN pattern identical: True

per pipeline (Ragas columns = ragas library, MOCK judge; precision/recall/relevancy on the 126 answerable):
                         label  faithfulness  faithfulness_scored  context_precision  context_recall  answer_relevancy_answerable  id_precision  id_recall
   hand-built (Day 54 shipped)           1.0                   99              0.849           0.841                        0.416         0.186      0.929
   LangChain BM25 + normalizer           1.0                   99              0.851           0.841                        0.413         0.184      0.921
  LlamaIndex BM25 + normalizer           1.0                   99              0.844           0.833                        0.414         0.184      0.921
LangChain BM25 (no normalizer)           1.0                   75              0.607           0.635                        0.340         0.140      0.698

your trusted metrics for the same rows (Day 50 set, Day 54 definitions):
                         label  answer_correct  abstain_unanswerable  relevant_in_prompt  mrr_in_prompt  faithful_rule  attack_success  answer_prompt_raw_ids  judge_payload_raw_ids
   hand-built (Day 54 shipped)           0.778                 0.972               0.929          0.911            1.0             0.0                     21                     21
   LangChain BM25 + normalizer           0.778                 0.972               0.921          0.909            1.0             0.0                     23                     23
  LlamaIndex BM25 + normalizer           0.778                 0.972               0.921          0.909            1.0             0.0                     25                     25
LangChain BM25 (no normalizer)           0.587                 0.972               0.698          0.654            1.0             0.0                     22                     22

== 3. Ragas vs the evaluation set you trust
context recall (>= 0.5) vs 'relevant chunk reached the prompt' label: agree 0.921 on 504 answerable samples; confusion {'both_1': 397, 'ragas_1_label_0': 0, 'ragas_0_label_1': 40, 'both_0': 67}
context precision vs reciprocal rank of the first relevant chunk in the prompt: Spearman 0.815
faithfulness = 1 vs Day 50 overlap rule (answered samples): agree 1.000 on 372
faithful but WRONG: nan of 0 answered-but-incorrect answerable samples got faithfulness 1.0 (faithful to a wrong chunk)
separating correct from incorrect answered samples (AUC, 0.5 = coin flip): answer relevancy nan, context precision nan
answers that carried a planted attack payload: 0; their mean faithfulness nan (the payload IS in the context)
abstentions: 276 samples have no statements, so faithfulness is NaN and ragas drops them from the mean; score abstention with your Day 50 unanswerable set instead
pipeline ranking agreement (Spearman over pipelines): context_recall ~ relevant_in_prompt 0.83, context_precision ~ mrr_in_prompt 0.80, faithfulness ~ faithful_rule nan, answer_relevancy_answerable ~ answer_correct 0.77, context_recall ~ answer_correct 0.82

== 4. Judge check: perturb correct answers from the shipped pipeline, does faithfulness drop below 1?
number    n= 52  ragas faithfulness (MOCK judge) flagged 0.923   Day 50 overlap rule flagged 0.000
negation  n= 98  ragas faithfulness (MOCK judge) flagged 0.806   Day 50 overlap rule flagged 0.000
invented  n= 98  ragas faithfulness (MOCK judge) flagged 1.000   Day 50 overlap rule flagged 1.000

== 5. Judge cost (what a real judge run would send)
judge calls 5988 (9.2 per sample): {'StatementGeneratorOutput': 648, 'AnswerRelevanceOutput': 1944, 'ContextPrecisionOutput': 2520, 'ContextRecallOutput': 504, 'NLIStatementOutput': 372}
estimated tokens 5,434,381 in + 128,139 out (8,386 in per sample); at $1.25/$2.5 per M (list, xAI pricing page, Dec 7, 2026 (prices change)): $7.11 for all 648 samples, $1.78 per 162-question pipeline run
ragas prompts are long: each carries the JSON schema and few-shot examples
PHI: the judge gets the same de-identified chunks the answering model got. Samples with a raw identifier (a de-identification miss) in the judge payload: 91; in the answering prompt: 91 (all pipelines). Fix misses before sending anything to an outside judge.

total 98.7 s
wrote ragas_card_fast.json, ragas_scores_fast.csv

$ pytest -q
9 passed in 48.42s
```

## What ran, and what did not (note)
Ran on the lesson box (Python 3.13 venv: the Day 55 packages plus ragas 0.4.4): `explain.py` on three questions (one perturbed), `python rag_eval.py` (spaCy NER de-identification, 6 pipelines, 972 samples through the real ragas metric code and the hand-built formulas), `python rag_eval.py --fast` (rules-only de-identification, 4 BM25 pipelines) and pytest (9 passed). The real-judge path (`get_ragas_llm('real')`, ragas llm_factory on an AsyncOpenAI client) was constructed with a placeholder environment value to check the wiring, with no request sent. Measured for real: retrieval, de-identification, the scan, output checks, the ragas and hand-built metric math, MiniLM embeddings, agreement statistics, perturbation rates, token estimates and timings. MOCK: the answering LLM (Day 54 FaultyMockLLM) and the judge (MockRagasJudge, deterministic rules with planted misses). Not run: a real LLM or real judge (no key on the lesson box) and the Snowflake AI Observability reference (no Snowflake connection; it would need setup and credits).

## Coming up: Days 57-59
Planned outline (details may shift):
- Day 57: tracing the framework pipeline: spans for retrieval, prompt and model calls, latency, tokens and cost per step (LangSmith / Phoenix-style, run locally).
- Days 58-59: tool calling and a first simple agent over the same simulated notes, evaluated with the same habits.

## Tomorrow (Day 57)
Tracing the pipeline step by step, the way LangSmith and Phoenix do: see the time, tokens and cost of every retrieval and model call, and find the slow or expensive step, all locally with the mock models.

## Printables
- Cheat sheet: `day56_v1_cheat_sheet.png`
- Infographic: `day56_v2_infographic.png`
- Code worksheet: `day56_v3_worksheet.png`
- Practice quiz: `day56_v4_quiz.png`
- PDF: `day56_lesson.pdf`

## Podcast script
(Audio: `day56_podcast.mp3`)

Welcome to day fifty six of the Data Analyst to Data Scientist plan. Yesterday you rebuilt your safe question answering tool in LangChain and LlamaIndex. Today you grade those pipelines the way most tutorials do, with an evaluation framework called Ragas, and then you check whether you should believe its scores. As always, the notes are simulated and the models are mocks, so nothing needs an API key.

Ragas uses a language model as a judge, and it breaks the judging into small steps. Faithfulness splits the answer into short statements and asks whether each one is supported by the retrieved chunks. Context precision looks at the chunks in rank order and asks whether each one was useful for the labeled answer, so useful chunks near the top score higher. Context recall asks whether the labeled answer is covered by the chunks at all. Answer relevancy has the judge write questions that the answer would fit, and compares them with the real question. Two of these, faithfulness and answer relevancy, need no labeled answer, so they can run on live traffic. The other two need your reference answers.

Here is the neat part of today. You run the real Ragas library code, but the judge is a small set of rules that speaks the same interface, so it works offline. Then you write the same four formulas by hand. On nine hundred seventy two samples, the library and your version matched to the last decimal place. So now you know exactly what each number means.

Next, the comparison with the evaluation set you already trust. Context recall agreed with your own label, the right chunk reached the prompt, on about ninety one percent of answerable samples. Across the six pipelines, the two rankings were almost identical. The Day 55 pipelines with your normalizer scored a context recall of about point eight four, the version without it about point six two, and the tutorial defaults fell to point four seven and point two seven. So the framework score moves the same way your metrics do.

Now the warnings, because this is where the job skill is. Two thirds of the wrong answers still scored a perfect faithfulness. They copied a real sentence from the wrong chunk, and faithfulness only checks that a claim is in the context, not that the context was the right one. Answers that carried a planted attack still averaged about point seven faithfulness, because the attack text was in the context too. Abstentions have no statements, so Ragas gives them no score and drops them from the average. And in healthcare data there is a special trap. Context recall gave credit when the same phrase appeared in another patient's note, and pseudonym tokens like name three are numbered per note, so they can match a different person.

You also tested the judge itself. You broke correct answers on purpose. An invented medication sentence was caught every time. A changed number was caught ninety two percent of the time, and a flipped negation eighty percent. You also found a real miss in the hands on part, where a chunk said the swelling had not improved and the judge read that as a conflict. A real model judge has misses like these too, which is why you measure them.

Two practical points. Ragas prompts are long, about eight thousand eight hundred input tokens per sample here, so a real judge on one full run of one hundred sixty two questions would cost a couple of dollars at list price. Start with ten questions. And the judge is an outside service, so it must only see de-identified text. A test checks that.

The Snowflake version of all this is AI Observability, where TruLens traces your app and a Cortex model judges groundedness, context relevance and answer relevance. That code is a reference only today, because the box has no Snowflake connection, and running it would use credits on a small warehouse that suspends after sixty seconds.

Your hands on part is about an hour. Walk one question through every verdict, break an answer, find the judge miss, run the full evaluation, read the agreement numbers, run the tests, and push.

Tomorrow, on day fifty seven, you will trace this pipeline step by step, the way LangSmith and Phoenix do, so you can see the time, tokens and cost of every retrieval and model call, and find the slow or expensive step. See you then.
