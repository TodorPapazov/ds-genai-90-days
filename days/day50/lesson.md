# Day 50: Grounded answer generation over retrieved chunks: chunk-id citations, a Pydantic-validated structured answer with a repair retry, per-sentence support checks (token overlap and a local NLI model), abstention on unanswerable questions, correctness, citation precision, tokens, cost and latency on simulated discharge summaries

## Concept
Days 43-49 built retrieval: the Day 49 pipeline finds the chunks. Today an LLM writes the answer from those chunks and nothing else. Grounding prompt: every chunk goes into a context block with an id (<chunk id="c11" note="N001" section="MEDICATIONS">), and the rules say: at most 3 sentences, every sentence cites the ids it comes from, cite only ids you were given, copy numbers exactly, and an abstain rule: if the chunks do not hold the answer, return {"status": "not_found", "sentences": []}. Structured output validation: the reply is parsed into a Pydantic GroundedAnswer (status, sentences, citations shaped c123, extra keys forbidden), and the ids that were really in the prompt are passed as validation context, so a citation to a chunk that was never shown fails at once. An invalid reply gets one repair retry with the error; still invalid means fail closed (not_found). Citation and support checks: every cited id must exist in the context, every sentence must have a citation, and each sentence is tested against the chunk it cites: a deterministic token-overlap score and a local NLI cross-encoder (does the chunk entail the sentence?). Unsupported sentences are dropped; nothing left means not_found. Metrics: correctness against the gold fact, precision when answered, false abstain rate on answerable questions, correct not_found and hallucination rates on unanswerable questions, citation validity and precision, sentence support rate, tokens, USD and latency. Lesson-box run (80 simulated notes, 1144 chunks, 126 answerable + 36 unanswerable questions; Day 49 retrieval with MiniLM + cross-encoder; NLI deberta-v3-xsmall; a deterministic MOCK LLM): correct 0.675, precision when answered 0.98, false abstain 0.31, correct not_found 0.94, hallucinated 0.06. 16 of 162 first replies failed validation and one repair fixed all of them. NLI with the whole chunk as the premise falsely flagged 50 of 90 word-for-word sentences; scoring each premise sentence: 0. Without the abstain rule, hallucination rose to 0.92. With the gold chunk forced in, correct rose to 0.79: retrieval is the ceiling. The 2 hallucinations were faithful quotes that did not answer the question: supported is not the same as relevant. pytest: 20 passed. Caveats: the generator is an extractive mock with faults injected on purpose, tau was picked on odd qids, and the floors use the same questions. No real LLM and no Snowflake query was run. Next: Day 51, faithfulness and answer relevance at scale, LLM-as-judge vs rule checks.

## The answer path, step by step
| Step | What it does | What it catches | In the run |
| --- | --- | --- | --- |
| Grounding prompt | context block with chunk ids, cite rule, abstain rule, JSON only | answers from memory, missing citations | about 940 prompt tokens for 5 chunks |
| Parse + schema | Pydantic `GroundedAnswer`: status, 1-3 sentences, each with 1-3 ids `^c\d+$`, no extra keys | prose, no citation, bad id format, answered with nothing | 16 of 162 first replies invalid |
| Ids vs the prompt | validator reads `context={'allowed_ids': ...}` | citations to chunks that were never shown | first-reply validity 0.967, final 1.00 |
| Repair once, fail closed | send the error back once; still invalid = not_found | broken replies reaching the user | 16 repaired, 0 failed closed |
| Support check | token overlap >= 0.75 AND NLI entailment >= 0.5 (best premise sentence) per sentence | wrong chunk cited, invented sentences | caught 10 of 10, 0 false flags |
| Support filter | drop unsupported sentences; none left = not_found | unsupported text shown | unsupported shown: 0 |

## Metrics in the eval
- **Correct rate**: share of answerable questions answered with the gold fact (the planted key phrase) in the answer.
- **Precision when answered**: correct answers / answered answerable questions.
- **False abstain rate**: not_found on answerable questions. **Correct not_found rate**: not_found on unanswerable questions. **Hallucinated rate**: answered an unanswerable question.
- **Citation validity**: cited ids that exist in the context / all cited ids (first reply, before repair). **Sentence citation coverage**: sentences with at least one citation.
- **Citation precision**: (sentence, cited chunk) pairs where that chunk alone supports the sentence (token overlap >= 0.75).
- **Sentence support rate**: supported sentences / all sentences, before the filter.
- **Tokens, USD, latency**: per question; USD at the grok-4.3 list price in `llm_client.py`; retrieval and support check timed on CPU, real LLM latency not measured.

## Key numbers
- **Data:** 80 SIMULATED discharge summaries (Day 46 generator), 1144 section chunks; 126 answerable questions (Day 48 set, one planted fact each) + 36 unanswerable questions (absence of their key words checked in every note)
- **Retrieval context:** Day 49 full-router: MiniLM + BM25, RRF, cross-encoder rerank; gold chunk in the top 3 / 5 / 8: 0.77 / 0.79 / 0.83; retrieval p50 107 ms, p95 188 ms
- **Main run (k = 5, tau = 0.40):** correct 0.675 (85 of 126), precision when answered 0.977, false abstain 0.310; correct not_found 0.944 (34 of 36), hallucinated 0.056; abstain decision accuracy 0.747
- **Abstention threshold (2-fold):** tau picked on odd qids = 0.40; on even qids: correct 0.59, false abstain 0.38, correct not_found 0.94
- **Validation and repair:** 16 of 162 first replies invalid (first-try valid 0.901); 16 repaired by one retry, 0 failed closed; first-reply citation validity 0.967, sentence citation coverage 0.968; after the schema 1.00
- **Support checks:** 10 injected unsupported + 90 copied sentences: token overlap caught 10, flagged 0 clean; NLI whole-chunk premise caught 10, flagged 50; NLI best premise sentence caught 10, flagged 0; NLI p50 24 ms, p95 76 ms per answered question
- **Citation precision and support:** citation precision 0.900; sentence support rate before the filter 0.900; unsupported sentences shown 0
- **Ablations:** - abstain rule in prompt: correct 0.72, hallucinated 0.92; - repair retry: correct 0.56, hallucinated 0.06; - support filter: correct 0.72, hallucinated 0.06; k=3 chunks: correct 0.65, hallucinated 0.08; k=8 chunks: correct 0.71, hallucinated 0.08; oracle context (gold chunk first): correct 0.79, hallucinated 0.06; numpy retrieval (ci-numpy): correct 0.66, hallucinated 0.14
- **Failures (main run):** 43 questions: retrieval miss: gold chunk not in the top 5 26; had the gold chunk, abstained 8; right sentence, wrong chunk cited (injected); support check removed it 6; unanswerable, but answered from a topic match 2; had the gold chunk, answered with the wrong sentence 1
- **Tokens, cost, latency:** about 940 prompt + 29 completion tokens per question (MOCK estimates, 4 chars per token); $1.25 per 1,000 questions for the answer step, $1.58 with the Day 49 retrieval LLM steps (grok-4.3 list price); real LLM latency NOT measured
- **Regression floors (pytest):** ship: correct >= 0.64, correct not_found >= 0.88, false abstain <= 0.34, hallucinated <= 0.12, citation precision >= 0.87, unsupported shown = 0; ci-numpy: correct >= 0.62, hallucinated <= 0.2; 20 tests passed
- **Snowflake estimate (not run):** about 157,104 tokens for 162 questions with COMPLETE llama3.1-8b, about 0.021 AI credits; re-embedding chunks about 0.003 AI credits; plus X-Small warehouse time (AUTO_SUSPEND = 60)

## Ablations (change ONE thing from the main run)

| Change | correct | false abstain | correct not_found | hallucinated | citation precision | unsupported shown | prompt tokens | USD per 1k |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| main run (k=5) | 0.675 | 0.310 | 0.944 | 0.056 | 0.900 | 0 | 940 | 1.249 |
| - abstain rule in prompt | 0.722 | 0.071 | 0.083 | 0.917 | 0.895 | 0 | 908 | 1.237 |
| - repair retry | 0.563 | 0.421 | 0.944 | 0.056 | 0.884 | 0 | 846 | 1.122 |
| - support filter | 0.722 | 0.262 | 0.944 | 0.056 | 0.900 | 10 | 940 | 1.249 |
| k=3 chunks | 0.651 | 0.317 | 0.917 | 0.083 | 0.902 | 0 | 673 | 0.914 |
| k=8 chunks | 0.706 | 0.286 | 0.917 | 0.083 | 0.894 | 0 | 1349 | 1.762 |
| oracle context (gold chunk first) | 0.786 | 0.190 | 0.944 | 0.056 | 0.875 | 0 | 960 | 1.284 |
| numpy retrieval (ci-numpy) | 0.659 | 0.333 | 0.861 | 0.139 | 0.891 | 0 | 864 | 1.152 |

## Failure table (main run, first 14)

| qid | kind | type | question | reason | answer |
| --- | --- | --- | --- | --- | --- |
| 1 | answerable | semantic | Which patient had the water pill dose raised to twice a day for leg swelling that would not go down? | had the gold chunk, abstained | Not found in the retrieved notes. |
| 6 | answerable | semantic | highest lactic acid level during the septic shock admission | had the gold chunk, abstained | Not found in the retrieved notes. |
| 8 | answerable | semantic | long acting insulin dose at night for the patient admitted with ketoacidosis | retrieval miss: gold chunk not in the top 5 | Not found in the retrieved notes. |
| 10 | answerable | semantic | stroke patient who had trouble getting words out | retrieval miss: gold chunk not in the top 5 | Not found in the retrieved notes. |
| 11 | answerable | semantic | When can the stroke patient move from thickened drinks to regular liquids? | retrieval miss: gold chunk not in the top 5 | Not found in the retrieved notes. |
| 12 | answerable | semantic | Which atrial fibrillation patient had aspirin discontinued when the blood thinner was started? | retrieval miss: gold chunk not in the top 5 | Not found in the retrieved notes. |
| 16 | answerable | semantic | steroid burst length for the emphysema exacerbation | retrieval miss: gold chunk not in the top 5 | Not found in the retrieved notes. |
| 17 | answerable | semantic | When did the COPD patient stop smoking cigarettes? | retrieval miss: gold chunk not in the top 5 | Not found in the retrieved notes. |
| 18 | answerable | semantic | pneumonia with fluid around the lung on imaging | retrieval miss: gold chunk not in the top 5 | Not found in the retrieved notes. |
| 22 | answerable | semantic | clot busting drug given how long after the stroke symptoms started | had the gold chunk, abstained | Not found in the retrieved notes. |
| 25 | answerable | semantic | bone thinning treated with a bisphosphonate | retrieval miss: gold chunk not in the top 5 | Not found in the retrieved notes. |
| 26 | answerable | semantic | fall prevention changes to the house | retrieval miss: gold chunk not in the top 5 | Not found in the retrieved notes. |
| 27 | answerable | semantic | switch from the ACE inhibitor to Entresto and the waiting period | retrieval miss: gold chunk not in the top 5 | Not found in the retrieved notes. |
| 28 | answerable | semantic | noninvasive ventilation for CO2 retention, how long | retrieval miss: gold chunk not in the top 5 | Not found in the retrieved notes. |

Hallucinated unanswerable answers (all of them):

- q129: Which patient goes to dialysis three times a week? -> Referred to pulmonary rehabilitation three times a week at the Fishers outpatient center. [c24]
- q130: What was the hemoglobin A1c of the patient who ran out of insulin? -> Ran out of insulin four days before admission because of a pharmacy insurance problem. [c60]

Each one is a word-for-word quote with the right chunk id, so the support check passes it. Support asks 'does the chunk say this?', not 'does this answer the question?'. Day 51 adds answer-level checks.

## Why it matters for healthcare data science jobs
Teams that put an LLM in front of clinical or operational documents are asked the same questions every time: where did this answer come from, what happens when the documents do not say, and how do you know it is not making things up? Chunk-id citations, schema validation, a fail-closed policy, per-sentence support checks and an eval set that includes unanswerable questions are the standard answers. After you run it yourself, you can honestly say you built and evaluated a grounded, cited answer step on top of a retrieval pipeline, with Pydantic validation, abstention metrics, support checks with a local NLI model and pytest regression gates, on simulated clinical-style data with a mock LLM. It is a learning project, not production experience.

## Docs checked
- Pydantic v2 validation context (`model_validate_json(..., context=...)`, `ValidationInfo.context`), `Annotated` constraints, `ConfigDict(extra='forbid')` (pydantic 2.14.3 on the lesson box): https://docs.pydantic.dev/latest/concepts/validators/
- NLI cross-encoder `cross-encoder/nli-deberta-v3-xsmall` (labels contradiction, entailment, neutral, read from the model config at run time): https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall
- Snowflake COMPLETE (SNOWFLAKE.CORTEX), checked Dec 5, 2026: options object with temperature, max_tokens and response_format; legacy page says it will be deprecated by the end of 2026: https://docs.snowflake.com/en/sql-reference/functions/complete-snowflake-cortex
- AI_COMPLETE structured outputs (response_format as its own argument; OpenAI models need additionalProperties false and full required lists): https://docs.snowflake.com/en/sql-reference/functions/ai_complete-structured-outputs
- Snowflake Service Consumption Table, effective Nov 20, 2026 (AI_COMPLETE llama3.1-8b 0.132 AI credits per 1M tokens; arctic-embed-m-v1.5 0.03; Cortex Search serving 6.3 per GB-month), as checked for Day 49: https://www.snowflake.com/legal-files/CreditConsumptionTable.pdf
- xAI price in llm_client.py (grok-4.3, $1.25 / $2.50 per 1M tokens) was checked Nov 24, 2026 on Day 41; override with LLM_PRICE_IN_PER_M / LLM_PRICE_OUT_PER_M.
- Versions on the lesson box: numpy 2.5.5, pandas 3.0.6, pydantic 2.14.3, matplotlib 3.11.2, sentence-transformers 6.3.0, torch 2.15.0 (CPU), pytest 9.2.0, Python 3.13.
- Uncertain: credit rates and model lists change, check the consumption table before running. Token counts are estimates (4 characters per token) from mock replies. CPU latency varies run to run on a shared machine. The Snowflake SQL and Python were not run.

## Hands-on (60-90 min)
- [ ] pip install -r requirements.txt in conda env ds90. Copy the Day 50 exercise files, including tests/, .gitignore, answer_thresholds.json and pipeline_card.json, into day50/. Optional: pip install sentence-transformers.
- [ ] python queries50.py. Open day50_queries.csv: how many questions are unanswerable, and how does build() prove they are?
- [ ] Read answer_schema.py (snippet 1). In Python, validate a reply that cites c99 with context={'allowed_ids': {'c12'}} and read the error. Then try one with no citation.
- [ ] Read grounding.py (snippet 2): build_messages(), the MOCK, Generator (validate, repair once, fail closed) and support_check(). Print one full prompt.
- [ ] python day50_grounded_eval.py --fast (numpy only, seconds). Write down correct, correct not_found and hallucinated.
- [ ] Full run: python day50_grounded_eval.py (about 1 minute on CPU). Section 4: which tau was picked on odd qids, and how did it hold up on even qids?
- [ ] Section 6: which injected faults does Pydantic catch, and which pass validation? How many repairs, how many failed closed?
- [ ] Section 7: support checks. Why did NLI with the whole chunk as the premise flag so many copied sentences, and what fixed it?
- [ ] Section 8 ablations: what happens to hallucination without the abstain rule? What does the oracle-context row tell you?
- [ ] Section 10: open failure_analysis.csv. Read the hallucinated unanswerable answers. Why did the support check pass them?
- [ ] pytest -q (20 passed). Then set max_hallucinated to 0.0 for ci-numpy in answer_thresholds.json, rerun, watch it fail, and revert.
- [ ] Your turn: add 3 near-miss questions to UNANSWERABLE in queries50.py (a real patient, a detail the note never states). Do they fool the mock?
- [ ] Optional: put a key in LLM_API_KEY (shell only) and run --llm real. Optional, Snowsight: snowflake_cortex_grounded_answer_note.md on DS90_XS (X-Small, auto-suspend 60).
- [ ] Fill in 'My results' in day50/README.md, check git status (no results_*.csv, no llm_cache_*.json, no keys), then commit and push (snippet 8).

## Code
Exercise files: `exercise/answer_schema.py`, `exercise/grounding.py`, `exercise/queries50.py`, `exercise/day50_grounded_eval.py`, `exercise/tests/test_grounding.py`, `exercise/answer_thresholds.json`, `exercise/answer_card.json`, `exercise/failure_analysis.csv`, `exercise/eval_card.json`, `exercise/pipeline_card.json`, `exercise/pipeline.py`, `exercise/pipeline_config.py`, `exercise/eval_harness.py`, `exercise/queries_gen.py`, `exercise/query_transform.py`, `exercise/llm_client.py`, `exercise/hybrid.py`, `exercise/notes_gen.py`, `exercise/chunking.py`, `exercise/retrieval_eval.py`, `exercise/embedders.py`, `exercise/discharge_notes.csv`, `exercise/day50_queries.csv`, `exercise/pytest.ini`, `exercise/requirements.txt`, `exercise/snowflake_cortex_grounded_answer_note.md`, `exercise/.gitignore`, `exercise/run_output.txt`, `exercise/README.md`. The Day 41-49 generator, chunker, relevance rule, embedders, BM25, RRF, rerankers, LLM client, query transforms and pipeline are reused unchanged and included in the exercise folder and the zip.

### 1. The grounded answer as a Pydantic schema, validated against the ids in the prompt (answer_schema.py)
```python
# Day 50: the grounded answer is a Pydantic schema, validated in two layers.
#   1. Shape: status is "answered" or "not_found"; every sentence has 1 to 3 citation ids that look like c123;
#      "answered" needs at least one sentence, "not_found" must have none; unknown keys are rejected.
#   2. Against THIS prompt: every cited id must be one of the chunk ids that was in the context block.
#      The allowed ids arrive through Pydantic's validation context:
#      GroundedAnswer.model_validate_json(text, context={"allowed_ids": {"c12", "c40"}})
# Also: the answer card and the regression thresholds for pytest (same idea as the Day 49 pipeline card).
from datetime import date
from typing import Annotated, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

ChunkId = Annotated[str, Field(pattern=r"^c\d+$")]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Sentence(Strict):
    text: str = Field(min_length=3, max_length=400)
    citations: list[ChunkId] = Field(min_length=1, max_length=3)   # no citation -> invalid

    @field_validator("citations")
    @classmethod
    def cited_ids_are_in_the_context(cls, v, info: ValidationInfo):
        allowed = (info.context or {}).get("allowed_ids")
        if allowed is not None:
            missing = [c for c in v if c not in allowed]
            if missing:
                raise ValueError(f"cited ids not in the context: {missing}")
        return list(dict.fromkeys(v))   # drop duplicate ids, keep order


class GroundedAnswer(Strict):
    status: Literal["answered", "not_found"]
    sentences: list[Sentence] = Field(default_factory=list, max_length=3)

    @model_validator(mode="after")
    def status_matches_sentences(self):
        if self.status == "answered" and not self.sentences:
            raise ValueError("status 'answered' needs at least one sentence")
        if self.status == "not_found" and self.sentences:
            raise ValueError("status 'not_found' must have no sentences")
        return self

    def cited_ids(self):
        return list(dict.fromkeys(c for s in self.sentences for c in s.citations))

    def render(self):
        if self.status == "not_found":
            return "Not found in the retrieved notes."
        return " ".join(f"{s.text} [{', '.join(s.citations)}]" for s in self.sentences)


class AnswerThresholds(Strict):
    config: str
    retrieval: str
    support: Literal["overlap", "nli", "both"]
    k: int = Field(ge=1, le=20)
    tau: float = Field(ge=0, le=1)
    min_correct_rate: float = Field(ge=0, le=1)
    min_correct_not_found: float = Field(ge=0, le=1)
    max_false_abstain: float = Field(ge=0, le=1)
    max_hallucinated: float = Field(ge=0, le=1)
    min_citation_precision: float = Field(ge=0, le=1)
    max_unsupported_kept: int = Field(ge=0)


class AnswerMetrics(Strict):
    n_answerable: int
    n_unanswerable: int
    correct_rate: float
    precision_when_answered: float
    false_abstain_rate: float
    correct_not_found_rate: float
    hallucinated_rate: float
    raw_citation_validity: float
    raw_sentence_citation_coverage: float
    citation_precision: float
    sentence_support_rate_before_filter: float
    unsupported_kept: int
    prompt_tokens_mean: float
    completion_tokens_mean: float
    usd_per_1k_questions: float


class AnswerCard(Strict):
    card_version: Literal["1.0"] = "1.0"
    created: date
    purpose: str
    retrieval_config: str
    generator: str
    support_check: str
    k: int
    tau: float
    data: str
    metrics: AnswerMetrics
    thresholds: list[AnswerThresholds]
    known_failures: list[str]
    caveats: list[str] = Field(min_length=1)
    not_run: list[str]
```

### 2. Grounding prompt, MOCK LLM, validate + repair + fail closed, citation and support checks (grounding.py)
```python
# Day 50: grounded answer generation over retrieved chunks.
#   prompt      a context block of chunks with ids (c123), rules to cite every sentence and to abstain ("not_found")
#   generator   a deterministic MOCK LLM by default (offline, no key), or a real OpenAI-compatible API (--llm real)
#   validate    Pydantic GroundedAnswer with the allowed ids as validation context; ONE repair retry with the error,
#               then FAIL CLOSED (not_found) if it is still invalid
#   check       per-sentence support: token overlap with the cited chunks (deterministic) and, if installed, a local
#               NLI cross-encoder (premise = cited chunk, hypothesis = sentence); unsupported sentences are dropped,
#               and an answer with no supported sentence becomes not_found
import hashlib, json, os, re, time, zlib
import numpy as np
from pydantic import ValidationError
import query_transform as T
from answer_schema import GroundedAnswer
from chunking import HEADER
from hybrid import bm25_tokens

# ---- 1. the grounding prompt (the same text goes to the mock and to a real LLM) ----------------------------------
SYSTEM = ("You answer questions about SIMULATED hospital discharge summaries for a clinical data team. Use ONLY the "
          "context chunks in the user message. Do not use outside medical knowledge, and do not guess.")
RULES = ("RULES:\n"
         "1. Answer in at most 3 short sentences. Every sentence must be supported by the chunks.\n"
         "2. Every sentence gets a \"citations\" list with the id(s) of the chunk(s) it comes from, for example [\"c12\"].\n"
         "3. Cite only ids that appear in the context. Never invent an id.\n"
         "4. Copy numbers, doses, units and drug names exactly as written in the chunk.\n")
ABSTAIN = ("5. ABSTAIN RULE: if the chunks do not contain the answer, return {\"status\": \"not_found\", \"sentences\": []}. "
           "A chunk about the same topic that does not answer the question is NOT enough.\n")
FORMAT = ('Return JSON only, no prose: {"status": "answered" or "not_found", '
          '"sentences": [{"text": "...", "citations": ["c12"]}]}')


def context_block(chunks):
    """chunks: dicts with id, note_id, section, text. Ids are what the model cites; note and section help it read."""
    return "\n".join(f'<chunk id="{c["id"]}" note="N{int(c["note_id"]):03d}" section="{c["section"]}">\n{c["text"].strip()}\n</chunk>'
                     for c in chunks)


def build_messages(question, chunks, abstain=True):
    user = (f"TASK: GROUNDED_ANSWER\n<context>\n{context_block(chunks)}\n</context>\n{RULES}{ABSTAIN if abstain else ''}"
            f"{FORMAT}\n<question>{question}</question>")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def repair_message(error):
    return {"role": "user", "content": f"REPAIR: your last reply failed validation: {error}. Fix it and return the corrected JSON only."}


def est_tokens(text):
    return max(1, round(len(text) / 4))  # about 4 characters per token in English


# ---- 2. the MOCK grounded LLM ------------------------------------------------------------------------------------
CHUNK_RE = re.compile(r'<chunk id="(c\d+)" note="N(\d+)" section="([A-Z_]+)">\n(.*?)\n</chunk>', re.S)
UNSUPPORTED = ["The patient was readmitted within 30 days.", "A repeat echocardiogram was scheduled for next month.",
               "Blood cultures were still positive on the day of discharge.", "The family declined home health services.",
               "The dose was doubled again at the first clinic visit."]
FAULTS = {0: "bad_id", 1: "no_citation", 2: "wrong_chunk", 3: "unsupported_extra", 4: "not_json"}


def sentences_of(text):
    """Chunk text -> sentences: split on . ! ? and line breaks; drop header lines like 'PLAN:' and bullet dashes."""
    out = []
    for line in text.split("\n"):
        line = line.strip()
        if not line or HEADER.fullmatch(line):
            continue
        line = re.sub(r"^-\s*", "", line)
        out += [s.strip() for s in re.split(r"(?<=[.!?])\s+", line) if len(s.strip()) > 3]
    return out


class MockGroundedLLM:
    """NOT a language model. Deterministic and offline, with the chat-completions response shape.
    It reads the context block and the question from the prompt, scores every sentence of every chunk by how much of
    the question it covers (IDF-weighted share of question words, using the Day 48 mock glossary to map lay words and
    shorthand to clinical words), and copies the best sentence with the id of its chunk (an EXTRACTIVE answer).
    If the prompt has the ABSTAIN RULE and the best coverage is below tau, it returns not_found.
    Faults on purpose, so the checks have something to catch: for about 1 question in `fault_every / 5` (chosen by a
    hash of the question) it cites an id that is not in the context, leaves a sentence uncited, cites the wrong chunk,
    adds an unsupported sentence, or replies in prose instead of JSON. A REPAIR message gets a clean answer."""
    name = "mock"
    model = "mock-grounded-llm"

    def __init__(self, tau=0.5, fault_every=25, max_sentences=2):
        self.tau, self.fault_every, self.max_sentences = tau, fault_every, max_sentences
        self.calls, self.last = 0, {}

    def fault_for(self, question):
        return FAULTS.get(zlib.crc32(question.encode()) % self.fault_every) if self.fault_every else None

    @staticmethod
    def score(question, cands, note_of=None):
        """cands: list of (chunk_id, sentence). Returns coverage per candidate in [0, 1]: the IDF-weighted share of
        question words found in the sentence (full weight) or elsewhere in the same note's chunks (half weight).
        IDF is computed over the context sentences only (the mock sees nothing else)."""
        docs = [set(bm25_tokens(s)) for _, s in cands]
        note_of = note_of or {}
        note_words = {}
        for (cid, _), d in zip(cands, docs):
            note_words.setdefault(note_of.get(cid, cid), set()).update(d)
        n = len(docs)
        df = {}
        for d in docs:
            for t in d:
                df[t] = df.get(t, 0) + 1
        base = T.normalize(question)
        variants = [set(bm25_tokens(base)), set(bm25_tokens(T.to_clinical(base)))]
        out = []
        for (cid, _), d in zip(cands, docs):
            nw = note_words[note_of.get(cid, cid)]
            best = 0.0
            for v in variants:
                if not v:
                    continue
                w = {t: np.log(1 + n / (1 + df.get(t, 0))) for t in v}
                got = sum(w[t] * (1.0 if t in d else 0.5 if t in nw else 0.0) for t in v)
                best = max(best, got / sum(w.values()))
            out.append(best)
        return np.array(out)

    def answer(self, prompt, repair=False):
        q = re.search(r"<question>(.*?)</question>", prompt, re.S).group(1)
        chunks = CHUNK_RE.findall(prompt)
        cands = [(cid, s) for cid, _, _, text in chunks for s in sentences_of(text)]
        fault = None if repair else self.fault_for(q)
        self.last = {"fault": fault, "bad_sentences": []}
        if not cands:
            return json.dumps({"status": "not_found", "sentences": []})
        note_of = {cid: note for cid, note, _, _ in chunks}
        cov = self.score(q, cands, note_of)
        self.last["best_coverage"] = float(cov.max())
        order = np.argsort(-cov, kind="stable")
        best = cov[order[0]]
        if "ABSTAIN RULE" in prompt and best < self.tau:
            return "I could not find this in the notes." if fault == "not_json" else json.dumps({"status": "not_found", "sentences": []})
        picked = [order[0]]
        for j in order[1:]:
            if len(picked) >= self.max_sentences or cov[j] < max(self.tau, 0.9 * best):
                break
            if cands[j][1] != cands[order[0]][1]:
                picked.append(j)
        sents = [{"text": cands[j][1], "citations": [cands[j][0]]} for j in picked]
        ids = [c[0] for c in chunks]
        k = zlib.crc32(q.encode()) % len(UNSUPPORTED)
        if fault == "bad_id":
            sents[0]["citations"] = ["c99999"]
        elif fault == "no_citation":
            sents.append({"text": UNSUPPORTED[k], "citations": []})
        elif fault == "wrong_chunk":
            other = [i for i in ids if i != sents[0]["citations"][0]]
            if other:
                sents[0]["citations"] = [other[0]]
                self.last["bad_sentences"].append(sents[0]["text"])
        elif fault == "unsupported_extra":
            sents.append({"text": UNSUPPORTED[k], "citations": [sents[0]["citations"][0]]})
            self.last["bad_sentences"].append(UNSUPPORTED[k])
        elif fault == "not_json":
            return "Based on the notes: " + " ".join(s["text"] for s in sents)
        return json.dumps({"status": "answered", "sentences": sents[:3]})

    def chat(self, messages, model=None, temperature=0.0, max_tokens=400, response_format=None, timeout=30):
        self.calls += 1
        prompt = "\n".join(m["content"] for m in messages)
        content = self.answer(prompt, repair="REPAIR:" in messages[-1]["content"])
        p, c = est_tokens(prompt) + 4 * len(messages), est_tokens(content)
        return {"id": f"mock-{self.calls}", "object": "chat.completion", "model": self.model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}}


def get_llm(kind="mock", tau=0.5):
    if kind == "mock":
        return MockGroundedLLM(tau=tau)
    import llm_client
    key = llm_client.api_key()
    if not key:
        raise SystemExit("No LLM_API_KEY / XAI_API_KEY in the environment. Run with --llm mock (the default).")
    c = llm_client.RealClient(key)
    c.model = llm_client.MODEL
    return c


# ---- 3. parse + validate, with one repair retry ------------------------------------------------------------------
def short_error(e):
    if isinstance(e, ValidationError):
        er = e.errors()[0]
        return f"{'.'.join(str(x) for x in er['loc']) or 'answer'}: {er['msg']}"
    return str(e)


def parse_answer(content, allowed_ids):
    """Reply text -> (GroundedAnswer or None, error or None). The JSON object is cut out of any surrounding prose."""
    m = re.search(r"\{.*\}", content or "", re.S)
    if not m:
        return None, "no JSON object in the reply"
    try:
        return GroundedAnswer.model_validate_json(m.group(0), context={"allowed_ids": set(allowed_ids)}), None
    except ValidationError as e:
        return None, short_error(e)


def raw_citation_stats(content, allowed_ids):
    """Citation checks on the FIRST reply, before any repair: how many cited ids exist, how many sentences cite."""
    m = re.search(r"\{.*\}", content or "", re.S)
    try:
        d = json.loads(m.group(0)) if m else None
        sents = d.get("sentences", []) if isinstance(d, dict) else []
    except ValueError:
        d, sents = None, []
    cited = [c for s in sents if isinstance(s, dict) for c in (s.get("citations") or [])]
    return {"raw_json": d is not None, "raw_n_sent": len(sents), "raw_n_sent_cited": sum(bool(s.get("citations")) for s in sents if isinstance(s, dict)),
            "raw_n_cited": len(cited), "raw_n_valid": sum(c in allowed_ids for c in cited)}


class Generator:
    """One grounded answer per (question, context): prompt -> LLM -> validate -> one repair -> fail closed.
    Real-API replies are cached in llm_cache_grounded_real.json (git-ignored)."""

    def __init__(self, llm, abstain=True, repair=True, cache_path=None):
        self.llm, self.abstain, self.repair = llm, abstain, repair
        self.cache_path = cache_path
        self.cache = json.load(open(cache_path)) if cache_path and os.path.exists(cache_path) else {}

    def _call(self, messages):
        key = hashlib.sha1(json.dumps(messages).encode()).hexdigest()
        if self.llm.name != "mock" and key in self.cache:
            return self.cache[key], 0.0
        t0 = time.perf_counter()
        if self.llm.name == "mock":
            r = self.llm.chat(messages)
        else:
            import llm_client
            r = llm_client.chat_with_retries(self.llm, messages, max_tokens=400, response_format={"type": "json_object"})
            self.cache[key] = {"choices": r["choices"], "usage": r.get("usage", {})}
        return r, (time.perf_counter() - t0) * 1000

    def __call__(self, question, chunks):
        ids = [c["id"] for c in chunks]
        msgs = build_messages(question, chunks, self.abstain)
        r, ms = self._call(msgs)
        content = r["choices"][0]["message"]["content"] or ""
        meta = dict(getattr(self.llm, "last", {}) or {})
        pt, ct = r.get("usage", {}).get("prompt_tokens", 0), r.get("usage", {}).get("completion_tokens", 0)
        out = {"first_reply": content, **raw_citation_stats(content, set(ids)), "fault": meta.get("fault"),
               "bad_sentences": meta.get("bad_sentences", []), "attempts": 1, "repaired": False, "failed_closed": False}
        ans, err = parse_answer(content, ids)
        out["first_error"] = err
        if ans is None and self.repair:
            r2, ms2 = self._call(msgs + [{"role": "assistant", "content": content}, repair_message(err)])
            content2 = r2["choices"][0]["message"]["content"] or ""
            pt += r2.get("usage", {}).get("prompt_tokens", 0)
            ct += r2.get("usage", {}).get("completion_tokens", 0)
            ms += ms2
            out["attempts"] = 2
            ans, err2 = parse_answer(content2, ids)
            out["repaired"] = ans is not None
        if ans is None:   # FAIL CLOSED: an answer we cannot validate is never shown
            ans, out["failed_closed"] = GroundedAnswer(status="not_found"), True
        out.update({"answer": ans, "prompt_tokens": pt, "completion_tokens": ct, "gen_ms": ms})
        return out

    def save(self):
        if self.cache_path and self.llm.name != "mock":
            json.dump(self.cache, open(self.cache_path, "w"), indent=0)


# ---- 4. citation and support checks ------------------------------------------------------------------------------
def citation_check(answer: GroundedAnswer, allowed_ids):
    """Rule checks you can run on ANY answer: share of cited ids that exist, share of sentences with a citation."""
    cited = [c for s in answer.sentences for c in s.citations]
    return {"n_cited": len(cited), "valid_rate": (sum(c in allowed_ids for c in cited) / len(cited)) if cited else 1.0,
            "sentence_coverage": (sum(bool(s.citations) for s in answer.sentences) / len(answer.sentences)) if answer.sentences else 1.0}


def overlap_support(sentence, texts):
    """Deterministic support score: share of the sentence's content words (and numbers) found in the cited chunk text.
    Cheap and transparent; it cannot see negation or a changed relation between the same words."""
    s = set(bm25_tokens(sentence))
    if not s:
        return 0.0
    d = set(t for x in texts for t in bm25_tokens(x))
    return len(s & d) / len(s)


class NLISupport:
    """Local NLI cross-encoder: does the premise (cited chunk) ENTAIL the hypothesis (answer sentence)?
    cross-encoder/nli-deberta-v3-xsmall, about 70M parameters, CPU. Results are cached per pair."""

    def __init__(self, model="cross-encoder/nli-deberta-v3-xsmall"):
        from sentence_transformers import CrossEncoder
        self.m = CrossEncoder(model, device="cpu")
        lab = {v.lower(): int(k) for k, v in self.m.config.id2label.items()}
        self.ent = lab["entailment"]
        self.name, self.cache = model, {}

    def entail(self, pairs):
        todo = [p for p in dict.fromkeys(pairs) if p not in self.cache]
        if todo:
            logits = np.asarray(self.m.predict(todo, batch_size=16, show_progress_bar=False), dtype=float)
            e = np.exp(logits - logits.max(axis=1, keepdims=True))
            prob = e / e.sum(axis=1, keepdims=True)
            for p, pr in zip(todo, prob[:, self.ent]):
                self.cache[p] = float(pr)
        return [self.cache[p] for p in pairs]


OVERLAP_MIN, NLI_MIN = 0.75, 0.5


def support_check(answer, chunk_text, mode="overlap", nli=None):
    """Per sentence: overlap score, NLI entailment (if available) and the decision under `mode`
    (overlap | nli | both). Also per (sentence, cited chunk) pair, for citation precision.
    NLI premise granularity: each SENTENCE of the cited chunk(s), keep the max entailment ("nli"). The whole chunk as one
    premise is also scored ("nli_chunk") to show why sentence level is used: long premises dilute entailment."""
    rows, sent_pairs, chunk_pairs, owner = [], [], [], []
    for i, s in enumerate(answer.sentences):
        texts = [chunk_text[c] for c in s.citations]
        rows.append({"text": s.text, "citations": s.citations, "overlap": overlap_support(s.text, texts)})
        chunk_pairs.append(("\n".join(texts), s.text))
        for t in texts:
            for p in sentences_of(t):
                sent_pairs.append((p, s.text)); owner.append(i)
    t0 = time.perf_counter()
    if nli is not None and rows:
        probs = nli.entail(sent_pairs)
        for r in rows:
            r["nli"] = 0.0
        for i, p in zip(owner, probs):
            rows[i]["nli"] = max(rows[i]["nli"], p)
    nli_ms = (time.perf_counter() - t0) * 1000
    if nli is not None and rows:
        for r, p in zip(rows, nli.entail(chunk_pairs)):   # comparison only, not used in the decision, not timed
            r["nli_chunk"] = p
    for r in rows:
        ok_o = r["overlap"] >= OVERLAP_MIN
        ok_n = r.get("nli", 0.0) >= NLI_MIN
        r["supported"] = ok_o if mode == "overlap" or "nli" not in r else (ok_n if mode == "nli" else ok_o and ok_n)
        r["pair_supported"] = [overlap_support(r["text"], [chunk_text[c]]) >= OVERLAP_MIN for c in r["citations"]]
    return rows, nli_ms


def keep_supported(answer, rows):
    """Drop unsupported sentences. Nothing left -> not_found (the system abstains even if the model did not)."""
    kept = [s for s, r in zip(answer.sentences, rows) if r["supported"]]
    if answer.status == "answered" and not kept:
        return GroundedAnswer(status="not_found")
    return GroundedAnswer(status=answer.status, sentences=kept)
```

### 3. Unanswerable questions with a verified label (queries50.py)
```python
# Day 50: the Day 49 question set (126 answerable, one planted fact each) + 36 UNANSWERABLE questions.
# An unanswerable question asks for something that is in NONE of the 80 simulated notes. Each one lists the words
# that would have to appear for it to be answerable, and build() checks that none of them appear in any note, so
# the "not found" label is verified, not assumed. Some are far from the notes (dialysis), some are NEAR MISSES that
# share topic words with real notes (home oxygen for a COPD patient, CPAP for the sleep apnea patient).
#   python queries50.py   -> discharge_notes.csv, day50_queries.csv
import re
import pandas as pd
from queries_gen import build as build49

UNANSWERABLE = [  # (qtype, question, absent patterns)
    ("plain", "Which patient was started on warfarin for a mechanical heart valve?", [r"warfarin", r"mechanical", r"valve"]),
    ("plain", "Who had a kidney transplant and needed tacrolimus levels checked?", [r"transplant", r"tacrolimus"]),
    ("plain", "Which patient goes to dialysis three times a week?", [r"dialysis"]),
    ("plain", "What was the hemoglobin A1c of the patient who ran out of insulin?", [r"a1c"]),
    ("plain", "Which heart failure patient had a pacemaker placed?", [r"pacemaker"]),
    ("plain", "Who received a blood transfusion for low hemoglobin?", [r"transfus"]),
    ("plain", "Which stroke patient had a seizure and was started on levetiracetam?", [r"seizure", r"levetiracetam"]),
    ("plain", "What chemotherapy was the patient receiving for cancer?", [r"chemo", r"cancer"]),
    ("plain", "Which patient was pregnant at the time of admission?", [r"pregnan"]),
    ("plain", "Who was discharged to a skilled nursing facility instead of home?", [r"skilled nursing", r"nursing facility", r"nursing home"]),
    ("plain", "Which patient was intubated in the ICU?", [r"intubat", r"ventilat"]),
    ("plain", "What was the code status, DNR or full code?", [r"code status", r"\bdnr\b", r"full code"]),
    ("plain", "Which patient was referred to hospice care?", [r"hospice"]),
    ("plain", "Who had a colonoscopy during the hospital stay?", [r"colonoscopy"]),
    ("plain", "Which COPD patient was set up with home oxygen?", [r"home oxygen", r"oxygen at home", r"home o2"]),
    ("plain", "Which patient has a shellfish allergy?", [r"shellfish"]),
    ("plain", "Which patient needed a Spanish interpreter?", [r"interpreter", r"spanish"]),
    ("plain", "Who had a cardiac catheterization with a stent?", [r"stent", r"catheteriz"]),
    ("plain", "Which atrial fibrillation patient had a catheter ablation?", [r"ablation"]),
    ("plain", "Does the patient with sleep apnea use CPAP at night?", [r"cpap"]),
    ("plain", "What was the patient's body mass index?", [r"\bbmi\b", r"body mass"]),
    ("plain", "Which patient tested positive for COVID?", [r"covid"]),
    ("plain", "Who was started on a heparin drip for a blood clot?", [r"\bheparin"]),
    ("plain", "Which patient had a feeding tube placed?", [r"feeding tube", r"tube feed", r"peg tube"]),
    ("shorthand", "pt on coumadin, INR goal 2-3", [r"coumadin", r"warfarin", r"\binr\b"]),
    ("shorthand", "ESRD on HD MWF", [r"esrd", r"\bhd\b", r"dialysis"]),
    ("shorthand", "HbA1c for DKA pt", [r"a1c"]),
    ("shorthand", "EtOH w/d, CIWA protocol", [r"etoh", r"ciwa", r"alcohol", r"withdrawal"]),
    ("shorthand", "DNR/DNI status", [r"\bdnr\b", r"\bdni\b"]),
    ("shorthand", "s/p PPM placement", [r"\bppm\b", r"pacemaker"]),
    ("shorthand", "PRBC transfusion for low Hgb", [r"prbc", r"transfus"]),
    ("shorthand", "flu shot given prior to d/c", [r"flu shot", r"vaccin"]),
    ("shorthand", "lithium level for bipolar pt", [r"lithium", r"bipolar"]),
    ("shorthand", "home O2 2L NC for COPD", [r"home o2", r"home oxygen", r"oxygen at home"]),
    ("shorthand", "MRSA nares swab result", [r"mrsa"]),
    ("shorthand", "PICC line placed for IV abx", [r"picc"]),
]


def build():
    notes, q = build49()
    corpus = " ".join(notes.text).lower()
    for _, question, pats in UNANSWERABLE:
        found = [p for p in pats if re.search(p, corpus)]
        assert not found, f"not unanswerable: {question!r} matches {found}"
    q = q.assign(kind="answerable")
    u = pd.DataFrame([{"qid": len(q) + i + 1, "fact_id": 0, "qtype": t, "note_id": 0, "section": "", "key": "", "query": s,
                       "kind": "unanswerable"} for i, (t, s, _) in enumerate(UNANSWERABLE)])
    return notes, pd.concat([q, u], ignore_index=True)


if __name__ == "__main__":
    notes, q = build()
    notes.to_csv("discharge_notes.csv", index=False)
    q.to_csv("day50_queries.csv", index=False)
    print(f"{len(notes)} notes; {len(q)} questions: {(q.kind == 'answerable').sum()} answerable "
          f"(one planted fact each, Day 46 generator), {(q.kind == 'unanswerable').sum()} unanswerable (absence checked in all notes)")
```

### 4. The experiment: prompt, schema, tau sweep, main run, repair, support checks, ablations, failures, cost, card (Python)
```python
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
```

### 5. Unit tests and regression floors (pytest)
```python
# Day 50: unit tests for the answer schema, citation checks, repair, support check and abstention, plus REGRESSION
# tests that rerun grounded answering end to end and fail if correctness, abstention, hallucination or citation
# precision cross the floors in answer_thresholds.json. No network, no key.   pytest -q
# (the MiniLM + NLI regression test is skipped if sentence-transformers is not installed)
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
import grounding as G
from answer_schema import AnswerCard, GroundedAnswer
from pydantic import ValidationError

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FROZEN = {t["config"]: t for t in json.load(open(os.path.join(HERE, "answer_thresholds.json")))["thresholds"]}
CTX = [{"id": "c1", "note_id": 1, "section": "MEDICATIONS", "text": "DISCHARGE MEDICATIONS:\n- Furosemide was increased to 40 mg twice daily "
        "because the ankle swelling had not improved.\n- Aspirin 81 mg daily."},
       {"id": "c2", "note_id": 1, "section": "PLAN", "text": "PLAN:\nLow sodium, heart healthy diet. Physical therapy at home twice a week."}]
TEXT = {c["id"]: c["text"] for c in CTX}


def ok(sents, status="answered"):
    return json.dumps({"status": status, "sentences": sents})


# ---- schema ------------------------------------------------------------------------------------------------------
def test_valid_answer_and_not_found():
    a = GroundedAnswer.model_validate_json(ok([{"text": "Furosemide was increased.", "citations": ["c1", "c1"]}]), context={"allowed_ids": {"c1"}})
    assert a.cited_ids() == ["c1"] and a.render() == "Furosemide was increased. [c1]"
    assert GroundedAnswer.model_validate_json(ok([], "not_found")).render().startswith("Not found")


@pytest.mark.parametrize("bad", [
    ok([{"text": "Furosemide was increased.", "citations": []}]),                 # sentence without a citation
    ok([{"text": "Furosemide was increased.", "citations": ["12"]}]),             # id format
    ok([]),                                                                       # answered, nothing said
    ok([{"text": "Maybe sepsis.", "citations": ["c1"]}], "not_found"),           # not_found with sentences
    ok([{"text": "Furosemide was increased.", "citations": ["c1"]}], "maybe"),   # unknown status
    json.dumps({"status": "answered", "confidence": 0.9, "sentences": [{"text": "Aspirin.", "citations": ["c1"]}]}),  # extra key
    ok([{"text": f"Sentence {i}.", "citations": ["c1"]} for i in range(4)]),      # more than 3 sentences
])
def test_schema_rejects_bad_output(bad):
    with pytest.raises(ValidationError):
        GroundedAnswer.model_validate_json(bad, context={"allowed_ids": {"c1"}})


def test_cited_id_must_be_in_the_context():
    txt = ok([{"text": "Furosemide was increased.", "citations": ["c99"]}])
    GroundedAnswer.model_validate_json(txt)                                     # shape alone is fine
    a, err = G.parse_answer(txt, ["c1", "c2"])                                 # against the prompt it is not
    assert a is None and "not in the context" in err


def test_parse_answer_cuts_json_out_of_prose_and_rejects_pure_prose():
    a, _ = G.parse_answer("Sure! " + ok([{"text": "Aspirin 81 mg daily.", "citations": ["c1"]}]), ["c1"])
    assert a.status == "answered"
    assert G.parse_answer("The dose went up [c1].", ["c1"]) == (None, "no JSON object in the reply")


# ---- prompt, generation, repair ------------------------------------------------------------------------------------
def test_prompt_has_ids_rules_and_abstain_switch():
    m = G.build_messages("q?", CTX)[1]["content"]
    assert '<chunk id="c1" note="N001" section="MEDICATIONS">' in m and "ABSTAIN RULE" in m and "<question>q?</question>" in m
    assert "ABSTAIN RULE" not in G.build_messages("q?", CTX, abstain=False)[1]["content"]


def test_abstains_when_chunks_do_not_answer_and_answers_when_they_do():
    gen = G.Generator(G.MockGroundedLLM(tau=0.5, fault_every=0))
    assert gen("Who had a kidney transplant and needed tacrolimus levels?", CTX)["answer"].status == "not_found"
    a = gen("CHF pt, lasix incr to 40 BID", CTX)["answer"]
    assert a.status == "answered" and a.sentences[0].citations == ["c1"] and "40 mg twice daily" in a.sentences[0].text


def test_repair_fixes_a_bad_id_and_no_repair_fails_closed():
    llm = G.MockGroundedLLM(tau=0.5, fault_every=1)                           # crc % 1 == 0 -> always "bad_id"
    o = G.Generator(llm)("CHF pt, lasix incr to 40 BID", CTX)
    assert "not in the context" in o["first_error"] and o["repaired"] and o["raw_n_valid"] == 0
    assert o["answer"].cited_ids() == ["c1"]
    o2 = G.Generator(llm, repair=False)("CHF pt, lasix incr to 40 BID", CTX)
    assert o2["failed_closed"] and o2["answer"].status == "not_found"


# ---- citation + support checks -------------------------------------------------------------------------------------
def test_citation_check_rates():
    a = GroundedAnswer.model_validate_json(ok([{"text": "Aspirin 81 mg daily.", "citations": ["c1", "c2"]}]))
    assert G.citation_check(a, {"c1"}) == {"n_cited": 2, "valid_rate": 0.5, "sentence_coverage": 1.0}


def test_overlap_support():
    assert G.overlap_support("Furosemide was increased to 40 mg twice daily.", [TEXT["c1"]]) == 1.0
    assert G.overlap_support("The patient was readmitted within 30 days.", [TEXT["c1"]]) < G.OVERLAP_MIN
    assert G.overlap_support("Furosemide was increased to 40 mg twice daily.", [TEXT["c2"]]) < G.OVERLAP_MIN   # wrong chunk


def test_support_filter_drops_an_invented_sentence_and_empty_becomes_not_found():
    a = GroundedAnswer.model_validate_json(ok([{"text": "Furosemide was increased to 40 mg twice daily.", "citations": ["c1"]},
                                               {"text": "The patient was readmitted within 30 days.", "citations": ["c1"]}]))
    rows, _ = G.support_check(a, TEXT, "overlap")
    kept = G.keep_supported(a, rows)
    assert [r["supported"] for r in rows] == [True, False] and len(kept.sentences) == 1
    only_bad = GroundedAnswer.model_validate_json(ok([{"text": "The patient was readmitted within 30 days.", "citations": ["c2"]}]))
    assert G.keep_supported(only_bad, G.support_check(only_bad, TEXT, "overlap")[0]).status == "not_found"


def test_unanswerable_labels_are_verified():
    from queries50 import build
    _, q = build()
    assert (q.kind == "unanswerable").sum() == 36 and (q.kind == "answerable").sum() == 126


def test_answer_card_is_valid():
    AnswerCard.model_validate(json.load(open(os.path.join(HERE, "answer_card.json"))))


# ---- regression: rerun end to end, compare with the frozen floors --------------------------------------------------
def check(s, t):
    assert s["correct_rate"] >= t["min_correct_rate"], s["correct_rate"]
    assert s["correct_not_found_rate"] >= t["min_correct_not_found"], s["correct_not_found_rate"]
    assert s["false_abstain_rate"] <= t["max_false_abstain"], s["false_abstain_rate"]
    assert s["hallucinated_rate"] <= t["max_hallucinated"], s["hallucinated_rate"]
    assert s["citation_precision"] >= t["min_citation_precision"], s["citation_precision"]
    assert s["unsupported_kept"] <= t["max_unsupported_kept"]


def setup(numpy):
    import pipeline as P
    from day50_grounded_eval import retrieve
    from pipeline_config import PipelineConfig
    from queries50 import build
    notes, qdf = build()
    queries = qdf.to_dict("records")
    d = json.load(open(os.path.join(HERE, "pipeline_card.json")))["config"]
    if numpy:
        d["name"], d["retrieval"]["dense_model"], d["rerank"]["mode"] = "ci-numpy", "lsa", "lexical"
    pipe = P.Pipeline(PipelineConfig.model_validate(d), P.Resources(notes, P.MockPipelineLLM()))
    return queries, retrieve(pipe, queries), pipe.ix["chunks"]


def test_regression_ci_numpy():
    from day50_grounded_eval import run, summarize
    t = FROZEN["ci-numpy"]
    queries, R, chunks = setup(numpy=True)
    check(summarize(run(queries, R, chunks, G.MockGroundedLLM(tau=t["tau"]), k=t["k"], support="overlap")), t)


def test_regression_ship_minilm_nli():
    pytest.importorskip("sentence_transformers")
    from day50_grounded_eval import run, summarize
    t = FROZEN["ship"]
    queries, R, chunks = setup(numpy=False)
    nli = G.NLISupport() if t["support"] != "overlap" else None
    check(summarize(run(queries, R, chunks, G.MockGroundedLLM(tau=t["tau"]), k=t["k"], support=t["support"], nli=nli)), t)
```

### 6. The same on Snowflake: Cortex Search top 5 + SNOWFLAKE.CORTEX.COMPLETE with a JSON schema (reference SQL, NOT run)
```sql
-- Day 50: grounded answer with citations over Cortex Search results (reference, NOT run by the lesson bot)
USE WAREHOUSE DS90_XS;            -- X-Small, AUTO_SUSPEND = 60 (created on Day 49)
CREATE SCHEMA IF NOT EXISTS DS90.DAY50;
USE SCHEMA DS90.DAY50;

-- 1. Day 49 chunks plus a stable chunk id the model can cite
CREATE OR REPLACE TABLE NOTE_CHUNKS AS
SELECT 'c' || (ROW_NUMBER() OVER (ORDER BY NOTE_ID, SEC_NO, PART_NO) - 1) AS CHUNK_ID,
       NOTE_ID, DX, SECTION, CHUNK_TEXT
FROM DS90.DAY49.NOTE_CHUNKS;

CREATE OR REPLACE CORTEX SEARCH SERVICE NOTE_SEARCH_50
  ON CHUNK_TEXT
  ATTRIBUTES DX, SECTION, NOTE_ID
  WAREHOUSE = DS90_XS
  TARGET_LAG = '1 day'
  EMBEDDING_MODEL = 'snowflake-arctic-embed-m-v1.5'
AS SELECT CHUNK_ID, CHUNK_TEXT, DX, SECTION, NOTE_ID FROM NOTE_CHUNKS;

-- 2. One question: top 5 chunks -> context block with ids -> COMPLETE with a JSON schema
WITH hits AS (
  SELECT r.INDEX AS RNK, r.VALUE:CHUNK_ID::VARCHAR AS CHUNK_ID, r.VALUE:NOTE_ID::INT AS NOTE_ID,
         r.VALUE:SECTION::VARCHAR AS SECTION, r.VALUE:CHUNK_TEXT::VARCHAR AS CHUNK_TEXT
  FROM TABLE(FLATTEN(PARSE_JSON(SNOWFLAKE.CORTEX.SEARCH_PREVIEW('DS90.DAY50.NOTE_SEARCH_50',
    '{"query": "Which patient had the water pill dose raised to twice a day for leg swelling?",
      "columns": ["CHUNK_ID", "NOTE_ID", "SECTION", "CHUNK_TEXT"], "limit": 5}'))['results'])) r
),
ctx AS (
  SELECT LISTAGG('<chunk id="' || CHUNK_ID || '" note="N' || LPAD(NOTE_ID::VARCHAR, 3, '0') || '" section="' || SECTION
                 || '">\n' || CHUNK_TEXT || '\n</chunk>', '\n') WITHIN GROUP (ORDER BY RNK) AS CONTEXT,
         ARRAY_AGG(CHUNK_ID) WITHIN GROUP (ORDER BY RNK) AS CONTEXT_IDS
  FROM hits
)
SELECT CONTEXT_IDS,
       SNOWFLAKE.CORTEX.COMPLETE('llama3.1-8b',
         [{'role': 'system', 'content': 'You answer questions about SIMULATED hospital discharge summaries. Use ONLY the context chunks. Do not guess.'},
          {'role': 'user', 'content': '<context>\n' || CONTEXT || '\n</context>\n'
             || 'RULES: at most 3 sentences; every sentence cites the chunk ids it comes from; cite only ids in the context; '
             || 'copy numbers and drug names exactly; if the chunks do not contain the answer return status not_found with no sentences. Respond in JSON.\n'
             || '<question>Which patient had the water pill dose raised to twice a day for leg swelling?</question>'}],
         {'temperature': 0, 'max_tokens': 400,
          'response_format': {'type': 'json', 'schema': {
            'type': 'object', 'additionalProperties': false, 'required': ['status', 'sentences'],
            'properties': {
              'status': {'type': 'string', 'enum': ['answered', 'not_found']},
              'sentences': {'type': 'array', 'maxItems': 3, 'items': {
                'type': 'object', 'additionalProperties': false, 'required': ['text', 'citations'],
                'properties': {'text': {'type': 'string'},
                               'citations': {'type': 'array', 'minItems': 1, 'items': {'type': 'string', 'pattern': '^c[0-9]+$'}}}}}}}}}
       ) AS RESPONSE
FROM ctx;
-- Check in your result: every id in RESPONSE is inside CONTEXT_IDS (the schema cannot know that), every sentence has one.
-- AI_COMPLETE form (the canonical function): AI_COMPLETE(model => 'llama3.1-8b', prompt => ..., model_parameters =>
-- {'temperature': 0, 'max_tokens': 400}, response_format => <the same schema object>)

-- 3. Clean up when your numbers are written down: suspend serving first, then drop
ALTER CORTEX SEARCH SERVICE NOTE_SEARCH_50 SUSPEND SERVING;
DROP CORTEX SEARCH SERVICE IF EXISTS NOTE_SEARCH_50;
ALTER WAREHOUSE DS90_XS SUSPEND;
```

### 7. All 162 questions on Snowflake, scored with the local checks (reference Python, NOT run)
```python
# Day 50: grounded answers on Snowflake, scored with the local Day 50 checks (reference, NOT run by the lesson bot).
# pip install snowflake snowflake-snowpark-python snowflake-ml-python ; run inside your day50/ folder
import json, time
import pandas as pd
from snowflake.core import Root
from snowflake.cortex import complete
from snowflake.snowpark import Session
import grounding as G

session = Session.builder.config("connection_name", "ds90").create()   # reads ~/.snowflake/connections.toml on YOUR machine
svc = Root(session).databases["DS90"].schemas["DAY50"].cortex_search_services["NOTE_SEARCH_50"]
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["status", "sentences"],
          "properties": {"status": {"type": "string", "enum": ["answered", "not_found"]},
                         "sentences": {"type": "array", "maxItems": 3, "items": {
                             "type": "object", "additionalProperties": False, "required": ["text", "citations"],
                             "properties": {"text": {"type": "string"},
                                            "citations": {"type": "array", "minItems": 1, "items": {"type": "string"}}}}}}}
q = pd.read_csv("day50_queries.csv")
rows = []
for r in q.itertuples():
    t0 = time.perf_counter()
    hits = svc.search(query=r.query, columns=["CHUNK_ID", "NOTE_ID", "SECTION", "CHUNK_TEXT"], limit=5).results
    ctx = [{"id": h["CHUNK_ID"], "note_id": int(h["NOTE_ID"]), "section": h["SECTION"], "text": h["CHUNK_TEXT"]} for h in hits]
    msgs = G.build_messages(r.query, ctx)                         # the same prompt as the local run
    reply = complete("llama3.1-8b", msgs, session=session,
                     options={"temperature": 0, "max_tokens": 400, "response_format": {"type": "json", "schema": SCHEMA}})
    ms = (time.perf_counter() - t0) * 1000
    ans, err = G.parse_answer(reply if isinstance(reply, str) else json.dumps(reply), [c["id"] for c in ctx])
    ans = ans or G.GroundedAnswer(status="not_found")             # fail closed
    checks, _ = G.support_check(ans, {c["id"]: c["text"] for c in ctx}, "overlap")
    final = G.keep_supported(ans, checks)
    key = " ".join(str(r.key).split()).lower()
    rows.append({"qid": r.qid, "kind": r.kind, "valid": err is None, "status": final.status, "ms": ms,
                 "correct": r.kind == "answerable" and final.status == "answered" and key in " ".join(final.render().split()).lower(),
                 "n_sent": len(ans.sentences), "n_supported": sum(c["supported"] for c in checks)})
d = pd.DataFrame(rows)
a, u = d[d.kind == "answerable"], d[d.kind == "unanswerable"]
print(f"valid JSON + ids: {d.valid.mean():.3f}; correct: {a.correct.mean():.3f}; false abstain: {(a.status == 'not_found').mean():.3f}; "
      f"correct not_found: {(u.status == 'not_found').mean():.3f}; support rate: {d.n_supported.sum() / max(d.n_sent.sum(), 1):.3f}; "
      f"p95 ms (search + COMPLETE): {d.ms.quantile(0.95):.0f}")
session.close()
```

### 8. Push to GitHub
```bash
cd ~/ds-genai-90-days
mkdir -p day50        # copy the exercise files, including tests/, .gitignore, answer_thresholds.json and pipeline_card.json, into day50/
cd day50 && pip install -r requirements.txt
python queries50.py && python day50_grounded_eval.py && pytest -q && cd ..
git status            # check: no results_*.csv, llm_cache_*.json, .env or keys
git add day50
git commit -m "Day 50: grounded answers with chunk-id citations, Pydantic validation with repair, support checks, abstention eval, regression tests"
git push
```

## Local run output (lesson box)
```
(system Python 3.13: numpy, pandas, pydantic; no sentence-transformers; no LLM key: MOCK LLM)
$ python3 queries50.py
80 notes; 162 questions: 126 answerable (one planted fact each, Day 46 generator), 36 unanswerable (absence checked in all notes)

$ python3 day50_grounded_eval.py --fast   (sections 5 and 8 only)
== 5. Main run: k=5, abstain rule ON, one repair retry, support filter ON (overlap), tau=0.50 ==
  correct_rate                           0.619
  precision_when_answered                1.000
  false_abstain_rate                     0.381
  correct_not_found_rate                 1.000
  hallucinated_rate                      0.000
  abstain_accuracy                       0.704
  first_try_valid                        0.901
  raw_citation_validity                  0.963
  raw_sentence_citation_coverage         0.964
  citation_precision                     0.886
  sentence_support_rate_before_filter    0.886
  cited_gold_rate                        0.619
  final_citation_validity (after schema) 1.000  (78 citations shown)
  unsupported sentences shown to the user: 0; wall time 0.1 s for 162 questions

== 8. Ablations: change ONE thing from the main run ==
                            label  correct_rate  false_abstain_rate  correct_not_found_rate  hallucinated_rate  citation_precision  unsupported_kept  prompt_tokens_mean  usd_per_1k_questions  failed_closed
                   main run (k=5)         0.619               0.381                   1.000              0.000               0.886                 0             863.556                 1.147              0
         - abstain rule in prompt         0.690               0.048                   0.056              0.944               0.906                 0             831.685                 1.138              0
                   - repair retry         0.516               0.484                   1.000              0.000               0.867                 0             780.667                 1.036             16
                 - support filter         0.659               0.341                   1.000              0.000               0.886                10             863.556                 1.147              0
                       k=3 chunks         0.611               0.389                   1.000              0.000               0.885                 0             629.802                 0.854              0
                       k=8 chunks         0.643               0.357                   1.000              0.000               0.890                 0            1261.407                 1.647              0
oracle context (gold chunk first)         0.738               0.246                   1.000              0.000               0.864                 0             887.877                 1.189              0
       numpy retrieval (ci-numpy)         0.619               0.381                   1.000              0.000               0.886                 0             863.556                 1.147              0

(separate venv: + sentence-transformers 6.3.0, torch 2.15.0 CPU, all-MiniLM-L6-v2, cross-encoder/ms-marco-MiniLM-L6-v2, cross-encoder/nli-deberta-v3-xsmall; MOCK LLM)
$ python day50_grounded_eval.py --freeze-thresholds
== 1. Data: 80 SIMULATED discharge summaries -> 1144 section chunks; 162 questions (126 answerable, one planted fact each; 36 UNANSWERABLE, absence checked in all notes) ==
  retrieval = Day 49 full-router: MiniLM + BM25, RRF, cross-encoder rerank (dx filter + router, MOCK retrieval LLM); context = top k chunks, ids c<index>
  generator = MOCK grounded LLM (deterministic, extractive, NOT a language model)
  support check = both (token overlap >= 0.75 AND cross-encoder/nli-deberta-v3-xsmall entailment >= 0.5)
  gold chunk in the context (answerable): k=3: 0.770, k=5: 0.794, k=8: 0.833, k=10: 0.833
  retrieval latency per question: p50 107 ms, p95 188 ms (local CPU)

== 2. The grounding prompt (system + user; chunk texts cut here for printing) ==
  SYSTEM: You answer questions about SIMULATED hospital discharge summaries for a clinical data team. Use ONLY the context chunks in the user message. Do not use outside medical knowledge, and do not guess.
  TASK: GROUNDED_ANSWER
  <context>
  <chunk id="c11" note="N001" section="MEDICATIONS">
  <chunk id="c910" note="N064" section="MEDICATIONS">
  <chunk id="c767" note="N054" section="MEDICATIONS">
  <chunk id="c551" note="N039" section="MEDICATIONS">
  <chunk id="c1" note="N001" section="CC">
  </context>
  RULES:
  1. Answer in at most 3 short sentences. Every sentence must be supported by the chunks.
  2. Every sentence gets a "citations" list with the id(s) of the chunk(s) it comes from, for example ["c12"].
  3. Cite only ids that appear in the context. Never invent an id.
  4. Copy numbers, doses, units and drug names exactly as written in the chunk.
  5. ABSTAIN RULE: if the chunks do not contain the answer, return {"status": "not_found", "sentences": []}. A chunk about the same topic that does not 
  Return JSON only, no prose: {"status": "answered" or "not_found", "sentences": [{"text": "...", "citations": ["c12"]}]}
  <question>Which patient had the water pill dose raised to twice a day for leg swelling that would not go down?</question>
  prompt size: about 615 tokens for 5 chunks

== 3. The answer schema rejects bad output (Pydantic, allowed ids = the context ids) ==
  valid answer                   -> ACCEPTED
  valid not_found                -> ACCEPTED
  sentence without a citation    -> REJECTED: sentences.0.citations: List should have at least 1 item after validation, not 0
  cited id not in the context    -> REJECTED: sentences.0.citations: Value error, cited ids not in the context: ['c99']
  id in the wrong format         -> REJECTED: sentences.0.citations.0: String should match pattern '^c\d+$'
  answered with no sentences     -> REJECTED: answer: Value error, status 'answered' needs at least one sentence
  not_found but has sentences    -> REJECTED: answer: Value error, status 'not_found' must have no sentences
  unknown key                    -> REJECTED: confidence: Extra inputs are not permitted
  prose instead of JSON          -> REJECTED: no JSON object in the reply

== 4. Abstention threshold tau (mock: abstain when the best sentence covers < tau of the question) ==
  2-fold: pick tau on ODD qids by balanced score = (correct answers + correct not_found) / 2, check on EVEN qids
 tau  correct_rate  false_abstain_rate  correct_not_found_rate  balanced
0.20         0.722               0.167                   0.611     0.667
0.25         0.714               0.206                   0.694     0.704
0.30         0.714               0.230                   0.778     0.746
0.35         0.690               0.278                   0.917     0.804
0.40         0.675               0.310                   0.944     0.810
0.45         0.675               0.325                   0.972     0.823
0.50         0.627               0.373                   0.972     0.800
0.55         0.595               0.405                   1.000     0.798
0.60         0.556               0.444                   1.000     0.778
0.65         0.492               0.508                   1.000     0.746
0.70         0.476               0.524                   1.000     0.738
0.75         0.437               0.563                   1.000     0.718
0.80         0.389               0.611                   1.000     0.694
  picked on odd qids: tau = 0.40 (balanced 0.853); on even qids: correct 0.587, false abstain 0.381, correct not_found 0.944

== 5. Main run: k=5, abstain rule ON, one repair retry, support filter ON (both), tau=0.40 ==
  correct_rate                           0.675
  precision_when_answered                0.977
  false_abstain_rate                     0.310
  correct_not_found_rate                 0.944
  hallucinated_rate                      0.056
  abstain_accuracy                       0.747
  first_try_valid                        0.901
  raw_citation_validity                  0.967
  raw_sentence_citation_coverage         0.968
  citation_precision                     0.900
  sentence_support_rate_before_filter    0.900
  cited_gold_rate                        0.675
  final_citation_validity (after schema) 1.000  (90 citations shown)
  unsupported sentences shown to the user: 0; wall time 4.7 s for 162 questions

== 6. Validation and repair (the mock injects 5 kinds of faults on purpose, chosen by a hash of the question) ==
            fault  n  first_invalid  repaired  failed_closed
           bad_id  3              3         3              0
      no_citation  6              3         3              0
         not_json 10             10        10              0
unsupported_extra  8              0         0              0
      wrong_chunk 12              0         0              0
  first replies that failed validation: 16 of 162; repaired by one retry: 16; failed closed: 0
  error examples: no JSON object in the reply | sentences.0.citations: Value error, cited ids not in the context: ['c9 | sentences.1.citations: List should have at least 1 item after validati
  repair cost: 16 second calls; tokens of those questions 30,611 of 157,104 total

== 7. Support check per sentence: token overlap vs NLI cross-encoder (before the filter) ==
  sentences checked: 100 (10 injected unsupported: wrong chunk cited or an invented extra sentence; 90 copied from the chunk)
  token overlap >= 0.75          caught 10/10 injected; flagged 0/90 clean sentences
  NLI, whole chunk as premise    caught 10/10 injected; flagged 50/90 clean sentences
  NLI, best premise sentence     caught 10/10 injected; flagged 0/90 clean sentences
  shipped rule (both)            caught 10/10 injected; flagged 0/90 clean sentences
  NLI latency per answered question: p50 24 ms, p95 76 ms (CPU, batch per question)
  injected sentences by fault: unsupported_extra 4, wrong_chunk 6

== 8. Ablations: change ONE thing from the main run ==
                            label  correct_rate  false_abstain_rate  correct_not_found_rate  hallucinated_rate  citation_precision  unsupported_kept  prompt_tokens_mean  usd_per_1k_questions  failed_closed
                   main run (k=5)         0.675               0.310                   0.944              0.056               0.900                 0             940.463                 1.249              0
         - abstain rule in prompt         0.722               0.071                   0.083              0.917               0.895                 0             908.093                 1.237              0
                   - repair retry         0.563               0.421                   0.944              0.056               0.884                 0             845.556                 1.122             16
                 - support filter         0.722               0.262                   0.944              0.056               0.900                10             940.463                 1.249              0
                       k=3 chunks         0.651               0.317                   0.917              0.083               0.902                 0             672.821                 0.914              0
                       k=8 chunks         0.706               0.286                   0.917              0.083               0.894                 0            1348.938                 1.762              0
oracle context (gold chunk first)         0.786               0.190                   0.944              0.056               0.875                 0             960.494                 1.284              0
       numpy retrieval (ci-numpy)         0.659               0.333                   0.861              0.139               0.891                 0             863.556                 1.152              0

== 9. By question type (main run) ==
        kind     qtype  n  correct  abstained  gold_in_ctx
  answerable  semantic 42    0.476      0.524        0.595
  answerable   keyword 42    0.952      0.048        1.000
  answerable    abbrev 42    0.595      0.357        0.786
unanswerable     plain 24      NaN      0.917          NaN
unanswerable shorthand 12      NaN      1.000          NaN

== 10. Failure analysis (main run) ==
   26  retrieval miss: gold chunk not in the top 5
    8  had the gold chunk, abstained
    6  right sentence, wrong chunk cited (injected); support check removed it
    2  unanswerable, but answered from a topic match
    1  had the gold chunk, answered with the wrong sentence
  written: failure_analysis.csv (43 rows)
  q1 [semantic] Which patient had the water pill dose raised to twice a day  -> Not found in the retrieved notes.
  q6 [semantic] highest lactic acid level during the septic shock admission -> Not found in the retrieved notes.
  q8 [semantic] long acting insulin dose at night for the patient admitted w -> Not found in the retrieved notes.
  q10 [semantic] stroke patient who had trouble getting words out -> Not found in the retrieved notes.
  q11 [semantic] When can the stroke patient move from thickened drinks to re -> Not found in the retrieved notes.
  q12 [semantic] Which atrial fibrillation patient had aspirin discontinued w -> Not found in the retrieved notes.

== 11. Tokens, cost and latency per question (main run; MOCK token estimates at 4 chars per token) ==
  prompt tokens mean 940, completion tokens mean 29
  USD per 1,000 questions at grok-4.3 list price ($1.25/$2.5 per 1M): answer step $1.249; with the Day 49 retrieval LLM steps $1.582
  latency ms: retrieval p50 107 / p95 188; mock generation p95 1.21 (a real LLM takes hundreds of ms to seconds: NOT measured); support check p95 62
  Snowflake estimate (not run): 162 questions x the same prompts = about 157,104 tokens; COMPLETE llama3.1-8b at 0.132 AI credits per 1M tokens = about 0.0207 AI credits, plus X-Small warehouse time (AUTO_SUSPEND = 60)

== 12. Answer card (Pydantic-validated) and regression floors ==
  answer_card.json validated and written
  floors ship: correct >= 0.64, correct not_found >= 0.88, false abstain <= 0.34, hallucinated <= 0.12, citation precision >= 0.87, unsupported shown <= 0
  floors ci-numpy: correct >= 0.62, correct not_found >= 0.8, false abstain <= 0.37, hallucinated <= 0.2, citation precision >= 0.86, unsupported shown <= 0
  answer_thresholds.json frozen from this run
  written: eval_card.json, results_per_question.csv, results_ablation.csv

$ pytest -q
20 passed in 31.54s
```

## What ran, and what did not (note)
Ran on the lesson box: queries50.py, then day50_grounded_eval.py twice, first with system Python (numpy, pandas and pydantic only: LSA dense, lexical mock reranker, token-overlap support check), then the full run with --freeze-thresholds in a separate venv with all-MiniLM-L6-v2, cross-encoder/ms-marco-MiniLM-L6-v2 and cross-encoder/nli-deberta-v3-xsmall (sentence-transformers 6.3.0, torch 2.15.0 CPU), plus pytest (20 passed, including both regression tests). Both runs used the deterministic MOCK LLM for the answer and for the Day 49 retrieval steps. The mock is extractive (it copies the best matching sentence), so paraphrase errors and merged facts that real LLMs make are not tested; its faults are injected on purpose; tau was picked on odd qids and checked on even qids, but the floors use all questions (no separate held-out set). One answerable question moves the correct rate by 0.008 and one unanswerable question moves abstention by 0.028, so treat small gaps as noise. Did not run: any real LLM call (no key on the lesson box, by design), so real latency, real token counts and real failure modes were not measured; any Snowflake query (no Snowflake connection or config on the lesson box). The Snowflake SQL and Python are reference only.

## Quiz (answers on the quiz sheet)
1. Why give every chunk an id in the prompt instead of pasting the chunks as one block of text?
2. The reply is valid JSON but cites c99, which was not in the context. Which layer catches it, and how?
3. A reply still fails validation after one repair retry. What should the system show, and why?
4. Why do you need unanswerable questions in the eval set? What two rates do they measure?
5. Removing the abstain rule raised the correct rate a little. Why is it still a bad trade here?
6. NLI with the whole chunk as the premise flagged many word-for-word sentences. Why, and what fixed it?
7. An unanswerable question got a faithful, well-cited answer about a different topic. Why did the checks pass it?
8. With the gold chunk forced into the context, correct went up. What does that tell you about where to work next?

## Coming up: Days 51-55
Planned outline for Days 51-55 (details may shift):
- Day 51: faithfulness and answer relevance at scale: an LLM-as-judge vs today's rule checks, judge agreement with labels, judge cost and bias.
- Days 52-53: cost and latency habits for LLM apps (caching, batching, model choice), safety basics (PHI redaction, prompt injection hidden in retrieved text).
- Day 54: mini project, a small RAG over simulated clinical documents with an evaluation and a cost log.
- Day 55: RAG frameworks begin (LangChain / LlamaIndex) and Snowflake Cortex.

## Tomorrow (Day 51)
Faithfulness and answer relevance at scale: score every answer with an LLM-as-judge (is each sentence supported? does the answer address the question?), compare the judge with today's rule checks and with labels, measure agreement, cost and the judge's own failure modes, and decide when a cheap rule check is enough and when a judge earns its price.

## Printables
- Cheat sheet: `day50_v1_cheat_sheet.png`
- Infographic: `day50_v2_infographic.png`
- Code worksheet: `day50_v3_worksheet.png`
- Practice quiz: `day50_v4_quiz.png`
- PDF: `day50_lesson.pdf`

## Podcast script
(Audio: `day50_podcast.mp3`)

Welcome to day fifty of the Data Analyst to Data Scientist plan. Yesterday you finished a full retrieval pipeline with an eval harness. Today we use what it finds. The goal is simple to say and hard to do well: let a language model answer a question using only the retrieved chunks, make it cite them, and make it say not found when the chunks do not hold the answer.

Start with the prompt. Every chunk goes into a context block with an id, like c eleven, plus its note and section. The rules say: answer in at most three sentences, every sentence cites the ids it came from, cite only ids you were given, copy numbers exactly, and if the answer is not there, return not found. That last rule is the abstain rule, and it matters more than it looks.

Next, never trust the reply as plain text. The answer is a Pydantic model. Status is answered or not found. Each sentence needs at least one citation shaped like c and a number. And here is the trick: you pass the ids that were really in the prompt as validation context, so a citation to a chunk that was never shown fails right away. If the reply is broken, you send the error back once and ask for a fix. If it is still broken, you fail closed and show not found. In clinical work a wrong answer usually costs more than no answer.

Then comes the support check, sentence by sentence. A cheap rule asks what share of the sentence's words appear in the chunk it cites. A small local entailment model asks whether the chunk actually implies the sentence. Here is a real lesson from today's run. When the whole chunk was the premise, the entailment model flagged fifty of ninety sentences that were copied word for word, because long premises dilute the signal. Scoring each sentence of the chunk and keeping the best one dropped that to zero false flags, and both checks still caught all ten bad sentences planted on purpose.

To be honest about the numbers: the answers came from a deterministic mock model, not a real one. It copies the best matching sentence, and it injects faults on purpose, like a made up chunk id, a missing citation, or plain prose instead of JSON. Sixteen first replies failed validation, and one repair fixed every one.

The eval set had one hundred twenty six answerable questions and thirty six unanswerable ones, checked so the answer appears in none of the notes. The system answered about sixty eight percent of the answerable questions correctly, and when it did answer, it was right about ninety eight percent of the time. It said not found for thirty four of the thirty six unanswerable questions. Remove the abstain rule and it answered thirty three of them anyway. Put the right chunk in front of it by force and correctness rose to seventy nine percent, so retrieval is the ceiling. Twenty six of the misses never had the right chunk in the top five.

The two answers that got through are the best part of the day. One asked about dialysis three times a week, and the system quoted a patient going to lung rehab three times a week. The quote was faithful and the citation was correct, so the support check passed it. Support means the chunk says this. It does not mean this answers the question.

For your hands on time, you will run the whole thing, break the schema on purpose, read the failure table, and run twenty pytest checks. There is also Snowflake code with Cortex Search and the complete function on an extra small warehouse, for you to run yourself.

Tomorrow, on day fifty one, we close that gap. You will check faithfulness and answer relevance at scale, compare a language model judge with today's rule checks, and measure how often they agree. See you then.
