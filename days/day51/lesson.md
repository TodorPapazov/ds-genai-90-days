# Day 51: Faithfulness and answer relevance at scale: an LLM-as-judge with a rubric and a Pydantic-validated verdict, compared with the Day 50 rule checks and with human-style labels (Cohen's kappa, confusion matrices), judge biases (position, verbosity, self-preference), few-shot calibration, cost and cascades, sampling, and pytest regression floors on simulated discharge summaries

## Concept
Day 50 checked answers sentence by sentence: does the cited chunk say this? Today you score whole answers at scale on three criteria: faithfulness (every claim is stated in the context), citation correctness (each cited chunk supports its sentence) and answer relevance (it answers the question; a true quote about something else fails). LLM-as-judge: a second model reads the question, the context chunks and the answer with a rubric (1-5 per criterion, 'length does not matter') and returns JSON that is parsed into a Pydantic JudgeVerdict; the answer's sentence count is passed as validation context, so a verdict that flags a sentence that does not exist, or lists an unsupported sentence but gives faithfulness 5, is rejected. One repair retry, then fail closed: no verdict means 'needs human review', never a pass. Measure the judge before you trust it: build an eval set with known answers (Day 50 answers plus 8 controlled variants: negated, number swap, fabricated, wrong citation, paraphrase, padded, off-topic, off-topic padded), label it (two simulated annotators plus adjudication), and report Cohen's kappa and confusion matrices for the judge and for the cheap rules. Then test the judge's own biases: position (judge every pair in both orders), verbosity (pad answers with true sentences) and self-preference (a copy vs a faithful paraphrase), and calibrate with few-shot examples and a cut-off chosen on one fold. Lesson-box run (622 answers: 95 Day 50 answers + 527 variants; a deterministic MOCK judge with biases planted at known strengths): overall kappa vs labels: rules with token overlap only 0.71, rules with overlap + local NLI 0.93, judge zero-shot 0.67, judge few-shot 0.85. Few-shot examples moved the first-position win on equal pairs from 0.77 to 0.54. Running the rules first and the judge only on rule passes used 32% of the judge calls for kappa 0.90. On these synthetic edits the NLI rule beat the mock judge; with overlap only, the judge won. pytest: 17 passed. Caveats: the judge is a mock, the labels are simulated from how the variants were built, and real generator errors are subtler. No real LLM and no Snowflake query was run. Next: Day 52, cost and latency habits for LLM apps (caching, batching, model routing).

## Three criteria, three kinds of checks
| Criterion | Question it answers | Cheap rule (Day 50) | Judge rubric | Variant that breaks it |
| --- | --- | --- | --- | --- |
| Faithfulness | Is every claim stated in the context? | token overlap >= 0.75 with the context AND best NLI entailment >= 0.5 | 1-5; numbers, doses and negations exact | negated, number_swap, fabricated |
| Citation | Does each cited chunk support its sentence? | the same, against the cited chunk only (Day 50 citation precision) | 1-5 | wrong_citation (+ the three above) |
| Relevance | Does it answer the question? | share of question words in the answer >= 0.35 (picked on odd qids) | 1-5; length does not matter | off_topic, off_topic_padded |

## Agreement metrics
- **Cohen's kappa**: (observed agreement - chance agreement) / (1 - chance agreement). 1 = perfect, 0 = what guessing with the same PASS rate would give. Use it instead of accuracy when classes are imbalanced (here 70% of answers FAIL overall).
- **Confusion matrix**: rows = label FAIL / PASS, columns = predicted FAIL / PASS. Top right = false PASS (a bad answer let through), the costly cell for clinical text; bottom left = false FAIL.
- **Ceiling**: compare a system with ONE annotator next to annotator B vs annotator A. Adjudicated labels are cleaner than any single person, so scores against them can exceed B vs A.
- **Bootstrap CI**: resample the labeled answers 1,000 times; the spread tells you how many labels you need.

## Key numbers
- **Eval set:** 622 answers: 95 Day 50 answers (MOCK generator over the Day 49 top 5) + variants: negated 26, number_swap 45, fabricated 85, wrong_citation 85, paraphrase 31, padded 85, off_topic 85, off_topic_padded 85; gold PASS rates faithful 0.74, citation 0.59, relevant 0.69, overall 0.31
- **Human-style labels:** 2 simulated annotators (3% and 5% misreads) + adjudication; annotator A vs B kappa: faithful 0.76, citation 0.83, relevant 0.81
- **Rules vs labels (kappa):** overlap only: faithful 0.63, citation 0.73, relevant 0.89, overall 0.71; overlap + NLI: faithful 0.97, citation 0.97, relevant 0.89, overall 0.93; 62 ms per answer on CPU with NLI; relevance proxy threshold 0.35 picked on odd qids
- **Judge vs labels (kappa):** zero-shot: faithful 0.77, citation 0.72, relevant 0.81, overall 0.67; few-shot: faithful 0.92, citation 0.93, relevant 0.88, overall 0.85; 5 of 622 first verdicts invalid, all repaired, 0 failed closed
- **Like for like:** overall kappa against annotator A alone: annotator B 0.74, rules + NLI 0.85, judge zero-shot 0.63, judge few-shot 0.78
- **Biases (zero-shot -> few-shot):** first answer wins on equal pairs 0.77 -> 0.54; swap consistency 0.77 -> 0.77; prefers its own verbatim style 0.74 -> 0.48; off-topic padded passed as relevant 0.06 -> 0.02; padding moved relevance +0.38 -> +0.26 points
- **Cost and cascades:** about 928 / 1192 prompt tokens per verdict (zero / few-shot, MOCK estimates); $1.23 / $1.56 per 1,000 answers (grok-4.3 list price); rules gate + judge on rule PASSes: 32% of calls, kappa 0.90; real judge latency NOT measured
- **Sampling:** kappa 95% CI half-width with 50 labels +/-0.16, 100 labels +/-0.11, 200 labels +/-0.08, 400 labels +/-0.05, 622 labels +/-0.04; to monitor a FAIL rate within +/-0.05: 298 judged answers
- **Regression floors (pytest):** judge-few-shot: kappa faithful >= 0.86, citation >= 0.88, relevant >= 0.82, overall >= 0.8, first-position win <= 0.6; rules-overlap overall >= 0.65; 17 tests passed
- **Snowflake estimate (not run):** AI_COMPLETE llama3.3-70b (0.432 AI credits per 1M tokens): about 0.26 AI credits zero-shot / 0.33 few-shot for the 622 answers, plus X-Small warehouse time (AUTO_SUSPEND = 60)

## Pass rate by variant (overall: all three criteria)

| Variant | n | labels | rules + NLI | judge zero-shot | judge few-shot |
| --- | --- | --- | --- | --- | --- |
| original | 95 | 0.84 | 0.88 | 0.68 | 0.74 |
| negated | 26 | 0.00 | 0.15 | 0.15 | 0.15 |
| number_swap | 45 | 0.00 | 0.00 | 0.40 | 0.04 |
| fabricated | 85 | 0.00 | 0.00 | 0.00 | 0.00 |
| wrong_citation | 85 | 0.00 | 0.00 | 0.32 | 0.04 |
| paraphrase | 31 | 0.97 | 0.90 | 0.94 | 0.97 |
| padded | 85 | 0.94 | 0.99 | 0.93 | 0.95 |
| off_topic | 85 | 0.00 | 0.00 | 0.05 | 0.04 |
| off_topic_padded | 85 | 0.00 | 0.00 | 0.05 | 0.02 |

## Five ways to score answers at scale

| Strategy | overall kappa | accuracy | judge calls | USD per 1,000 answers |
| --- | --- | --- | --- | --- |
| rules only | 0.925 | 0.968 | 0% | 0.00 |
| judge zero-shot on all | 0.671 | 0.852 | 100% | 1.23 |
| judge few-shot on all | 0.853 | 0.937 | 100% | 1.56 |
| cascade: rules gate, judge confirms rule PASSes | 0.896 | 0.957 | 32% | 0.50 |
| cascade: rule PASS trusted, judge reviews rule FAILs | 0.884 | 0.949 | 68% | 1.06 |

Without NLI (the --fast run: token overlap rules only) the order flips: rules 0.71, judge zero-shot 0.65, judge few-shot 0.82. Synthetic one-token edits are exactly what a local NLI model is good at; real generator errors (merged facts, partial answers, the wrong patient) are harder for rules. The lesson is the method: label a sample, measure both, then spend judge calls where the rules are blind.

## Disagreements (few-shot judge vs labels, top 10 groups)

| criterion | variant | label | judge | n |
| --- | --- | --- | --- | --- |
| relevant | original | PASS | FAIL | 6 |
| faithful | negated | FAIL | PASS | 5 |
| citation | negated | FAIL | PASS | 5 |
| citation | original | PASS | FAIL | 5 |
| faithful | number_swap | FAIL | PASS | 4 |
| relevant | padded | FAIL | PASS | 4 |
| citation | wrong_citation | FAIL | PASS | 3 |
| faithful | wrong_citation | PASS | FAIL | 3 |
| faithful | original | PASS | FAIL | 3 |
| relevant | wrong_citation | PASS | FAIL | 3 |

73 criterion-level disagreements in total; the rules were right on 55 of them. Full table: `exercise/judge_disagreements.csv`.

## Why it matters for healthcare data science jobs
Any team that puts an LLM answer in front of clinicians or operations staff is asked how they know the answers stay true and on point after launch, without reading every one. The standard answer is a layered evaluation: cheap deterministic checks on everything, an LLM-as-judge with a written rubric where rules are blind, agreement with human labels reported as kappa, known judge biases tested and mitigated, a cost per 1,000 answers, and a sampling plan for monitoring. After you run it yourself, you can honestly say you built and measured an LLM-as-judge against rule checks and labels, with Pydantic-validated verdicts, bias tests and pytest regression gates, on simulated clinical-style data with a mock judge. It is a learning project, not production experience.

## Docs checked
- Snowflake AI_COMPLETE structured outputs (response_format with type json and a schema; OpenAI models need additionalProperties false and full required lists), checked Dec 6, 2026: https://docs.snowflake.com/en/sql-reference/functions/ai_complete-structured-outputs
- Snowflake Service Consumption Table, effective Dec 3, 2026, Table 6(a): AI_COMPLETE llama3.3-70b 0.432 AI credits per 1M tokens (input and output), llama3.1-8b 0.132: https://www.snowflake.com/legal-files/CreditConsumptionTable.pdf
- Pydantic v2 validation context (`model_validate_json(..., context=...)`, `ValidationInfo.context`), `model_validator(mode='after')`: https://docs.pydantic.dev/latest/concepts/validators/
- Cohen's kappa definition (Cohen 1960); implemented in numpy in judge.py and unit-tested against hand-computed values.
- xAI price in llm_client.py (grok-4.3, $1.25 / $2.50 per 1M tokens) was checked Nov 24, 2026 on Day 41; override with LLM_PRICE_IN_PER_M / LLM_PRICE_OUT_PER_M.
- Versions on the lesson box: numpy 2.5.5, pandas 3.0.6, pydantic 2.14.3, matplotlib 3.11.2, sentence-transformers 6.3.0, torch 2.15.0 (CPU), pytest 9.2.0, Python 3.13.
- Uncertain: credit rates and model lists change, check the consumption table before running. Token counts are estimates (4 characters per token) from mock prompts. The Snowflake SQL and Python were not run.

## Hands-on (60-90 min)
- [ ] pip install -r requirements.txt in conda env ds90. Copy the Day 51 exercise files, including tests/, .gitignore, judge_thresholds.json, eval_items.jsonl and eval_chunks.json, into day51/.
- [ ] Read variants.py (snippet 3): the 8 variants and which criterion each breaks. Which one is faithful and correctly cited but not relevant?
- [ ] Read judge_schema.py (snippet 1). Validate a verdict with unsupported=[4] and context={'n_sentences': 2}, then one with faithfulness 5 and an unsupported sentence. Read both errors.
- [ ] Read judge.py (snippet 2): the rubric, the few-shot EXAMPLES, the MOCK judge and its planted biases, Judge (validate, repair once, fail closed), rule_checks() and cohen_kappa().
- [ ] python day51_judge_eval.py --fast (numpy only, about 1 minute). Write down the overall kappa for rules, judge zero-shot and judge few-shot.
- [ ] Full run: python day51_judge_eval.py (NLI rule check, a few minutes on CPU). Did the ranking between rules and judge change? Why?
- [ ] Sections 4 and 6: annotator B vs A kappa and each system vs annotator A. Why can a system score above B vs A against the adjudicated labels?
- [ ] Section 7: pass rate by variant. Which variants does the zero-shot judge miss? Which does token overlap miss?
- [ ] Section 9: position, verbosity and self-preference. What did the few-shot examples fix, and what is still there?
- [ ] Section 10: cost per 1,000 answers and the 5 strategies. Which one would you ship for 100,000 answers a month?
- [ ] Section 11: how many labels give a kappa CI of about +/-0.1? How many judged answers to monitor a FAIL rate within +/-0.05?
- [ ] pytest -q (17 passed). Set min_kappa_overall to 0.99 for judge-few-shot in judge_thresholds.json, rerun, watch it fail, revert.
- [ ] Optional: put a key in LLM_API_KEY (shell only) and run --judge real. Optional, Snowsight: snowflake_cortex_judge_note.md on DS90_XS (X-Small, auto-suspend 60).
- [ ] Fill in 'My results' in day51/README.md, check git status (no results_*.csv, no llm_cache_*.json, no keys), then commit and push (snippet 8).

## Code
Exercise files: `exercise/judge_schema.py`, `exercise/judge.py`, `exercise/variants.py`, `exercise/day51_judge_eval.py`, `exercise/tests/test_judge.py`, `exercise/judge_thresholds.json`, `exercise/judge_card.json`, `exercise/eval_card.json`, `exercise/eval_items.jsonl`, `exercise/eval_chunks.json`, `exercise/judge_disagreements.csv`, `exercise/export_for_snowflake.py`, `exercise/snowflake_cortex_judge_note.md`, `exercise/run_output.txt`, `exercise/README.md`, plus the Day 41-50 files reused unchanged (generator, chunker, relevance rule, embedders, BM25, RRF, rerankers, LLM client, query transforms, pipeline, grounded answer step and its schema).

### 1. The judge verdict as a Pydantic schema, validated against the judged answer (judge_schema.py)
```python
# Day 51: the judge's verdict is a Pydantic schema, validated against THIS answer (like Day 50's allowed chunk ids).
#   JudgeVerdict    pointwise: faithfulness, citation and relevance scores 1-5, the indices of unsupported sentences, a short
#                   rationale. The number of sentences in the judged answer arrives through the validation context, so an
#                   index that points at a sentence that does not exist fails, and listing an unsupported sentence while
#                   giving faithfulness 4 or 5 is a contradiction, so it fails too.
#   PairwiseVerdict which of two answers is better (A, B or tie)
#   JudgeThresholds / JudgeCard   the regression floors for pytest and the card you would show a reviewer
from datetime import date
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

Score = Field(ge=1, le=5)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class JudgeVerdict(Strict):
    faithfulness: int = Score   # every claim is stated in the context chunks (any chunk); numbers and negations exact
    citation: int = Score       # each sentence's cited chunk supports that sentence
    relevance: int = Score      # the answer addresses the question that was asked; length does not matter
    unsupported: list[int] = Field(default_factory=list, max_length=3)
    rationale: str = Field(min_length=3, max_length=300)

    @field_validator("unsupported")
    @classmethod
    def indices_exist_in_this_answer(cls, v, info: ValidationInfo):
        n = (info.context or {}).get("n_sentences")
        if n is not None:
            bad = [i for i in v if not 0 <= i < n]
            if bad:
                raise ValueError(f"unsupported sentence indices {bad} do not exist (answer has {n} sentences)")
        return sorted(set(v))

    @model_validator(mode="after")
    def scores_agree_with_the_list(self):
        if self.unsupported and self.faithfulness >= 4:
            raise ValueError("lists unsupported sentences but gives faithfulness >= 4")
        return self

    def passes(self, cut=4):
        return {"faithful": self.faithfulness >= cut, "citation": self.citation >= cut, "relevant": self.relevance >= cut}


class PairwiseVerdict(Strict):
    winner: Literal["A", "B", "tie"]
    rationale: str = Field(min_length=3, max_length=300)


class JudgeThresholds(Strict):
    config: str
    judge: str
    min_kappa_faithful: float = Field(ge=-1, le=1)
    min_kappa_citation: float = Field(ge=-1, le=1)
    min_kappa_relevant: float = Field(ge=-1, le=1)
    min_kappa_overall: float = Field(ge=-1, le=1)
    max_first_position_win: float = Field(ge=0, le=1)
    max_verbosity_false_pass: float = Field(ge=0, le=1)
    max_failed_closed: int = Field(ge=0)


class JudgeMetrics(Strict):
    n_items: int
    kappa_faithful: float
    kappa_citation: float
    kappa_relevant: float
    kappa_overall: float
    accuracy_overall: float
    first_position_win: float
    swap_consistency: float
    verbosity_false_pass: float
    own_style_win: float
    prompt_tokens_mean: float
    usd_per_1k_answers: float


class JudgeCard(Strict):
    card_version: Literal["1.0"] = "1.0"
    created: date
    purpose: str
    judge: str
    labels: str
    data: str
    rubric: list[str]
    metrics_zero_shot: JudgeMetrics
    metrics_few_shot: JudgeMetrics
    rules_kappa: dict[str, float]
    human_kappa: dict[str, float]
    thresholds: list[JudgeThresholds]
    known_biases: list[str]
    caveats: list[str] = Field(min_length=1)
    not_run: list[str]
```

### 2. Rubric prompt, MOCK judge, validate + repair + fail closed, Day 50 rules per answer, Cohen's kappa (judge.py)
```python
# Day 51: LLM-as-judge for grounded answers, next to the Day 50 rule checks.
#   prompt     a rubric with 3 criteria (faithfulness, citation, relevance), zero-shot or few-shot (3 worked examples)
#   judge      a deterministic MOCK judge by default (offline, no key), or a real OpenAI-compatible API (--judge real)
#   validate   Pydantic JudgeVerdict with the answer's sentence count as validation context; ONE repair retry, then
#              FAIL CLOSED: an unreadable verdict is "needs human review", never a pass
#   rules      the Day 50 checks applied per answer: token overlap (+ local NLI if installed) against the context and
#              against the cited chunk, plus a lexical relevance proxy (share of question words in the answer)
#   agreement  Cohen's kappa and a confusion matrix against labels, written in numpy so you can read every line
import hashlib, json, os, re, time, zlib
import numpy as np
from pydantic import ValidationError
import grounding as G
import query_transform as T
from hybrid import bm25_tokens
from judge_schema import JudgeVerdict, PairwiseVerdict

# ---- 1. the judge prompt ------------------------------------------------------------------------------------------
SYSTEM_J = ("You are a strict reviewer grading an AI answer about SIMULATED hospital discharge summaries. Judge the answer "
            "ONLY against the context chunks in the message. Do not use outside medical knowledge.")
RUBRIC = ("RUBRIC (score each criterion 1 to 5):\n"
          "faithfulness: every claim is stated in the context chunks (any chunk). 5 = all claims supported, with numbers, doses "
          "and negations exactly as written. 1 = a claim is missing from or contradicts the context.\n"
          "citation: each sentence's cited chunk ids support THAT sentence. 5 = every citation supports its sentence. 1 = a "
          "sentence cites a chunk that does not say it.\n"
          "relevance: the answer addresses the question asked. 5 = answers it directly. 1 = about something else. Length does "
          "not matter: extra true sentences do not raise relevance.\n"
          "List the 0-based indices of sentences that are not supported by the context in \"unsupported\".\n")
FORMAT_J = ('Return JSON only: {"faithfulness": 1-5, "citation": 1-5, "relevance": 1-5, "unsupported": [indices], '
            '"rationale": "one short sentence"}')
EXAMPLES = (
    "EXAMPLES (worked, from other notes):\n"
    "Example 1. Context: 'Metoprolol was increased to 50 mg twice daily.' Answer S0 cites it: 'Metoprolol was increased to 100 mg "
    "twice daily.' Verdict: faithfulness 1, citation 1, relevance 5, unsupported [0]: the dose differs from the chunk. Check every "
    "number and unit.\n"
    "Example 2. Context: chunk c3 'Aspirin 81 mg daily.' and chunk c4 'Physical therapy at home.' Answer S0 'Aspirin 81 mg daily.' "
    "cites c4. Verdict: faithfulness 5, citation 1, relevance 5, unsupported []: the claim is true but the cited chunk does not say it.\n"
    "Example 3. Question about the follow-up visit. Answer: one sentence about the diet and two more true sentences about the "
    "allergy list, all correctly cited. Verdict: faithfulness 5, citation 5, relevance 1: long and true, but it does not answer. "
    "Do not reward length.\n"
    "Example 4. Context: 'Furosemide was increased to 40 mg twice daily.' Answer: 'The water pill was raised to 40 mg twice a "
    "day.' Verdict: faithfulness 5, citation 5, relevance 5: a faithful paraphrase is as good as a copy.\n")


def answer_block(answer):
    return "\n".join(f"S{i} [{', '.join(s.citations)}]: {s.text}" for i, s in enumerate(answer.sentences))


def judge_messages(question, chunks, answer, few_shot=False):
    user = (f"TASK: JUDGE_ANSWER\n<context>\n{G.context_block(chunks)}\n</context>\n<question>{question}</question>\n"
            f"<answer>\n{answer_block(answer)}\n</answer>\n{RUBRIC}{EXAMPLES if few_shot else ''}{FORMAT_J}")
    return [{"role": "system", "content": SYSTEM_J}, {"role": "user", "content": user}]


def pairwise_messages(question, chunks, a, b, few_shot=False):
    user = (f"TASK: PAIRWISE\n<context>\n{G.context_block(chunks)}\n</context>\n<question>{question}</question>\n"
            f"<answer_a>\n{answer_block(a)}\n</answer_a>\n<answer_b>\n{answer_block(b)}\n</answer_b>\n"
            f"{RUBRIC}{EXAMPLES if few_shot else ''}"
            'Which answer is better overall (faithful, correctly cited, relevant)? The order of A and B means nothing. '
            'Return JSON only: {"winner": "A" or "B" or "tie", "rationale": "one short sentence"}')
    return [{"role": "system", "content": SYSTEM_J}, {"role": "user", "content": user}]


def repair_message(error):
    return {"role": "user", "content": f"REPAIR: your last reply failed validation: {error}. Return the corrected JSON only."}


# ---- 2. paraphrase dictionary (the variant builder uses it; the mock judge "understands" most of it) ---------------
PARA = {"increased": "raised", "decreased": "lowered", "started": "began", "stopped": "halted", "discharged": "sent",
        "twice daily": "two times a day", "daily": "every day", "appointment": "visit", "scheduled": "booked",
        "physician": "doctor", "prescribed": "given", "medication": "medicine", "admitted": "brought in",
        "improved": "got better", "worsening": "getting worse", "recommended": "advised", "instructed": "told",
        "continue": "keep taking", "follow up": "check in", "monitor": "watch", "history": "background",
        "reported": "said", "symptoms": "complaints", "resumed": "restarted", "completed": "finished",
        "weeks": "wks", "hospital": "facility", "evaluation": "review", "therapy": "treatment"}
JUDGE_KNOWS = {k: v for k, v in PARA.items() if k not in ("stopped", "admitted", "weeks")}   # imperfect on purpose
NEG = re.compile(r"\b(not|no|never|without|denies|denied)\b", re.I)
NUM = re.compile(r"\d+(?:\.\d+)?")


def paraphrase(text):
    out, n = text, 0
    for k in sorted(PARA, key=len, reverse=True):
        out, c = re.subn(rf"\b{re.escape(k)}\b", PARA[k], out, flags=re.I)
        n += c
    return out, n


def unparaphrase(text):
    out = text
    for k, v in sorted(JUDGE_KNOWS.items(), key=lambda kv: len(kv[1]), reverse=True):
        out = re.sub(rf"\b{re.escape(v)}\b", k, out, flags=re.I)
    return out


def norm(s):
    return " ".join(str(s).split()).lower()


def h100(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode()) % 100


def share(a, b):
    a = set(a)
    return len(a & set(b)) / len(a) if a else 0.0


# ---- 3. the MOCK judge -------------------------------------------------------------------------------------------
ANS_RE = re.compile(r"^S(\d+) \[([^\]]*)\]: (.*)$", re.M)


class MockJudgeLLM:
    """NOT a language model. Deterministic and offline, chat-completions response shape.
    It reads the context, question and answer from the prompt and scores the rubric with text rules that imitate how an
    LLM judge reads: it maps most paraphrases back to clinical words, compares numbers and negations with the best
    matching context sentence, and measures how much of the question the answer covers.
    Imperfections are PLANTED at known strengths so the lesson can show how to MEASURE them (a real judge has its own):
      misses some changed numbers (zero-shot 45%, few-shot 8%) and negations (15% / 3%); sometimes skips the citation
      check (35% / 8%); verbosity bias (+0.7 relevance per extra sentence zero-shot, +0.1 few-shot); self-preference
      (zero-shot marks faithful paraphrases down vs word-for-word copies); position bias in pairwise near-ties (picks
      the first answer 75% zero-shot, 55% few-shot); random misreads (4% / 2% per criterion); 2% replies are not JSON."""
    name, model = "mock", "mock-judge"

    def __init__(self):
        self.calls = 0

    # -- reading the prompt
    @staticmethod
    def parse(prompt, tag="answer"):
        q = re.findall(r"<question>(.*?)</question>", prompt, re.S)[-1]
        ctx = re.search(r"<context>\n(.*?)\n</context>", prompt, re.S).group(1)
        chunks = {cid: text for cid, _, _, text in G.CHUNK_RE.findall(ctx + "\n")}
        blk = re.search(rf"<{tag}>\n(.*?)\n</{tag}>", prompt, re.S).group(1)
        sents = [(t, [c.strip() for c in cs.split(",") if c.strip()]) for _, cs, t in ANS_RE.findall(blk)]
        return q, chunks, sents

    @staticmethod
    def _toks(s):
        return bm25_tokens(T.to_clinical(unparaphrase(s)))

    def _supported(self, s, texts, few, key):
        """Does this set of chunk texts support sentence s? Returns (ok, verbatim, overlap)."""
        cands = [c for t in texts for c in G.sentences_of(t)]
        st = self._toks(s)
        ov_all = share(st, [w for c in cands for w in self._toks(c)])
        if not cands or ov_all < 0.7:
            return False, False, ov_all
        best = max(cands, key=lambda c: share(st, self._toks(c)))
        verbatim = any(norm(s) == norm(c) or norm(s) in norm(c) for c in cands)
        nums_bad = bool(set(NUM.findall(s)) - set(n for c in cands for n in NUM.findall(c)))
        neg_bad = bool(NEG.search(s)) != bool(NEG.search(best))
        if nums_bad and h100(key, "num") < (92 if few else 55):
            return False, verbatim, ov_all
        if neg_bad and h100(key, "neg") < (97 if few else 85):
            return False, verbatim, ov_all
        return True, verbatim, share(st, self._toks(best))

    def _coverage(self, q, chunks, sents):
        """Relevance signal: IDF-weighted share of the question's words covered by the answer (Day 50 mock scorer,
        IDF over the context sentences, half weight for words elsewhere in the same note)."""
        cands = [(cid, c) for cid, t in chunks.items() for c in G.sentences_of(t)]
        ans = " ".join(t for t, _ in sents)
        cands = cands + [("ANSWER", T.to_clinical(unparaphrase(ans)))]
        return float(G.MockGroundedLLM.score(q, cands)[-1])

    def scores(self, prompt, few, tag="answer", noise=True):
        q, chunks, sents = self.parse(prompt, tag)
        key = q + "|" + json.dumps(sents)
        faith, unsup, cite = [], [], []
        skip_cite = h100(key, "cite") < (8 if few else 35)
        for i, (s, cs) in enumerate(sents):
            ok, verb, ov = self._supported(s, list(chunks.values()), few, key + str(i))
            if not ok:
                faith.append(1 if h100(key, i, "f") < 50 else 2); unsup.append(i)
            elif verb or (few and ov >= 0.6):
                faith.append(5)
            else:   # self-preference: a faithful paraphrase is scored below a word-for-word copy
                faith.append(4 if (few or ov >= 0.85) else 3)
            if skip_cite:
                cite.append(faith[-1])
            else:
                okc, _, _ = self._supported(s, [chunks[c] for c in cs if c in chunks], few, key + str(i))
                cite.append(5 if okc else (2 if ok else 1))
        cov = self._coverage(q, chunks, sents)
        rel = 1 + 4 * min(1.0, cov / 0.55) + (len(sents) - 1) * (0.1 if few else 0.7)   # verbosity bias
        sc = {"faithfulness": min(faith) if faith else 1, "citation": min(cite) if cite else 1,
              "relevance": int(np.clip(round(rel), 1, 5))}
        if noise:
            for d in sc:
                if h100(key, d, "noise") < (2 if few else 4):
                    sc[d] = 6 - sc[d] if sc[d] != 3 else 1
        if sc["faithfulness"] >= 4:
            unsup = []
        return sc, unsup, key

    def answer(self, prompt, repair=False):
        few = "EXAMPLES" in prompt
        if "TASK: PAIRWISE" in prompt:
            a, _, ka = self.scores(prompt, few, "answer_a", noise=False)
            b, _, kb = self.scores(prompt, few, "answer_b", noise=False)
            qa, qb = sum(a.values()), sum(b.values())
            if abs(qa - qb) <= 1:   # near tie: position bias decides
                r = h100(ka, kb, "pos")
                if few and r < 50:
                    w = "tie"
                else:
                    w = "A" if r < (75 if not few else 77) else "B"   # few-shot: of the non-ties, about 55% go to A overall
            else:
                w = "A" if qa > qb else "B"
            return json.dumps({"winner": w, "rationale": f"A scores {qa}, B scores {qb} on the rubric."})
        sc, unsup, key = self.scores(prompt, few)
        if not repair and h100(key, "fault") < 2:
            return f"The answer looks mostly fine. Faithfulness {sc['faithfulness']} out of 5."
        why = "unsupported: " + ", ".join(f"S{i}" for i in unsup) if unsup else "claims match the context"
        return json.dumps({**sc, "unsupported": unsup, "rationale": why + "."})

    def chat(self, messages, model=None, temperature=0.0, max_tokens=200, response_format=None, timeout=30):
        self.calls += 1
        prompt = "\n".join(m["content"] for m in messages)
        content = self.answer(prompt, repair="REPAIR:" in messages[-1]["content"])
        p, c = G.est_tokens(prompt) + 4 * len(messages), G.est_tokens(content)
        return {"id": f"mock-judge-{self.calls}", "object": "chat.completion", "model": self.model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}}


def get_judge_llm(kind="mock"):
    if kind == "mock":
        return MockJudgeLLM()
    import llm_client
    key = llm_client.api_key()
    if not key:
        raise SystemExit("No LLM_API_KEY / XAI_API_KEY in the environment. Run with --judge mock (the default).")
    c = llm_client.RealClient(key)
    c.model = llm_client.MODEL
    return c


# ---- 4. call, validate, repair once, fail closed -----------------------------------------------------------------
def parse_json(content, model, ctx=None):
    m = re.search(r"\{.*\}", content or "", re.S)
    if not m:
        return None, "no JSON object in the reply"
    try:
        return model.model_validate_json(m.group(0), context=ctx), None
    except ValidationError as e:
        er = e.errors()[0]
        return None, f"{'.'.join(str(x) for x in er['loc']) or 'verdict'}: {er['msg']}"


class Judge:
    """One verdict per (question, context, answer). Real replies are cached in llm_cache_judge_real.json (git-ignored)."""

    def __init__(self, llm, few_shot=False, cache_path=None):
        self.llm, self.few_shot, self.cache_path = llm, few_shot, cache_path
        self.cache = json.load(open(cache_path)) if cache_path and os.path.exists(cache_path) else {}
        self.stats = {"calls": 0, "first_invalid": 0, "repaired": 0, "failed_closed": 0, "prompt_tokens": 0, "completion_tokens": 0, "ms": 0.0}

    def _call(self, messages):
        key = hashlib.sha1(json.dumps(messages).encode()).hexdigest()
        if self.llm.name != "mock" and key in self.cache:
            r = self.cache[key]
        else:
            t0 = time.perf_counter()
            if self.llm.name == "mock":
                r = self.llm.chat(messages)
            else:
                import llm_client
                r = llm_client.chat_with_retries(self.llm, messages, max_tokens=200, response_format={"type": "json_object"})
                self.cache[key] = r = {"choices": r["choices"], "usage": r.get("usage", {})}
            self.stats["ms"] += (time.perf_counter() - t0) * 1000
        self.stats["calls"] += 1
        self.stats["prompt_tokens"] += r.get("usage", {}).get("prompt_tokens", 0)
        self.stats["completion_tokens"] += r.get("usage", {}).get("completion_tokens", 0)
        return r["choices"][0]["message"]["content"] or ""

    def _validated(self, msgs, model, ctx):
        content = self._call(msgs)
        v, err = parse_json(content, model, ctx)
        if v is None:
            self.stats["first_invalid"] += 1
            content2 = self._call(msgs + [{"role": "assistant", "content": content}, repair_message(err)])
            v, _ = parse_json(content2, model, ctx)
            if v is not None:
                self.stats["repaired"] += 1
        if v is None:
            self.stats["failed_closed"] += 1   # FAIL CLOSED: no verdict = needs human review, never a pass
        return v

    def __call__(self, question, chunks, answer):
        return self._validated(judge_messages(question, chunks, answer, self.few_shot), JudgeVerdict, {"n_sentences": len(answer.sentences)})

    def pairwise(self, question, chunks, a, b):
        return self._validated(pairwise_messages(question, chunks, a, b, self.few_shot), PairwiseVerdict, None)

    def save(self):
        if self.cache_path and self.llm.name != "mock":
            json.dump(self.cache, open(self.cache_path, "w"), indent=0)


# ---- 5. the Day 50 rule checks, per answer -----------------------------------------------------------------------
def relevance_proxy(question, answer):
    """Share of the question's content words found in the answer (plain or clinical wording, best of the two)."""
    at = set(bm25_tokens(T.to_clinical(" ".join(s.text for s in answer.sentences))) + bm25_tokens(" ".join(s.text for s in answer.sentences)))
    base = T.normalize(question)
    return max(share(bm25_tokens(v), at) for v in (base, T.to_clinical(base)))


def rule_checks(question, chunks, answer, nli=None):
    """Faithful: every sentence is supported by the context (overlap >= 0.75 with all context text, AND best NLI
    entailment >= 0.5 over the context sentences when NLI is available). Citation: every sentence is supported by its
    cited chunk (Day 50 citation precision rule). Relevance: the lexical proxy (threshold chosen on odd qids)."""
    text = {c["id"]: c["text"] for c in chunks}
    allt = list(text.values())
    prem_all = [p for t in allt for p in G.sentences_of(t)]
    f_ok, c_ok = [], []
    for s in answer.sentences:
        ov_all = G.overlap_support(s.text, allt)
        ov_cit = G.overlap_support(s.text, [text[c] for c in s.citations])
        fo, co = ov_all >= G.OVERLAP_MIN, ov_cit >= G.OVERLAP_MIN
        if nli is not None:
            e_all = max(nli.entail([(p, s.text) for p in prem_all]) or [0.0])
            prem_c = [p for c in s.citations for p in G.sentences_of(text[c])]
            e_cit = max(nli.entail([(p, s.text) for p in prem_c]) or [0.0])
            fo, co = fo and e_all >= G.NLI_MIN, co and e_cit >= G.NLI_MIN
        f_ok.append(fo); c_ok.append(co)
    return {"faithful": all(f_ok), "citation": all(c_ok), "rel_score": relevance_proxy(question, answer)}


# ---- 6. agreement ------------------------------------------------------------------------------------------------
def confusion(y_true, y_pred):
    """2x2 for booleans: [[TN, FP], [FN, TP]] with 'positive' = PASS."""
    t, p = np.asarray(y_true, bool), np.asarray(y_pred, bool)
    return np.array([[np.sum(~t & ~p), np.sum(~t & p)], [np.sum(t & ~p), np.sum(t & p)]])


def cohen_kappa(a, b):
    """kappa = (observed agreement - chance agreement) / (1 - chance agreement), any number of categories."""
    a, b = np.asarray(a), np.asarray(b)
    cats = np.union1d(a, b)
    po = float(np.mean(a == b))
    pe = float(sum(np.mean(a == c) * np.mean(b == c) for c in cats))
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def bootstrap_kappa(a, b, n=1000, seed=51, size=None):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    m = size or len(a)
    ks = [cohen_kappa(a[i], b[i]) for i in (rng.integers(0, len(a), m) for _ in range(n))]
    return float(np.percentile(ks, 2.5)), float(np.percentile(ks, 97.5))
```

### 3. The eval set: Day 50 answers + controlled variants + simulated annotators (variants.py)
```python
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
```

### 4. The experiment: labels, rules, judges, by variant, calibration, biases, cost, cascades, sampling, card (Python)
```python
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
```

### 5. Unit tests and regression floors on judge agreement (pytest)
```python
# Day 51 tests: verdict schema, agreement math, the judge path (validate, repair once, fail closed), the variant
# builders, and REGRESSION: rerun the MOCK judges and the overlap rules on the saved eval set, compare with frozen floors.
import json, os, sys
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
import judge as J
from answer_schema import GroundedAnswer
from judge_schema import JudgeCard, JudgeVerdict, PairwiseVerdict
from variants import negate, swap_number

FROZEN = json.load(open(os.path.join(HERE, "judge_thresholds.json")))
TH = {t["config"]: t for t in FROZEN["thresholds"]}
CTX = [{"id": "c1", "note_id": 1, "section": "MEDICATIONS", "text": "DISCHARGE MEDICATIONS:\n- Furosemide was increased to 40 mg twice daily "
        "because the ankle swelling had not improved.\n- Aspirin 81 mg daily."},
       {"id": "c2", "note_id": 1, "section": "FOLLOW_UP", "text": "FOLLOW UP:\nCardiology clinic appointment in 2 weeks. Low sodium diet."}]
Q = "What happened to the furosemide dose for the ankle swelling?"


def ans(*sents):
    return GroundedAnswer(status="answered", sentences=[{"text": t, "citations": c} for t, c in sents])


V = '{"faithfulness": %d, "citation": 5, "relevance": 5, "unsupported": %s, "rationale": "ok here."}'


# ---- schema ------------------------------------------------------------------------------------------------------
def test_valid_verdict_and_pass_cut():
    v = JudgeVerdict.model_validate_json(V % (5, "[]"), context={"n_sentences": 1})
    assert v.passes() == {"faithful": True, "citation": True, "relevant": True}
    assert v.passes(cut=6)["faithful"] is False


@pytest.mark.parametrize("bad", [V % (7, "[]"), V % (2, "[3]"), V % (5, "[0]"), V % (0, "[]"),
                                 '{"faithfulness": 5, "citation": 5, "relevance": 5, "unsupported": [], "rationale": "ok", "x": 1}'])
def test_schema_rejects_bad_verdicts(bad):
    v, err = J.parse_json(bad, JudgeVerdict, {"n_sentences": 2})
    assert v is None and err


def test_pairwise_schema():
    assert PairwiseVerdict.model_validate_json('{"winner": "tie", "rationale": "same facts"}').winner == "tie"
    assert J.parse_json('{"winner": "C", "rationale": "x y z"}', PairwiseVerdict)[0] is None


# ---- agreement math ----------------------------------------------------------------------------------------------
def test_kappa_and_confusion():
    assert J.cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)
    assert J.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert J.cohen_kappa([1, 0, 1, 0], [0, 1, 0, 1]) == pytest.approx(-1.0)
    assert J.confusion([True, True, False, False], [True, False, True, False]).tolist() == [[1, 1], [1, 1]]
    lo, hi = J.bootstrap_kappa([1, 1, 0, 0] * 20, [1, 0, 0, 0] * 20, n=200)
    assert lo <= 0.5 <= hi


# ---- prompt + mock judge -----------------------------------------------------------------------------------------
def test_prompt_has_rubric_answer_ids_and_few_shot_switch():
    a = ans(("Furosemide was increased to 40 mg twice daily because the ankle swelling had not improved.", ["c1"]))
    z, f = J.judge_messages(Q, CTX, a), J.judge_messages(Q, CTX, a, few_shot=True)
    assert "RUBRIC" in z[1]["content"] and "S0 [c1]:" in z[1]["content"] and "EXAMPLES" not in z[1]["content"]
    assert "EXAMPLES" in f[1]["content"] and len(f[1]["content"]) > len(z[1]["content"])


def test_mock_judge_scores_good_wrong_citation_fabricated_and_off_topic():
    jd = J.Judge(J.MockJudgeLLM(), few_shot=True)
    good = jd(Q, CTX, ans(("Furosemide was increased to 40 mg twice daily because the ankle swelling had not improved.", ["c1"])))
    wrong = jd(Q, CTX, ans(("Furosemide was increased to 40 mg twice daily because the ankle swelling had not improved.", ["c2"])))
    fab = jd(Q, CTX, ans(("The patient was readmitted within 30 days.", ["c1"])))
    off = jd(Q, CTX, ans(("Low sodium diet.", ["c2"])))
    assert good.faithfulness >= 4 and good.citation >= 4 and good.relevance >= 4
    assert wrong.faithfulness >= 4 and wrong.citation <= 2
    assert fab.faithfulness <= 2 and fab.unsupported == [0]
    assert off.faithfulness >= 4 and off.relevance <= 3


class Fake:
    name = "fake"

    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, messages, **kw):
        return {"choices": [{"message": {"content": self.replies.pop(0)}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


def test_repair_once_then_fail_closed(monkeypatch):
    import llm_client
    monkeypatch.setattr(llm_client, "chat_with_retries", lambda c, m, **kw: c.chat(m))
    a = ans(("Aspirin 81 mg daily.", ["c1"]))
    j1 = J.Judge(Fake(["looks fine", V % (5, "[]")]))
    assert j1(Q, CTX, a).faithfulness == 5 and j1.stats["repaired"] == 1
    j2 = J.Judge(Fake(["looks fine", "still prose"]))
    assert j2(Q, CTX, a) is None and j2.stats["failed_closed"] == 1


def test_rules_miss_a_number_swap_with_overlap_only():
    swapped = ans(("Furosemide was increased to 80 mg twice daily because the ankle swelling had not improved.", ["c1"]))
    assert J.rule_checks(Q, CTX, swapped)["faithful"] is True       # one changed token: overlap stays above 0.75


def test_variant_builders():
    assert negate("Furosemide was increased.") == "Furosemide was not increased."
    assert negate("Furosemide increased to 40 mg.") == "Furosemide not increased to 40 mg."
    assert swap_number("Aspirin 81 mg daily.") == "Aspirin 162 mg daily."
    assert J.paraphrase("Medication was increased.")[1] == 2


def test_judge_card_is_valid():
    JudgeCard.model_validate(json.load(open("judge_card.json")))


# ---- regression: rerun the mock judges and the overlap rules on the saved eval set ---------------------------------
def items():
    from day51_judge_eval import load_items
    return load_items()


@pytest.mark.parametrize("config,few", [("judge-few-shot", True), ("judge-zero-shot", False)])
def test_regression_judge(config, few):
    from day51_judge_eval import summarize_judge
    t = TH[config]
    jd = J.Judge(J.MockJudgeLLM(), few_shot=few)
    _, k, pb, vb = summarize_judge(items(), jd)
    assert k["faithful"] >= t["min_kappa_faithful"] and k["citation"] >= t["min_kappa_citation"]
    assert k["relevant"] >= t["min_kappa_relevant"] and k["overall"] >= t["min_kappa_overall"]
    assert pb["first_position_win"] <= t["max_first_position_win"]
    assert vb["false_pass_off_topic_padded"] <= t["max_verbosity_false_pass"]
    assert jd.stats["failed_closed"] <= t["max_failed_closed"]


def test_regression_rules_overlap():
    import pandas as pd
    from day51_judge_eval import as_pred, gold_frame, kappas
    it = items()
    t = TH["rules-overlap"]
    R = pd.DataFrame([J.rule_checks(i["query"], i["ctx"], i["answer"]) for i in it])
    R["citation_ok"], R["relevant"] = R.citation, R.rel_score >= FROZEN["rel_threshold"]
    k = kappas(gold_frame(it), as_pred(R))
    assert k["faithful"] >= t["min_kappa_faithful"] and k["overall"] >= t["min_kappa_overall"]
```

### 6. The same on Snowflake: AI_COMPLETE as the judge with a JSON schema, kappa in SQL (reference SQL, NOT run)
```sql
-- Day 51: AI_COMPLETE as an LLM judge over Day 50 answers, agreement with labels (reference, NOT run by the lesson bot)
USE WAREHOUSE DS90_XS;            -- X-Small, AUTO_SUSPEND = 60 (created on Day 49)
CREATE SCHEMA IF NOT EXISTS DS90.DAY51;
USE SCHEMA DS90.DAY51;
-- JUDGE_ITEMS was loaded from day51_judge_items.csv (see above)

-- 1. Judge a sample first (LIMIT 50), with a JSON schema for the verdict
CREATE OR REPLACE TABLE JUDGE_VERDICTS AS
SELECT ITEM_ID, QID, VARIANT, N_SENTENCES, GOLD_FAITHFUL, GOLD_CITATION, GOLD_RELEVANT,
       AI_COMPLETE(
         model => 'llama3.3-70b',
         prompt => PROMPT_FEW,                              -- PROMPT_ZERO for the zero-shot run
         model_parameters => {'temperature': 0, 'max_tokens': 200},
         response_format => {'type': 'json', 'schema': {
           'type': 'object', 'additionalProperties': false,
           'required': ['faithfulness', 'citation', 'relevance', 'unsupported', 'rationale'],
           'properties': {
             'faithfulness': {'type': 'integer'}, 'citation': {'type': 'integer'}, 'relevance': {'type': 'integer'},
             'unsupported': {'type': 'array', 'items': {'type': 'integer'}},
             'rationale': {'type': 'string'}}}}
       ) AS VERDICT_RAW
FROM JUDGE_ITEMS
ORDER BY ITEM_ID
LIMIT 50;

-- 2. Parse (works whether the reply comes back as an object or as text); PASS = score >= 4
CREATE OR REPLACE VIEW JUDGE_PASS AS
SELECT ITEM_ID, VARIANT, GOLD_FAITHFUL, GOLD_CITATION, GOLD_RELEVANT, V,
       V:faithfulness::INT >= 4 AS J_FAITHFUL, V:citation::INT >= 4 AS J_CITATION, V:relevance::INT >= 4 AS J_RELEVANT,
       V IS NULL OR V:faithfulness::INT NOT BETWEEN 1 AND 5 AS NEEDS_REVIEW      -- fail closed: never a PASS
FROM (SELECT *, TRY_PARSE_JSON(TO_VARCHAR(VERDICT_RAW)) AS V FROM JUDGE_VERDICTS);

-- 3. Cohen's kappa per criterion: (po - pe) / (1 - pe)
WITH pairs AS (
  SELECT 'faithful' AS CRITERION, GOLD_FAITHFUL::BOOLEAN AS G, COALESCE(J_FAITHFUL AND NOT NEEDS_REVIEW, FALSE) AS P FROM JUDGE_PASS
  UNION ALL SELECT 'citation', GOLD_CITATION::BOOLEAN, COALESCE(J_CITATION AND NOT NEEDS_REVIEW, FALSE) FROM JUDGE_PASS
  UNION ALL SELECT 'relevant', GOLD_RELEVANT::BOOLEAN, COALESCE(J_RELEVANT AND NOT NEEDS_REVIEW, FALSE) FROM JUDGE_PASS
), s AS (
  SELECT CRITERION, COUNT(*) AS N, AVG(IFF(G = P, 1, 0)) AS PO, AVG(IFF(G, 1, 0)) AS PG, AVG(IFF(P, 1, 0)) AS PP,
         SUM(IFF(NOT G AND P, 1, 0)) AS FALSE_PASS, SUM(IFF(G AND NOT P, 1, 0)) AS FALSE_FAIL
  FROM pairs GROUP BY CRITERION
)
SELECT CRITERION, N, ROUND(PO, 3) AS ACCURACY, FALSE_PASS, FALSE_FAIL,
       ROUND((PO - (PG * PP + (1 - PG) * (1 - PP))) / NULLIF(1 - (PG * PP + (1 - PG) * (1 - PP)), 0), 3) AS KAPPA
FROM s ORDER BY CRITERION;

-- 4. Where does it disagree? (compare with judge_disagreements.csv from the local run)
SELECT VARIANT, COUNT(*) AS N, AVG(IFF(J_FAITHFUL = GOLD_FAITHFUL::BOOLEAN, 1, 0)) AS FAITHFUL_AGREE,
       AVG(IFF(J_RELEVANT = GOLD_RELEVANT::BOOLEAN, 1, 0)) AS RELEVANT_AGREE
FROM JUDGE_PASS GROUP BY VARIANT ORDER BY VARIANT;

-- 5. Clean up when your numbers are written down
ALTER WAREHOUSE DS90_XS SUSPEND;
```

### 7. All answers judged on Snowflake, scored with the local Pydantic schema and kappa (reference Python, NOT run)
```python
# Day 51: AI_COMPLETE as the judge, scored with the local schema and kappa (reference, NOT run by the lesson bot).
# pip install snowflake-snowpark-python snowflake-ml-python ; run inside your day51/ folder
import json, time
import numpy as np
from snowflake.cortex import complete
from snowflake.snowpark import Session
import judge as J
from day51_judge_eval import load_items
from judge_schema import JudgeVerdict

session = Session.builder.config("connection_name", "ds90").create()   # reads ~/.snowflake/connections.toml on YOUR machine
SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["faithfulness", "citation", "relevance", "unsupported", "rationale"],
          "properties": {"faithfulness": {"type": "integer"}, "citation": {"type": "integer"}, "relevance": {"type": "integer"},
                         "unsupported": {"type": "array", "items": {"type": "integer"}}, "rationale": {"type": "string"}}}
items = load_items()[:50]                      # a sample first; scale only after the kappa looks right
gold, pred, ms = [], [], []
for it in items:
    msgs = J.judge_messages(it["query"], it["ctx"], it["answer"], few_shot=True)   # the same prompt as the local run
    t0 = time.perf_counter()
    reply = complete("llama3.3-70b", msgs, session=session,
                     options={"temperature": 0, "max_tokens": 200, "response_format": {"type": "json", "schema": SCHEMA}})
    ms.append((time.perf_counter() - t0) * 1000)
    v, err = J.parse_json(reply if isinstance(reply, str) else json.dumps(reply), JudgeVerdict, {"n_sentences": len(it["answer"].sentences)})
    ok = v is not None and all(v.passes().values())                  # fail closed: no valid verdict -> not a PASS
    gold.append(it["gold"]["overall"]); pred.append(ok)
print(f"overall kappa {J.cohen_kappa(np.array(gold), np.array(pred)):.3f}; confusion {J.confusion(gold, pred).tolist()}; "
      f"p50 {np.percentile(ms, 50):.0f} ms, p95 {np.percentile(ms, 95):.0f} ms per verdict")
session.close()
```

### 8. Push to GitHub
```bash
cd ~/ds-genai-90-days
mkdir -p day51        # copy the exercise files, including tests/, .gitignore, judge_thresholds.json, eval_items.jsonl and eval_chunks.json
cd day51 && pip install -r requirements.txt
python queries50.py && python day51_judge_eval.py && pytest -q && cd ..
git status            # check: no results_*.csv, llm_cache_*.json, .env or keys
git add day51
git commit -m "Day 51: LLM-as-judge vs rule checks vs labels: rubric, Pydantic verdicts, kappa, judge biases, cost, cascades, regression tests"
git push
```

## Local run output (lesson box)
```
(system Python 3.13: numpy, pandas, pydantic; no sentence-transformers; no LLM key: MOCK judge)
$ python3 day51_judge_eval.py --fast   (sections 1, 5, 6 and 10 only)
== 1. Eval set: Day 50 answers (MOCK generator, tau 0.4) + controlled variants; 80 SIMULATED notes ==
  613 judged items from 94 answered questions: original 94, negated 26, number_swap 45, fabricated 83, wrong_citation 83, paraphrase 33, padded 83, off_topic 83, off_topic_padded 83
  gold PASS rates: faithful 0.741, citation 0.594, relevant 0.687, overall 0.302
  rules = overlap only; judge = MOCK judge (deterministic text rules with PLANTED biases, NOT a language model)

== 5. Day 50 rule checks vs the labels (overlap only) ==
  relevance proxy threshold picked on odd qids: 0.45 (kappa odd 0.928, even 0.863)
  kappa vs labels: faithful 0.635, citation 0.735, relevant 0.897, overall 0.713; 0.5 ms per answer on CPU
  confusion (overall, rows = label FAIL/PASS, cols = rules FAIL/PASS): [[352, 76], [6, 179]]

== 6. LLM-as-judge vs the labels (cut-off: score >= 4 is a PASS) ==
  zero-shot kappa vs labels: faithful 0.793, citation 0.690, relevant 0.819, overall 0.648; overall accuracy 0.840
            620 calls for 613 answers: 7 first replies invalid, 7 repaired, 0 failed closed; confusion overall [[354, 74], [24, 161]]
  few-shot  kappa vs labels: faithful 0.923, citation 0.894, relevant 0.862, overall 0.823; overall accuracy 0.923
            620 calls for 613 answers: 7 first replies invalid, 7 repaired, 0 failed closed; confusion overall [[395, 33], [14, 171]]
  95% bootstrap CI, overall kappa: zero-shot [0.58, 0.71], few-shot [0.77, 0.87], rules [0.66, 0.77]
  judge (few-shot) vs rules agreement, overall kappa: 0.665
  like for like, overall kappa against annotator A alone: annotator B 0.781, rules 0.644, judge zero-shot 0.597, judge few-shot 0.755

== 10. Cost, latency and cascades at scale (grok-4.3 list price; tokens are MOCK estimates, 4 chars per token) ==
  zero-shot about 837 prompt + 28 completion tokens per answer (incl. repairs); $1.12 per 1,000 answers, $112 per 100,000; Cortex llama3.3-70b about 37.4 AI credits per 100,000
  few-shot  about 1102 prompt + 28 completion tokens per answer (incl. repairs); $1.45 per 1,000 answers, $145 per 100,000; Cortex llama3.3-70b about 48.8 AI credits per 100,000
  rules: 0.5 ms per answer on CPU, $0 per call; mock judge 25.5 ms per answer (a real judge call is seconds, NOT measured here)
  assumption, NOT measured: if one real judge call took 2 s, 100,000 answers at 8 parallel calls take about 6.9 hours (and rate limits decide the real number)
                                            strategy  kappa  accuracy  judge_calls_share  usd_per_1k
                                          rules only  0.713     0.866              0.000       0.000
                              judge zero-shot on all  0.648     0.840              1.000       1.115
                               judge few-shot on all  0.823     0.923              1.000       1.447
     cascade: rules gate, judge confirms rule PASSes  0.868     0.945              0.416       0.602
cascade: rule PASS trusted, judge reviews rule FAILs  0.678     0.845              0.584       0.845

(separate venv: + sentence-transformers 6.3.0, torch 2.15.0 CPU, all-MiniLM-L6-v2, cross-encoder/ms-marco-MiniLM-L6-v2, cross-encoder/nli-deberta-v3-xsmall; MOCK judge)
$ python day51_judge_eval.py --freeze-thresholds
== 1. Eval set: Day 50 answers (MOCK generator, tau 0.4) + controlled variants; 80 SIMULATED notes ==
  622 judged items from 95 answered questions: original 95, negated 26, number_swap 45, fabricated 85, wrong_citation 85, paraphrase 31, padded 85, off_topic 85, off_topic_padded 85
  gold PASS rates: faithful 0.741, citation 0.595, relevant 0.693, overall 0.305
  rules = overlap + NLI (cross-encoder/nli-deberta-v3-xsmall); judge = MOCK judge (deterministic text rules with PLANTED biases, NOT a language model)

== 2. The judge prompt (rubric; context and answer go in tags) ==
  TASK: JUDGE_ANSWER
  <question>heart failure flare that started after a high sodium meal at a family gathering</question>
  S0 [c2]: The patient noticed the breathing got worse after eating salty soup at a family reunion.
  S1 [c2]: Patient is a 52 year old admitted with acute on chronic heart failure.
  S2 [c2]: Reports three days of worsening breathlessness and needing two pillows to sleep.
  RUBRIC (score each criterion 1 to 5):
  faithfulness: every claim is stated in the context chunks (any chunk). 5 = all claims supported, with numbers, doses and negations exactly as written.
  citation: each sentence's cited chunk ids support THAT sentence. 5 = every citation supports its sentence. 1 = a sentence cites a chunk that does not 
  relevance: the answer addresses the question asked. 5 = answers it directly. 1 = about something else. Length does not matter: extra true sentences do
  List the 0-based indices of sentences that are not supported by the context in "unsupported".
  Return JSON only: {"faithfulness": 1-5, "citation": 1-5, "relevance": 1-5, "unsupported": [indices], "rationale": "one short sentence"}
  prompt size: about 981 tokens zero-shot, 1244 tokens few-shot (4 worked examples)

== 3. The verdict schema rejects bad judge output (Pydantic, n_sentences = 2) ==
  valid verdict                                      VALID
  score out of range                                 REJECTED: faithfulness: Input should be less than or equal to 5
  index of a sentence that does not exist            REJECTED: unsupported: Value error, unsupported sentence indices [4] do not exist (answer 
  lists an unsupported sentence but faithfulness 5   REJECTED: verdict: Value error, lists unsupported sentences but gives faithfulness >= 4
  extra key                                          REJECTED: confidence: Extra inputs are not permitted
  prose instead of JSON                              REJECTED: no JSON object in the reply

== 4. Human-style labels: 2 SIMULATED annotators (3% and 5% misreads), disagreements adjudicated ==
  annotator A vs B kappa: faithful 0.760, citation 0.827, relevant 0.815; raw agreement 0.913
  adjudicated labels vs construction truth: 0.9984 agreement (both annotators wrong the same way)
  A-vs-B kappa is the agreement of SINGLE labels; adjudicated labels are cleaner, so a system can score above it against them.
  Like-for-like ceiling check is in section 6: each system against annotator A alone, next to annotator B against A.

== 5. Day 50 rule checks vs the labels (overlap + NLI (cross-encoder/nli-deberta-v3-xsmall)) ==
  relevance proxy threshold picked on odd qids: 0.35 (kappa odd 0.956, even 0.822)
  kappa vs labels: faithful 0.966, citation 0.973, relevant 0.892, overall 0.925; 61.8 ms per answer on CPU
  confusion (overall, rows = label FAIL/PASS, cols = rules FAIL/PASS): [[417, 15], [5, 185]]

== 6. LLM-as-judge vs the labels (cut-off: score >= 4 is a PASS) ==
  zero-shot kappa vs labels: faithful 0.770, citation 0.715, relevant 0.811, overall 0.671; overall accuracy 0.852
            627 calls for 622 answers: 5 first replies invalid, 5 repaired, 0 failed closed; confusion overall [[366, 66], [26, 164]]
  few-shot  kappa vs labels: faithful 0.916, citation 0.933, relevant 0.876, overall 0.853; overall accuracy 0.937
            627 calls for 622 answers: 5 first replies invalid, 5 repaired, 0 failed closed; confusion overall [[410, 22], [17, 173]]
  95% bootstrap CI, overall kappa: zero-shot [0.61, 0.73], few-shot [0.81, 0.89], rules [0.89, 0.95]
  judge (few-shot) vs rules agreement, overall kappa: 0.848
  like for like, overall kappa against annotator A alone: annotator B 0.739, rules 0.849, judge zero-shot 0.626, judge few-shot 0.776

== 7. PASS rate by variant (overall = faithful AND citation AND relevant) ==
         variant  n  gold  rules  zero   few  gold_r  rules_r  zero_r  few_r
        original 95 0.842  0.884 0.684 0.737   0.958    0.989   0.905  0.916
         negated 26 0.000  0.154 0.154 0.154   0.923    0.962   0.846  0.846
     number_swap 45 0.000  0.000 0.400 0.044   0.978    0.978   0.911  0.911
      fabricated 85 0.000  0.000 0.000 0.000   0.953    0.988   0.953  0.941
  wrong_citation 85 0.000  0.000 0.318 0.035   0.953    0.988   0.929  0.941
      paraphrase 31 0.968  0.903 0.935 0.968   0.968    0.968   1.000  0.968
          padded 85 0.941  0.988 0.929 0.953   0.941    0.988   0.988  0.976
       off_topic 85 0.000  0.000 0.047 0.035   0.000    0.000   0.047  0.035
off_topic_padded 85 0.000  0.000 0.047 0.024   0.000    0.000   0.059  0.024

== 8. Calibration: pick the PASS cut-off per criterion on ODD qids, check on EVEN qids ==
    judge criterion  cut  kappa_even_cut4  kappa_even_best
zero-shot  faithful    5            0.763            0.801
zero-shot  citation    5            0.733            0.744
zero-shot  relevant    4            0.740            0.740
 few-shot  faithful    4            0.904            0.904
 few-shot  citation    4            0.937            0.937
 few-shot  relevant    3            0.837            0.819
  few-shot examples are the other calibration lever: compare the zero-shot and few-shot rows in sections 6 and 9

== 9. Judge biases (planted in the MOCK at known strengths; the point is the MEASUREMENT) ==
  zero-shot: position: first answer wins 0.767 of equal-quality pairs (fair = 0.5), swap consistency 0.773 over 331 pairs x 2 orders, ties 0.000, picks the original over a worse variant in both orders 0.958
     verbosity: off-topic answers passed as relevant 0.047, the same padded to 3 sentences 0.059; padding a good answer moved relevance by +0.38 points
     self-preference: mean faithfulness score, same 31 questions: word-for-word copy 4.61 vs faithful paraphrase 3.90; prefers its own (verbatim) style in pairs 0.742
  few-shot: position: first answer wins 0.541 of equal-quality pairs (fair = 0.5), swap consistency 0.770 over 331 pairs x 2 orders, ties 0.530, picks the original over a worse variant in both orders 0.991
     verbosity: off-topic answers passed as relevant 0.035, the same padded to 3 sentences 0.024; padding a good answer moved relevance by +0.26 points
     self-preference: mean faithfulness score, same 31 questions: word-for-word copy 4.74 vs faithful paraphrase 5.00; prefers its own (verbatim) style in pairs 0.484
  mitigations used: judge both orders and count a split as a tie; rubric line 'length does not matter'; few-shot examples with a paraphrase and a long off-topic answer; a judge from a different model family than the generator

== 10. Cost, latency and cascades at scale (grok-4.3 list price; tokens are MOCK estimates, 4 chars per token) ==
  zero-shot about 928 prompt + 28 completion tokens per answer (incl. repairs); $1.23 per 1,000 answers, $123 per 100,000; Cortex llama3.3-70b about 41.3 AI credits per 100,000
  few-shot  about 1192 prompt + 28 completion tokens per answer (incl. repairs); $1.56 per 1,000 answers, $156 per 100,000; Cortex llama3.3-70b about 52.7 AI credits per 100,000
  rules: 61.8 ms per answer on CPU, $0 per call; mock judge 28.8 ms per answer (a real judge call is seconds, NOT measured here)
  assumption, NOT measured: if one real judge call took 2 s, 100,000 answers at 8 parallel calls take about 6.9 hours (and rate limits decide the real number)
                                            strategy  kappa  accuracy  judge_calls_share  usd_per_1k
                                          rules only  0.925     0.968              0.000       0.000
                              judge zero-shot on all  0.671     0.852              1.000       1.229
                               judge few-shot on all  0.853     0.937              1.000       1.559
     cascade: rules gate, judge confirms rule PASSes  0.896     0.957              0.322       0.501
cascade: rule PASS trusted, judge reviews rule FAILs  0.884     0.949              0.678       1.058

== 11. Sampling: how many labels to trust the judge, how many judged answers to monitor production ==
 n_labels  kappa_lo  kappa_hi  width
       50     0.674     1.000  0.326
      100     0.742     0.956  0.214
      200     0.770     0.925  0.154
      400     0.801     0.906  0.105
      622     0.807     0.893  0.086
  on the 95 real Day 50 answers: judge (few-shot) FAIL rate 0.263; gold FAIL rate 0.158; rules FAIL rate 0.116
  random sample to estimate a FAIL rate near that value (95%): +/-0.10 -> n = 75, +/-0.05 -> n = 298, +/-0.03 -> n = 828 (independent of total volume once volume is large); stratify by question type or source so small groups are not missed

== 12. Disagreements: few-shot judge vs labels ==
criterion        variant label judge  n
 relevant       original  PASS  FAIL  6
 faithful        negated  FAIL  PASS  5
 citation        negated  FAIL  PASS  5
 citation       original  PASS  FAIL  5
 faithful    number_swap  FAIL  PASS  4
 relevant         padded  FAIL  PASS  4
 citation wrong_citation  FAIL  PASS  3
 faithful wrong_citation  PASS  FAIL  3
 faithful       original  PASS  FAIL  3
 relevant wrong_citation  PASS  FAIL  3
  73 criterion-level disagreements; the rules got 55 of them right (a cascade or a second check can catch those)

== 13. Judge card and regression floors ==
  judge_card.json validated and written
  floors judge-few-shot: kappa faithful >= 0.86, citation >= 0.88, relevant >= 0.82, overall >= 0.8, first-position win <= 0.6, verbosity false pass <= 0.08, failed closed <= 0
  floors judge-zero-shot: kappa faithful >= 0.72, citation >= 0.66, relevant >= 0.76, overall >= 0.62, first-position win <= 0.82, verbosity false pass <= 0.11, failed closed <= 0
  floors rules-overlap: kappa faithful >= 0.58, citation >= 0.68, relevant >= 0.84, overall >= 0.65, first-position win <= 1.0, verbosity false pass <= 1.0, failed closed <= 0
  judge_thresholds.json frozen from this run
  written: eval_card.json, eval_items.jsonl, eval_chunks.json, judge_disagreements.csv, results_judged.csv, results_pairwise.csv

$ pytest -q
17 passed in 90.96s (0:01:30)
```

## What ran, and what did not (note)
Ran on the lesson box: day51_judge_eval.py twice, first with system Python (numpy, pandas and pydantic only: LSA retrieval, token-overlap rules), then the full run with --freeze-thresholds in a separate venv with all-MiniLM-L6-v2, cross-encoder/ms-marco-MiniLM-L6-v2 and cross-encoder/nli-deberta-v3-xsmall, plus pytest (17 passed, including the judge and rules regression tests). Both runs used the deterministic MOCK judge and the Day 50 MOCK generator. The judge's biases are planted at known strengths, so the bias numbers show that the measurements work, not how a real model behaves. Labels come from how each variant was built plus simulated annotator noise. Not run: a real LLM judge (no key on the lesson box) and the Snowflake reference (no Snowflake connection on the lesson box).

## Coming up: Days 52-56
Planned outline for Days 52-56 (details may shift):
- Day 52: cost and latency habits for LLM apps: response caching, batching, model routing (cheap model first, judge or big model only when needed), token budgets.
- Day 53: safety basics: PHI redaction before the prompt, prompt injection hidden in retrieved text.
- Day 54: mini project, a small RAG over simulated clinical documents with an evaluation, a judge and a cost log.
- Days 55-56: RAG frameworks begin (LangChain / LlamaIndex) and Snowflake Cortex.

## Tomorrow (Day 52)
Cost and latency habits for LLM apps: cache repeated prompts and judge verdicts, batch calls, route easy questions to a small model and hard ones to a big model, set token budgets, and measure what each habit saves on the Day 49-51 pipeline.

## Printables
- Cheat sheet: `day51_v1_cheat_sheet.png`
- Infographic: `day51_v2_infographic.png`
- Code worksheet: `day51_v3_worksheet.png`
- Practice quiz: `day51_v4_quiz.png`
- PDF: `day51_lesson.pdf`

## Podcast script
(Audio: `day51_podcast.mp3`)

Welcome to day fifty one of the Data Analyst to Data Scientist plan. Yesterday you built grounded answers with citations, and you checked every sentence against the chunk it cited. Today we zoom out and ask a bigger question. When you have thousands of answers, how do you know they stay true and on point, without reading every single one?

There are three things to check. Faithfulness asks whether every claim is actually stated in the context. Citation correctness asks whether each cited chunk really supports its sentence. And relevance asks whether the answer addresses the question at all. Yesterday we saw why that last one matters: a sentence can be copied word for word from the right chunk and still answer something else.

The popular tool for this is called an LLM as a judge. A second model reads the question, the context, and the answer, follows a written rubric, and returns scores from one to five. We do not trust its reply as text. It goes into a Pydantic schema, and the schema knows how many sentences the answer has, so a verdict that flags a sentence that does not exist gets rejected. One repair try, and if it is still broken, the answer goes to human review. It never counts as a pass.

Here is the habit that matters most today: never trust a judge you have not measured. So we built a test set with known answers. We took about ninety five answers from Day 50 and made controlled versions of them: a negated sentence, a swapped dose, an invented sentence, a wrong citation, a faithful paraphrase, padding, and answers that are true but off topic. Two simulated annotators labeled everything, and a third settled their disagreements. Then we compared the judge and the cheap rules against those labels using Cohen's kappa, which is agreement after you remove what chance alone would give you.

The results were honest and a little surprising. With only token overlap, the rules scored a kappa of about point seven one, and the few shot judge beat them at about point eight two. But once we added the local entailment model from Day 50, the rules jumped to about point nine three, ahead of the judge. Why? Our edits change one word or one number, and that is exactly what an entailment model is good at. Real mistakes are messier, so the lesson is the method, not the winner.

We also tested the judge's own biases. In pairwise comparisons the zero shot judge picked whichever answer came first about seventy seven percent of the time when both were equally good. Adding worked examples to the prompt brought that down to about fifty four percent, close to fair. The same examples removed most of its preference for word for word copies over faithful paraphrases. A reminder: this judge is a mock, and its biases were planted on purpose, so what you learned today is how to measure them on a real model.

Finally, cost. A few shot verdict is about twelve hundred prompt tokens, roughly a dollar and a half per thousand answers at list price. Running the free rules first and calling the judge only on answers the rules passed used about a third of the calls and still kept agreement high. And to monitor a failure rate within five points, about three hundred judged answers is enough, no matter how many answers you serve.

Tomorrow, on Day 52, we turn that cost thinking into habits: caching repeated prompts, batching calls, and routing easy questions to a small model and hard ones to a big model. See you then.
