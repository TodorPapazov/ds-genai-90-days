# Day 52: Cost and latency habits for LLM apps: exact and semantic response caching (embedding similarity threshold plus an entity guard, versioned keys), token budgets and output caps, model routing (rule router, small-first cascade, judge only when needed), static-prefix prompt caching, batching and the Batch API, measured as tokens, list-price cost, p50/p95 latency, hit rate and quality with pytest regression floors on simulated discharge summaries

## Concept
Every LLM call costs input tokens x price + output tokens x price and seconds of waiting. Today you take the Day 49-51 grounded answer pipeline and cut both with five habits, measuring each one on the same simulated request log (1,000 requests over the Day 50 questions: verbatim repeats, case and punctuation changes, rewordings, and near misses that look the same but ask something different). 1. Exact cache: key = prompt version + scope + the normalized question (case, spaces, punctuation ignored; numbers kept), and every entry remembers the note versions it was built from, so an updated note turns into a miss, never a stale answer. 2. Semantic cache: reuse the answer of the nearest past question when the embedding cosine similarity clears a threshold chosen on one fold, plus an entity guard: numbers, negations and opposite words must match. 3. Token budget: trim the context to the sentences that cover the question (same chunk ids, so citations still work) and cap the output with room to spare. 4. Model routing: a cheap model first and the big model (or a judge) only when needed: a rule router that reads the question, or a cascade that escalates on observable signals (fail closed, unsupported sentence, abstain). 5. Prompt order and batching: static instructions first so the provider can bill a repeated prefix at the cached rate; concurrency for live traffic; packing several items per call and the Batch API for offline jobs. Lesson-box run (MiniLM semantic cache, MOCK small and big models priced as grok-4.3 and grok-4.7 roles, assumed latency): $2.13 -> $0.16 per 1,000 requests (92% less), p95 latency 4.48 -> 1.89 s, cache hit rate 0.68 with 0.3% wrong hits, quality 0.754 -> 0.728 (most of the drop from routing). Without the guard 22% of requests got another question's answer; without note versions 196 stale answers were served. pytest: 14 passed. Caveats: the models are mocks with a planted quality gap, latency is simulated from a formula, tokens are characters / 4. No real LLM and no Snowflake query was run. Next: Day 53, safety basics (PHI redaction before the prompt, prompt injection hidden in retrieved text).

## Five habits, what they save, what they risk
| Habit | Saves | Risk | How this lesson guards it |
| --- | --- | --- | --- |
| Exact cache | the whole call for repeats | stale answers after a note changes | normalized key + prompt version + scope; entries remember note versions |
| Semantic cache | the call for rewordings | a near miss gets another question's answer | threshold chosen on fold A, checked on fold B; entity guard on numbers, negations, opposite words |
| Token budget | input tokens; output cap saves output tokens | dropping the sentence that holds the answer; a cap that cuts the JSON | quality checked per budget; cap chosen as the smallest that loses nothing |
| Model routing | price per call | the small model is wrong and nobody notices | escalation on observable signals; routing accuracy vs 'small was wrong'; quality on the same requests |
| Prompt order + batching | cached-input price; throughput; Batch API discount | minimum prefix length; a broken packed reply loses many items | static text first; Pydantic validation per item; Batch API only for work that can wait |

## What to measure
- **Tokens**: prompt and completion tokens per request (here characters / 4; use the API's usage fields or AI_COUNT_TOKENS on real systems).
- **Cost**: USD per 1,000 requests at list prices, with cached input tokens at the cached rate. State the price date.
- **Latency**: p50 and p95 per request. Caching moves the median a lot and the tail much less, because misses still wait for the model.
- **Cache**: hit rate, WRONG hit rate (served answer belongs to another intent), stale answers served after a source changed.
- **Routing**: share escalated, routing accuracy, precision and recall against 'the small model was wrong', and quality on the same requests.
- **Quality**: the Day 50 correctness check before and after every habit. A saving that costs quality is a decision, not a free win.

## Key numbers
- **Request log:** 1000 SIMULATED requests, 211 distinct intents, 463 distinct texts: verbatim 346, reworded 321, near_miss 176, surface 157; Zipf popularity (top 10 questions = 50% of requests); notes [3, 6, 19, 29] get an addendum at request 600
- **Price cards (list, per 1M tokens):** big role = grok-4.7 $2.00 in / $0.50 cached / $6.00 out; small role = grok-4.3 $1.25 / $0.20 / $2.50; Batch API 20% off (xAI pricing page, checked Dec 7, 2026). Latency ASSUMED: big 0.60 s + 0.15 ms per input token + 25 ms per output token, small 0.30 s + 0.06 + 10 ms, log-normal jitter, 3% slow tail
- **Baseline:** big model, top 5 chunks, no cache: $2.132 per 1,000 requests, 1028 prompt tokens per request, mean 1.90 s, p50 1.52 s, p95 4.48 s, quality 0.754
- **Exact cache:** raw key hit 0.488; normalized key 0.570 ($0.779 per 1k); versioned keys invalidated 45 entries after the addendum; unversioned served 175 stale answers
- **Semantic cache (MiniLM):** threshold 0.80 chosen on fold A (most hits with <= 1% wrong); fold B: semantic hit 0.211, wrong 0.003 with guard vs 0.586 / 0.238 without; cosine to the original: reworded median 0.90, near miss median 0.97
- **Token budget:** prompt tokens per call: top 5 940, top 3 673, trim to 80 414; quality 0.735 / 0.710 / 0.735; output cap 48 tokens; cap 32: 86 repairs, quality 0.30, cost up
- **Routing (162 base questions):** all big 0.735 at $0.913; all small 0.494 at $0.502; rule router 0.722 at $0.774 (routing accuracy 0.86); cascade 0.747 at $1.123 (71% escalated); cascade + judge 0.747 at $1.558; oracle 0.747 at $0.748
- **Prompt order:** shared prefix between two requests: 71 tokens (default) vs 234 tokens (static first); few-shot judge prompt has 512 static tokens
- **Batching:** 0.7 -> 9.9 requests per second with 1 vs 16 calls in flight (simulated latencies, real thread pool); MiniLM embeddings 4.87 ms one at a time vs 0.63 ms per text batched (measured); judge 1 vs 10 items per call $1.63 vs $0.73 per 1,000 answers, $0.58 with the Batch API
- **Habits ladder (USD per 1k / p95 s / quality):** 0 $2.132 / 4.48 / 0.754; 1 $0.779 / 2.59 / 0.771; 2 $0.579 / 2.26 / 0.766; 3 $0.286 / 2.21 / 0.760; 4 $0.242 / 1.89 / 0.728; 5 $0.163 / 1.89 / 0.728
- **numpy-only run (--fast):** char n-gram cache, LSA retrieval: $2.049 -> $0.205 per 1k, quality 0.731 -> 0.712, semantic threshold 0.88
- **Regression floors (pytest):** ci-numpy: USD per 1k <= 0.2252, quality >= 0.682, wrong hit <= 0.005, hit >= 0.571, p95 <= 2.16 s, stale <= 0; 14 tests passed
- **Snowflake estimate (not run):** same tokens on AI_COMPLETE (llama3.1-8b 0.132, llama3.3-70b 0.432 AI credits per 1M): baseline 0.459, ship 0.045 AI credits for 1000 requests, plus X-Small warehouse time (AUTO_SUSPEND = 60)

## The habits ladder (full simulated traffic, MiniLM cache)

| Step | USD per 1,000 requests | LLM calls per request | prompt tokens per request | mean s | p95 s | hit rate | wrong hit | quality |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 baseline: big, top 5, no cache | 2.132 | 1.15 | 1028 | 1.90 | 4.48 | 0.00 | 0.000 | 0.754 |
| 1 + exact cache (normalized, versioned) | 0.779 | 0.47 | 381 | 0.71 | 2.59 | 0.57 | 0.000 | 0.771 |
| 2 + semantic cache (guarded, 0.8) | 0.579 | 0.35 | 283 | 0.53 | 2.26 | 0.67 | 0.003 | 0.766 |
| 3 + token budget (80 ctx, cap 48) | 0.286 | 0.36 | 138 | 0.51 | 2.21 | 0.68 | 0.003 | 0.760 |
| 4 + routing: rule router | 0.242 | 0.37 | 143 | 0.40 | 1.89 | 0.68 | 0.003 | 0.728 |
| 5 + static prefix first (prompt cache) | 0.163 | 0.37 | 143 | 0.40 | 1.89 | 0.68 | 0.003 | 0.728 |

Risk checks on the shipped config: semantic cache WITHOUT the guard: wrong hit 0.218, stale served 0, quality 0.708; cache keys WITHOUT note versions: wrong hit 0.005, stale served 196, quality 0.718; semantic threshold 0.70, no guard (loose): wrong hit 0.217, stale served 0, quality 0.697.

## Routing strategies (162 base questions, trimmed context, no cache)

| Strategy | quality | USD per 1,000 | p95 s | big model share | routing accuracy | precision | recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all big | 0.735 | 0.913 | 3.87 | 1.00 | 0.51 | 0.51 | 1.00 |
| all small | 0.494 | 0.502 | 1.50 | 0.00 | 0.49 | 0.00 | 0.00 |
| rule router (reads the question) | 0.722 | 0.774 | 3.26 | 0.57 | 0.86 | 0.83 | 0.93 |
| cascade: small, escalate on signals | 0.747 | 1.123 | 3.61 | 0.71 | 0.77 | 0.70 | 0.98 |
| cascade, trust small abstain | 0.519 | 0.528 | 1.76 | 0.03 | 0.52 | 1.00 | 0.06 |
| cascade + judge on small passes | 0.747 | 1.558 | 4.01 | 0.73 | 0.75 | 0.68 | 0.98 |
| oracle router (upper bound) | 0.747 | 0.748 |  | 0.51 | 1.00 | 1.00 | 1.00 |

Correct rate by question type (small vs big): answerable/abbrev 0.14 vs 0.60; answerable/keyword 0.90 vs 0.95; answerable/semantic 0.02 vs 0.45; unanswerable/plain 0.96 vs 0.96; unanswerable/shorthand 1.00 vs 1.00. The small mock reads questions literally, so shorthand and lay-word questions need the big model; the rule router sends exactly those.

## Why it matters for healthcare data science jobs
Once an LLM feature works, the next questions are what it costs per month, how long users wait, and whether savings broke anything. Teams that run LLM features on clinical or operations data are expected to know the standard levers (caching, smaller models, shorter prompts, batch jobs) and to prove with numbers that quality held, especially that a cache never serves another patient's or an outdated answer. After you run it yourself, you can honestly say you built and measured caching, token budgets, model routing and batching for a retrieval-augmented answer pipeline, with cost, p95 latency and quality regression tests, on simulated clinical-style data with mock models. It is a learning project, not production experience.

## Docs checked
- xAI pricing (grok-4.7 $2.00 / $0.50 cached / $6.00, grok-4.3 $1.25 / $0.20 / $2.50 per 1M tokens below 200k prompt tokens; Batch API 20% off for these models, results typically within 24 hours), checked Dec 7, 2026: https://docs.grok.com/developers/pricing
- Snowflake Caching for Cortex AI Functions (response caching within a query, 24 hour TTL, exact match, deterministic settings; prompt caching of a shared prefix, static content first), checked Dec 7, 2026: https://docs.snowflake.com/en/user-guide/snowflake-cortex/aisql-caching
- Snowflake Cost considerations for Cortex AI Functions (input and output tokens billable for AI_COMPLETE; warehouse cost still applies): https://docs.snowflake.com/en/user-guide/snowflake-cortex/aisql-cost
- Snowflake AI_COUNT_TOKENS (input tokens only; billed tokens in CORTEX_FUNCTIONS_QUERY_USAGE_HISTORY): https://docs.snowflake.com/en/sql-reference/functions/ai_count_tokens
- Snowflake Service Consumption Table, Table 6(a), effective Dec 3, 2026 (as used on Day 51): AI_COMPLETE llama3.1-8b 0.132, llama3.3-70b 0.432 AI credits per 1M tokens: https://www.snowflake.com/legal-files/CreditConsumptionTable.pdf
- Versions on the lesson box: numpy 2.5.5, pandas 3.0.6, pydantic 2.14.3, matplotlib 3.11.2, sentence-transformers 6.3.0, torch 2.15.0 (CPU), pytest 9.2.0, Python 3.13.
- Uncertain: prices change, check them before quoting. Whether the plain Snowflake query result cache applies to AI_COMPLETE queries was not verified. Providers may need a minimum prefix length before prompt caching applies (often about 1,024 tokens). Latency here is an assumed formula, not a measurement of any API.

## Hands-on (60-90 min)
- [ ] pip install -r requirements.txt in conda env ds90. Copy the Day 52 exercise files, including tests/, .gitignore and cost_thresholds.json, into day52/.
- [ ] Read traffic.py (snippet 3): the four request forms and the note addendum. Which form must never be answered from another question's cache entry?
- [ ] Read serving.py (snippet 2): normalize_q(), guard_signature(), ExactCache, SemanticCache, trim_context(), rules_router(), needs_escalation(). Try cache_key('Furosemide 40 mg?', 's') == cache_key('furosemide 80 mg', 's').
- [ ] Read cost_schema.py (snippet 1): validate a ModelCard with a cached price above the input price and a ServingConfig with semantic_cache=True and no threshold. Read both errors.
- [ ] python day52_cost_eval.py --fast (numpy only). Write down baseline and ship USD per 1,000 requests, p95 and quality.
- [ ] Full run: python day52_cost_eval.py (MiniLM semantic cache, a few minutes on CPU). Which threshold was chosen, and what were fold B hits and wrong hits with and without the guard?
- [ ] Section 4: raw vs normalized key hit rate; stale answers served without note versions. Why is a stale answer worse than a miss in a clinical tool?
- [ ] Section 5: median cosine of rewordings vs near misses. Why can no threshold alone separate them?
- [ ] Section 6: prompt tokens and quality for top 5, top 3 and trimmed contexts; what max_tokens=32 did to repairs, cost and quality.
- [ ] Section 7: all big, all small, rule router, cascade, cascade + judge, oracle. Why did the cascade cost more than all-big here? When would it win?
- [ ] Section 8: requests per second with 1 vs 16 calls in flight; embeddings one at a time vs batched; judge cost with 1 vs 10 items per call and the Batch API.
- [ ] Section 9: the ladder. Which habit saved the most? Which one cost quality? Would you ship it?
- [ ] pytest -q (14 passed). Set max_wrong_hit_rate to 0.0 for ci-numpy in cost_thresholds.json, rerun, watch it fail, revert.
- [ ] Optional, Snowsight: python export_for_snowflake.py, then snowflake_cortex_cost_note.md on DS90_XS (X-Small, auto-suspend 60). Fill in 'My results' in day52/README.md, check git status (no results_*.csv, no day52_requests.csv, no keys), then commit and push (snippet 8).

## Code
Exercise files: `exercise/cost_schema.py`, `exercise/serving.py`, `exercise/traffic.py`, `exercise/day52_cost_eval.py`, `exercise/tests/test_cost.py`, `exercise/cost_thresholds.json`, `exercise/cost_card.json`, `exercise/eval_card.json`, `exercise/day52_traffic.csv`, `exercise/export_for_snowflake.py`, `exercise/snowflake_cortex_cost_note.md`, `exercise/run_output.txt`, `exercise/README.md`, plus the Day 41-51 files reused unchanged (generator, chunker, embedders, BM25, RRF, rerankers, LLM client, query transforms, pipeline, grounded answer step and its schema, judge).

### 1. Price cards and serving configs as Pydantic schemas (cost_schema.py)
```python
# Day 52: the cost and latency settings are Pydantic models, so a bad price card or serving config fails loudly.
#   ModelCard       list prices (USD per 1M input, cached input and output tokens) plus an ASSUMED latency model
#   ServingConfig   one way of serving the app: caches, semantic threshold + guard, context budget, output cap, routing
#   CostThresholds  the regression floors pytest checks; CostCard: the card you would show a reviewer
from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelCard(Strict):
    name: str
    role: Literal["small", "big", "judge"]
    usd_in_per_m: float = Field(gt=0)
    usd_cached_in_per_m: float = Field(ge=0)
    usd_out_per_m: float = Field(gt=0)
    base_s: float = Field(ge=0, description="ASSUMED time to first token, seconds")
    prefill_ms_per_tok: float = Field(ge=0)
    decode_ms_per_tok: float = Field(gt=0)

    @model_validator(mode="after")
    def cached_is_cheaper(self):
        if self.usd_cached_in_per_m > self.usd_in_per_m:
            raise ValueError("cached input price must not exceed the input price")
        return self

    def cost(self, prompt_tokens, completion_tokens, cached_tokens=0):
        """USD for one call. Cached prompt tokens are billed at the cached rate, the rest at the input rate."""
        cached = min(cached_tokens, prompt_tokens)
        return ((prompt_tokens - cached) * self.usd_in_per_m + cached * self.usd_cached_in_per_m
                + completion_tokens * self.usd_out_per_m) / 1e6


class ServingConfig(Strict):
    name: str
    exact_cache: bool = False
    versioned_keys: bool = True            # cache entries remember the note versions they were built from
    semantic_cache: bool = False
    sem_threshold: Optional[float] = Field(default=None, gt=0, le=1)
    entity_guard: bool = True              # numbers, negations and opposite words must match before a semantic hit
    context: Literal["k5", "k3", "trim"] = "k5"
    budget_tokens: Optional[int] = Field(default=None, ge=40, le=4000)
    max_output_tokens: int = Field(default=400, ge=16, le=4000)
    route: Literal["big", "small", "rules", "cascade", "cascade_judge"] = "big"
    accept_small_abstain: bool = False     # cascade: trust "not_found" from the small model (cheaper, riskier)
    static_prefix_first: bool = False      # put the static instructions before the variable context (provider prompt cache)

    @model_validator(mode="after")
    def consistent(self):
        if self.semantic_cache and self.sem_threshold is None:
            raise ValueError("semantic_cache needs sem_threshold")
        if self.context == "trim" and self.budget_tokens is None:
            raise ValueError("context='trim' needs budget_tokens")
        return self


class CostThresholds(Strict):
    config: str
    max_usd_per_1k: float = Field(gt=0)
    min_quality: float = Field(ge=0, le=1)
    max_wrong_hit_rate: float = Field(ge=0, le=1)
    min_hit_rate: float = Field(ge=0, le=1)
    max_p95_s: float = Field(gt=0)
    max_stale_hits: int = Field(ge=0)
    serving: Optional[ServingConfig] = None   # the config these floors were frozen for


class CostMetrics(Strict):
    config: str
    requests: int
    usd_per_1k: float
    llm_calls_per_request: float
    prompt_tokens_per_request: float
    mean_s: float
    p50_s: float
    p95_s: float
    hit_rate: float
    wrong_hit_rate: float
    stale_hits: int
    quality: float
    escalated_share: float


class CostCard(Strict):
    date: str
    data: str
    llm: str
    prices_checked: str
    models: list[ModelCard]
    ship: ServingConfig
    ladder: list[CostMetrics]
    thresholds: list[CostThresholds]
    caveats: list[str]
```

### 2. Caches, entity guard, token budget, output cap, small MOCK model, routing, batching helpers (serving.py)
```python
# Day 52: cost and latency habits for an LLM app (the Day 49-51 grounded answer pipeline on SIMULATED notes).
#   prices    a ModelCard per role (small, big) with list prices and an ASSUMED latency model (the mocks have no real latency)
#   caches    exact cache (normalized question + prompt version + note versions) and semantic cache (embedding cosine
#             >= threshold, plus an entity guard: numbers, negations and opposite words must match)
#   budgets   context trimming to a token budget (keep the sentences that cover the question) and an output cap
#   routing   small model first; escalate to the big model on observable signals (invalid JSON, abstain, unsupported
#             sentence) or on a judge verdict; or a rule router that reads the question before any call
#   batching  concurrency for live traffic, packing several items per prompt and the Batch API for offline jobs
import hashlib, math, re, time, unicodedata
import numpy as np
import grounding as G
import judge as J
import query_transform as T
from answer_schema import GroundedAnswer
from cost_schema import ModelCard
from hybrid import bm25_tokens

PROMPT_VERSION = "grounded-v50"
# ---- 1. price cards (xAI list prices, docs.grok.com/developers/pricing, checked Dec 7, 2026, prompts < 200k tokens) ----
# The MOCK models play these ROLES; the latency numbers are ASSUMPTIONS for the simulation, not measurements.
MODELS = {
    "big": ModelCard(name="grok-4.7 (role: big)", role="big", usd_in_per_m=2.00, usd_cached_in_per_m=0.50, usd_out_per_m=6.00,
                     base_s=0.60, prefill_ms_per_tok=0.15, decode_ms_per_tok=25.0),
    "small": ModelCard(name="grok-4.3 (role: small)", role="small", usd_in_per_m=1.25, usd_cached_in_per_m=0.20, usd_out_per_m=2.50,
                       base_s=0.30, prefill_ms_per_tok=0.06, decode_ms_per_tok=10.0),
}
MODELS["judge"] = MODELS["big"].model_copy(update={"role": "judge", "name": "grok-4.7 (role: judge)"})
BATCH_DISCOUNT = 0.20   # xAI Batch API: 20% off all token types for these models, results typically within 24 hours
SF_CREDITS = {"small": ("llama3.1-8b", 0.132), "big": ("llama3.3-70b", 0.432), "judge": ("llama3.3-70b", 0.432)}  # AI credits / 1M tokens


def unit(key, salt):
    """Deterministic number in (0, 1) from a string: the same request always gets the same 'random' latency."""
    return (int(hashlib.sha256(f"{key}|{salt}".encode()).hexdigest()[:12], 16) + 0.5) / 16 ** 12


def sim_latency_s(card, prompt_tokens, completion_tokens, key):
    """ASSUMED latency: time to first token + prefill per input token + decode per output token, times log-normal
    jitter (sigma 0.25); 3% of calls land in a slow tail (x2.5, queueing). Deterministic per key."""
    z = math.sqrt(-2 * math.log(unit(key, "a"))) * math.cos(2 * math.pi * unit(key, "b"))
    mult = math.exp(0.25 * z) * (2.5 if unit(key, "tail") < 0.03 else 1.0)
    return (card.base_s + prompt_tokens * card.prefill_ms_per_tok / 1000 + completion_tokens * card.decode_ms_per_tok / 1000) * mult


def pct(x, p):
    return float(np.percentile(np.asarray(x, float), p)) if len(x) else 0.0


# ---- 2. the small MOCK model and an output cap -------------------------------------------------------------------
class MockSmallLLM(G.MockGroundedLLM):
    """NOT a language model. The Day 50 mock with three planted weaknesses, so routing has something to route around:
    it reads the question LITERALLY (no abbreviation or lay-word glossary: 'HFrEF ACEi' or 'water pill' do not map to
    the clinical words), copies at most one sentence, and breaks the JSON format more often (1 question in 3, vs 1 in 5)."""
    model = "mock-small-llm"

    def __init__(self, tau=0.4):
        super().__init__(tau=tau, fault_every=15, max_sentences=1)

    def score(self, question, cands, note_of=None):
        docs = [set(bm25_tokens(s)) for _, s in cands]
        note_of, note_words, df = note_of or {}, {}, {}
        for (cid, _), d in zip(cands, docs):
            note_words.setdefault(note_of.get(cid, cid), set()).update(d)
            for t in d:
                df[t] = df.get(t, 0) + 1
        v, n = set(bm25_tokens(question.lower())), len(docs)
        if not v:
            return np.zeros(n)
        w = {t: np.log(1 + n / (1 + df.get(t, 0))) for t in v}
        tot = sum(w.values())
        return np.array([sum(w[t] * (1.0 if t in d else 0.5 if t in note_words[note_of.get(cid, cid)] else 0.0) for t in v) / tot
                         for (cid, _), d in zip(cands, docs)])


class Capped:
    """Wraps a client and enforces max_tokens like a real API: a reply longer than the cap is CUT and marked
    finish_reason = 'length'. A cut JSON answer fails validation, costs a repair call, and may fail closed."""

    def __init__(self, llm, max_tokens):
        self.llm, self.cap = llm, max_tokens

    def __getattr__(self, k):
        return getattr(self.llm, k)

    def chat(self, messages, **kw):
        r = self.llm.chat(messages, **kw)
        c = r["choices"][0]["message"]["content"]
        if G.est_tokens(c) > self.cap:
            r["choices"][0]["message"]["content"] = c[: self.cap * 4]
            r["choices"][0]["finish_reason"] = "length"
            r["usage"]["completion_tokens"] = self.cap
        return r


# ---- 3. prompt layout and the provider's prompt (prefix) cache -----------------------------------------------------
def messages_static_first(question, chunks):
    """Same content as G.build_messages, but every STATIC part (system, rules, abstain rule, format) comes first and
    the variable parts (context, question) last, so consecutive requests share a long identical prefix."""
    user = (f"TASK: GROUNDED_ANSWER\n{G.RULES}{G.ABSTAIN}{G.FORMAT}\n<context>\n{G.context_block(chunks)}\n</context>\n"
            f"<question>{question}</question>")
    return [{"role": "system", "content": G.SYSTEM}, {"role": "user", "content": user}]


def flat(messages):
    return "\n".join(m["role"] + ": " + m["content"] for m in messages)


def shared_prefix_tokens(a, b):
    """Tokens of the longest common prefix of two prompts (about 4 characters per token)."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n // 4


# ---- 4. token budget: trim the context to the sentences that cover the question ----------------------------------
def trim_context(question, chunks, budget):
    """Keep the highest-scoring sentences (share of question words, plain or clinical wording) until the budget is
    used; ties go to the higher-ranked chunk. Chunk ids stay the same, so citations still point at real chunks."""
    base = T.normalize(question)
    qv = set(bm25_tokens(base)) | set(bm25_tokens(T.to_clinical(base)))
    sents = [(ci, si, s) for ci, c in enumerate(chunks) for si, s in enumerate(G.sentences_of(c["text"]))]
    if not sents:
        return chunks
    def score(s):
        t = set(bm25_tokens(T.to_clinical(s))) | set(bm25_tokens(s))
        return len(t & qv) / math.sqrt(1 + len(t))
    order = sorted(sents, key=lambda x: (-score(x[2]), x[0], x[1]))
    keep, used = [], 0
    for ci, si, s in order:
        need = G.est_tokens(s) + 1
        if keep and used + need > budget:
            continue
        keep.append((ci, si, s)); used += need
    out = []
    for ci, c in enumerate(chunks):
        mine = [s for cj, si, s in sorted(keep) if cj == ci]
        if mine:
            out.append({**c, "text": "\n".join(mine)})
    return out


# ---- 5. caches -----------------------------------------------------------------------------------------------------
def normalize_q(q):
    """Case, unicode, spacing and punctuation do not change the question. Numbers and words are kept exactly."""
    s = unicodedata.normalize("NFKC", str(q)).lower()
    s = re.sub(r"[^\w\s./%-]", " ", s)
    s = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", s)
    return re.sub(r"\s+", " ", s).strip(" -/")


def cache_key(q, scope, normalize=True):
    return hashlib.sha256(f"{PROMPT_VERSION}|{scope}|{normalize_q(q) if normalize else q}".encode()).hexdigest()


NEG = {"not", "no", "without", "never", "denied", "denies", "none", "didn"}
OPPOSITES = [("increased", "decreased"), ("increase", "decrease"), ("raised", "lowered"), ("started", "stopped"),
             ("start", "stop"), ("before", "after"), ("left", "right"), ("daily", "weekly"), ("high", "low"),
             ("morning", "evening"), ("first", "second"), ("admission", "discharge"), ("upper", "lower")]
GUARD_WORDS = NEG | {w for p in OPPOSITES for w in p}


def guard_signature(q):
    """What must match before a semantic hit is allowed: every number, negation and 'opposite' word."""
    s = normalize_q(q)
    return frozenset(re.findall(r"\d+(?:\.\d+)?", s)) | (set(re.findall(r"[a-z]+", s)) & GUARD_WORDS)


def fresh(deps, versions):
    return all(versions.get(n, 0) == v for n, v in deps.items())


class ExactCache:
    """Key = prompt version + scope (model route, context settings) + the NORMALIZED question.
    Versioned: an entry built from a note that has changed since is dropped (a miss), never served."""

    def __init__(self, versioned=True, normalize=True):
        self.d, self.versioned, self.normalize = {}, versioned, normalize

    def get(self, q, scope, versions):
        k = cache_key(q, scope, self.normalize)
        e = self.d.get(k)
        if e is None:
            return None, "miss"
        if not fresh(e["deps"], versions):
            if self.versioned:
                del self.d[k]
                return None, "invalidated"
            return e, "stale"
        return e, "hit"

    def put(self, q, scope, value, deps):
        self.d[cache_key(q, scope, self.normalize)] = {"q": q, "value": value, "deps": dict(deps)}


class SemanticCache:
    """Nearest cached question by cosine similarity of unit-length embeddings. A hit needs: similarity >= threshold,
    the same scope, the same guard signature (if the guard is on) and fresh note versions."""

    def __init__(self, threshold, guard=True, versioned=True, dim=None):
        self.th, self.guard, self.versioned = threshold, guard, versioned
        self.vecs, self.meta = [], []
        self._M = None

    def best(self, v, scope):
        if not self.vecs:
            return None, 0.0
        if self._M is None or len(self._M) != len(self.vecs):
            self._M = np.vstack(self.vecs)
        sims = self._M @ v
        for i in np.argsort(-sims)[:5]:
            if self.meta[i]["scope"] == scope:
                return i, float(sims[i])
        return None, 0.0

    def get(self, q, v, scope, versions):
        i, sim = self.best(v, scope)
        if i is None or sim < self.th:
            return None, sim, "miss"
        e = self.meta[i]
        if self.guard and guard_signature(q) != guard_signature(e["q"]):
            return None, sim, "guard_blocked"
        if not fresh(e["deps"], versions):
            return (None, sim, "invalidated") if self.versioned else (e, sim, "stale")
        return e, sim, "hit"

    def put(self, q, v, scope, value, deps):
        self.vecs.append(np.asarray(v, float)); self.meta.append({"q": q, "scope": scope, "value": value, "deps": dict(deps)})


class CharNgramEmbedder:
    """numpy only: hashed character 3-5 grams of the normalized question, TF-IDF weighted, unit length.
    Good at spelling and word-order noise; blind to meaning (a number swap looks almost identical)."""
    name = "char 3-5 gram TF-IDF (numpy)"

    def __init__(self, dim=2 ** 15):
        self.dim, self.idf = dim, np.ones(dim)

    def _grams(self, q):
        s = f" {normalize_q(q)} "
        return [int(hashlib.md5(s[i:i + n].encode()).hexdigest()[:8], 16) % self.dim for n in (3, 4, 5) for i in range(len(s) - n + 1)]

    def fit(self, texts):
        df = np.zeros(self.dim)
        for t in texts:
            df[list(set(self._grams(t)))] += 1
        self.idf = np.log((1 + len(texts)) / (1 + df)) + 1
        return self

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim))
        for r, t in enumerate(texts):
            for g in self._grams(t):
                out[r, g] += 1
        out = np.log1p(out) * self.idf
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


class MiniLMEmbedder:
    name = "all-MiniLM-L6-v2 (sentence-transformers, CPU)"

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")

    def fit(self, texts):
        return self

    def encode(self, texts):
        return np.asarray(self.m.encode(list(texts), normalize_embeddings=True, batch_size=64, show_progress_bar=False))


# ---- 6. routing ----------------------------------------------------------------------------------------------------
ABBR_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, T.ABBR), key=len, reverse=True)) + r")\b", re.I)
LAY_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, T.LAY), key=len, reverse=True)) + r")\b", re.I)


def rules_router(question):
    """Decide BEFORE any call, from the question text only: shorthand, abbreviations, units or lay words -> big model."""
    if ABBR_RE.search(question) or LAY_RE.search(question) or T.normalize(question).lower() != question.lower():
        return "big"
    return "small"


def needs_escalation(out, accept_abstain=False):
    """Observable signals after the small model answered (no peeking at the gold answer):
    the reply failed validation even after the repair (fail closed), a sentence was unsupported and dropped, or it
    abstained. A reply that needed one repair but then validated is kept (the repair already cost a call)."""
    if out["failed_closed"] or out["dropped"] > 0:
        return True
    return out["answer"].status == "not_found" and not accept_abstain


def judge_pass(verdict, cut=4):
    return verdict is not None and min(verdict.faithfulness, verdict.citation, verdict.relevance) >= cut


def judge_tokens(judge):
    return judge.stats["prompt_tokens"], judge.stats["completion_tokens"], judge.stats["calls"]


# ---- 7. batching ---------------------------------------------------------------------------------------------------
def run_concurrent(latencies_s, workers, scale=100.0):
    """Send the calls through a thread pool; each call 'takes' its simulated latency (slept at 1/scale speed). Returns
    the measured wall time scaled back up, so the queueing is real even though the latencies are simulated."""
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(lambda s: time.sleep(s / scale), latencies_s))
    return (time.perf_counter() - t0) * scale


def packed_judge_tokens(items, few_shot=True):
    """Prompt tokens to judge len(items) answers in ONE call: the system prompt, rubric and examples are sent once,
    then one <item> block per answer. items: (question, chunks, answer)."""
    head = J.SYSTEM_J + "\nTASK: JUDGE_BATCH\n" + J.RUBRIC + (J.EXAMPLES if few_shot else "") + \
        'Return JSON only: {"verdicts": [one verdict per item, in order]}\n'
    body = "".join(f'<item n="{i}">\n' + J.judge_messages(q, c, a)[1]["content"].split("RUBRIC")[0] + "</item>\n"
                   for i, (q, c, a) in enumerate(items))
    return G.est_tokens(head) + G.est_tokens(body), G.est_tokens(head)
```

### 3. The simulated request log: repeats, rewordings, near misses, a note addendum (traffic.py)
```python
# Day 52: a SIMULATED request log for the discharge-note Q&A app. Real traffic repeats itself: a few questions are
# asked again and again (Zipf popularity), sometimes word for word, sometimes with different casing or punctuation,
# sometimes reworded, and sometimes a question that LOOKS the same but asks something different (a near miss).
#   form        share  what it is                                         should a cache serve it?
#   verbatim    35%    the same text as the base question                 yes (exact cache)
#   surface     15%    case, spacing, punctuation changed                 yes (exact cache after normalizing)
#   reworded    30%    a prefix/suffix or a synonym, same meaning          yes, if the semantic cache finds it
#   near_miss   20%    one number, negation or opposite word changed      NO: a different question (own intent id)
# At request 600 a few popular notes are UPDATED (an addendum), so answers cached from them are stale.
import re
import numpy as np
import pandas as pd

FORMS = {"verbatim": 0.35, "surface": 0.15, "reworded": 0.30, "near_miss": 0.20}
PREFIX = ["quick question: ", "can you check ", "looking for: ", "in the discharge notes, ", "please find ", ""]
SUFFIX = ["", " please", " in the notes", " (simulated chart)", "?"]
SWAPS = [(r"\bwhich patient\b", "which pt"), (r"\bwho\b", "which patient"), (r"\bpatient\b", "person"),
         (r"\bwhat was\b", "tell me"), (r"\bhad\b", "got")]
OPP = {"increased": "decreased", "decreased": "increased", "raised": "lowered", "lowered": "raised", "started": "stopped",
       "stopped": "started", "before": "after", "after": "before", "left": "right", "right": "left", "daily": "weekly",
       "high": "low", "low": "high", "first": "second", "morning": "evening"}
UPDATE_AT, N_UPDATED = 600, 5


def surface(q, r):
    f = [str.upper, str.lower, lambda s: s[:1].upper() + s[1:], lambda s: "  " + s.replace(" ", "  ") + " ",
         lambda s: s.rstrip("?.") + "?", lambda s: s.rstrip("?.") + "."]
    return f[r % len(f)](q)


def reworded(q, r):
    s = q
    swaps = [(p, rep) for p, rep in SWAPS if re.search(p, s, re.I)]
    if swaps and r % 2 == 0:
        p, rep = swaps[(r // 2) % len(swaps)]
        s = re.sub(p, rep, s, count=1, flags=re.I)
    pre, suf = PREFIX[(r // 3) % len(PREFIX)], SUFFIX[(r // 7) % len(SUFFIX)]
    if s == q and not pre and not suf:
        pre = PREFIX[0]
    return pre + s.rstrip("?") + suf


def near_miss(q):
    """One meaningful change: a number (+1, or 2x for doses), an opposite word, or a negation. Returns (text, kind)."""
    m = re.search(r"\d+(?:\.\d+)?", q)
    if m:
        x = m.group(0)
        y = str(int(x) * 2) if x.isdigit() and int(x) >= 10 else (str(round(float(x) + 1, 1)) if "." in x else str(int(x) + 1))
        return q[:m.start()] + y + q[m.end():], "number"
    for w, o in OPP.items():
        if re.search(rf"\b{w}\b", q, re.I):
            return re.sub(rf"\b{w}\b", o, q, count=1, flags=re.I), "opposite"
    if re.match(r"(?i)(which|who|what)\b", q) and re.search(r"\b(had|has|was|were|is)\b", q):
        return re.sub(r"\b(had|has|was|were|is)\b", lambda m: {"had": "did not have", "has": "does not have"}.get(m.group(1), m.group(1) + " not"), q, count=1), "negation"
    return "no " + q, "negation"


def build_traffic(queries, n=1000, seed=52, zipf=1.0):
    """queries: the Day 50 question records. Returns the request log as a DataFrame (one row per request)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(queries))
    p = 1.0 / np.arange(1, len(queries) + 1) ** zipf
    p /= p.sum()
    forms = list(FORMS)
    rows = []
    for i in range(n):
        q = queries[order[rng.choice(len(queries), p=p)]]
        form = forms[rng.choice(len(forms), p=list(FORMS.values()))]
        r = int(rng.integers(0, 12))
        text, intent, nm = q["query"], str(q["qid"]), ""
        if form == "surface":
            text = surface(text, r)
        elif form == "reworded":
            text = reworded(text, r)
        elif form == "near_miss":
            text, nm = near_miss(text)
            intent = f"{q['qid']}~{nm}"
        rows.append({"rid": i, "qid": int(q["qid"]), "intent": intent, "form": form, "near_miss": nm, "kind": q["kind"],
                     "qtype": q["qtype"], "text": text, "fold": "A" if q["qid"] % 2 == 0 else "B"})
    df = pd.DataFrame(rows)
    pop = df[df.kind == "answerable"].qid.value_counts()
    note_of = {q["qid"]: int(q["note_id"]) for q in queries}
    updated = sorted({note_of[qid] for qid in pop.index[:N_UPDATED]})
    df.attrs["updated_notes"], df.attrs["update_at"] = updated, UPDATE_AT
    return df
```

### 4. The experiment: baseline, exact cache, semantic cache, budgets, routing, batching, ladder, card (Python)
```python
# Day 52: cost and latency habits for LLM apps, on the Day 49-51 grounded answer pipeline. All data is SIMULATED.
# The LLMs are deterministic MOCKS playing two roles (small, big) with list prices; their latency is an ASSUMED model.
# Measured for real on this machine: tokens of the actual prompts, cache lookups, embeddings, retrieval, rule checks.
#   python day52_cost_eval.py                      # MiniLM semantic cache + Day 49 MiniLM retrieval (sentence-transformers)
#   python day52_cost_eval.py --fast               # numpy only: char n-gram semantic cache, LSA retrieval
#   python day52_cost_eval.py --freeze-thresholds  # ALSO write this mode's floors to cost_thresholds.json
# Sections: 1 data + traffic, 2 prices, latency model, prompt anatomy, 3 baseline, 4 exact cache, 5 semantic cache,
#           6 token budgets, 7 model routing, 8 batching, 9 the habits ladder, 10 by request form,
#           11 Snowflake estimate, card + thresholds
import argparse, json, time
from datetime import date
import numpy as np
import pandas as pd
import grounding as G
import judge as J
import pipeline as P
import serving as S
from cost_schema import CostCard, CostMetrics, CostThresholds, ServingConfig
from day50_grounded_eval import context as d50_context, norm
from pipeline_config import PipelineConfig
from queries50 import build
from traffic import build_traffic

THRESHOLDS = [0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98]
BUDGETS = [80, 120, 160, 240, 320]
CAPS = [32, 48, 64, 96, 160, 400]
MAX_WRONG = 0.01     # semantic threshold: the most hits with at most 1% wrong hits per lookup (fold A)


# ---- reusable pieces (pytest imports these) ----------------------------------------------------------------------
def is_correct(answer, q):
    if q["kind"] == "answerable":
        return answer.status == "answered" and norm(q["key"]) in norm(answer.render())
    return answer.status == "not_found"


class Env:
    """Everything built once: notes, Day 49 retrieval, the mock models, the judge, the embedder, and memo tables so the
    same (model, question, context) is generated once (its COST is still counted every time a request needs it)."""

    def __init__(self, fast=False, quiet=False):
        notes, qdf = build()
        self.queries = qdf.to_dict("records")
        self.q_of = {int(q["qid"]): q for q in self.queries}
        res = P.Resources(notes, P.MockPipelineLLM())
        d = json.load(open("pipeline_card.json"))["config"]; d["name"] = "full-router"
        self.dense = not fast
        if self.dense:
            try:
                res.minilm(); res.cross_encoder()
                self.embedder = S.MiniLMEmbedder()
            except Exception as e:
                if not quiet:
                    print(f"(sentence-transformers not available: {type(e).__name__}; numpy fallbacks)")
                self.dense = False
        if not self.dense:
            d["retrieval"]["dense_model"], d["rerank"]["mode"] = "lsa", "lexical"
            self.embedder = S.CharNgramEmbedder()
        self.embedder.fit([q["query"] for q in self.queries])
        self.mode = "ship-minilm" if self.dense else "ci-numpy"
        self.pipe = P.Pipeline(PipelineConfig.model_validate(d), res)
        self.chunks = self.pipe.ix["chunks"]
        self.text_of = {f"c{j}": c["text"] for j, c in enumerate(self.chunks)}
        th50 = {t["config"]: t for t in json.load(open("answer_thresholds.json"))["thresholds"]}
        self.tau = th50["ship" if self.dense else "ci-numpy"]["tau"]
        self.llm = {"big": G.MockGroundedLLM(tau=self.tau), "small": S.MockSmallLLM(tau=self.tau)}
        self.judge = J.Judge(J.MockJudgeLLM(), few_shot=True)
        self._r, self._g, self._v, self._j = {}, {}, {}, {}
        self.pipe.search(self.queries[0]["query"])   # warm-up

    def retrieve(self, text):
        if text not in self._r:
            t0 = time.perf_counter()
            top, _ = self.pipe.search(text, self.pipe.plan(text))
            self._r[text] = ([int(j) for j in top], (time.perf_counter() - t0) * 1000)
        return self._r[text]

    def vec(self, text):
        if text not in self._v:
            t0 = time.perf_counter()
            v = self.embedder.encode([text])[0]
            self._v[text] = (v, (time.perf_counter() - t0) * 1000)
        return self._v[text]

    def context(self, text, cfg):
        top, ms = self.retrieve(text)
        ctx = d50_context(self.chunks, top[:3 if cfg.context == "k3" else 5])
        if cfg.context == "trim":
            ctx = S.trim_context(text, ctx, cfg.budget_tokens)
        return ctx, ms

    def generate(self, role, text, ctx, cap):
        key = (role, text, tuple((c["id"], len(c["text"])) for c in ctx), cap)
        if key not in self._g:
            gen = G.Generator(S.Capped(self.llm[role], cap), abstain=True, repair=True)
            o = gen(text, ctx)
            t0 = time.perf_counter()
            rows, _ = G.support_check(o["answer"], self.text_of, "overlap")
            final = G.keep_supported(o["answer"], rows)
            self._g[key] = {"answer": final, "pt": o["prompt_tokens"], "ct": o["completion_tokens"], "attempts": o["attempts"],
                            "failed_closed": o["failed_closed"], "dropped": sum(not r["supported"] for r in rows),
                            "check_ms": (time.perf_counter() - t0) * 1000}
        return self._g[key]

    def judge_answer(self, text, ctx, answer):
        key = (text, tuple(c["id"] for c in ctx), answer.model_dump_json())
        if key not in self._j:
            a0 = S.judge_tokens(self.judge)
            v = self.judge(text, ctx, answer)
            a1 = S.judge_tokens(self.judge)
            self._j[key] = {"pass": S.judge_pass(v), "pt": a1[0] - a0[0], "ct": a1[1] - a0[1], "attempts": a1[2] - a0[2]}
        return self._j[key]


def prefix_tokens(env):
    """Measured shared prefix between consecutive DIFFERENT requests, per prompt layout (what a provider can cache)."""
    qs = env.queries[:40]
    def avg(fn):
        ps = [S.flat(fn(q["query"], d50_context(env.chunks, env.retrieve(q["query"])[0][:5]))) for q in qs]
        return int(np.mean([S.shared_prefix_tokens(a, b) for a, b in zip(ps, ps[1:])]))
    return {"default": avg(G.build_messages), "static_first": avg(S.messages_static_first),
            "judge_default": S.shared_prefix_tokens("system: " + J.SYSTEM_J + "\nuser: TASK: JUDGE_ANSWER\n<context>\n<chunk id=\"c1",
                                                    "system: " + J.SYSTEM_J + "\nuser: TASK: JUDGE_ANSWER\n<context>\n<chunk id=\"c2")}


def route(env, cfg, text, ctx):
    """Returns (calls, out, escalated, judged). calls: list of (role, prompt_tokens, completion_tokens, attempts)."""
    calls, judged, escalated = [], False, False
    def gen(role):
        o = env.generate(role, text, ctx, cfg.max_output_tokens)
        calls.append((role, o["pt"], o["ct"], o["attempts"], o["check_ms"]))
        return o
    if cfg.route in ("big", "small"):
        return calls, gen(cfg.route), False, False
    if cfg.route == "rules":
        r = S.rules_router(text)
        return calls, gen(r), r == "big", False
    o = gen("small")
    escalated = S.needs_escalation(o, cfg.accept_small_abstain)
    if not escalated and cfg.route == "cascade_judge" and o["answer"].status == "answered":
        j = env.judge_answer(text, ctx, o["answer"])
        calls.append(("judge", j["pt"], j["ct"], j["attempts"], 0.0))
        judged, escalated = True, not j["pass"]
    if escalated:
        o = gen("big")
    return calls, o, escalated, judged


def serve(env, reqs, cfg, prefix, update=None):
    """Replay a request log through one ServingConfig. One row per request: what was served, from where, at what
    cost and latency, and whether it was right. update = (request index, [note ids]) bumps those notes' versions."""
    scope = f"{cfg.route}|{cfg.context}|{cfg.budget_tokens}|{cfg.max_output_tokens}|{cfg.accept_small_abstain}"
    exact = S.ExactCache(versioned=cfg.versioned_keys) if cfg.exact_cache else None
    sem = S.SemanticCache(cfg.sem_threshold, cfg.entity_guard, cfg.versioned_keys) if cfg.semantic_cache else None
    pre = prefix["static_first" if cfg.static_prefix_first else "default"]
    versions, rows = {}, []
    for r in reqs.itertuples(index=False):
        if update and r.rid == update[0]:
            for n in update[1]:
                versions[n] = versions.get(n, 0) + 1
        local_ms, e, how, st, sim = 0.0, None, "", "", np.nan
        if exact:
            t0 = time.perf_counter()
            e, st = exact.get(r.text, scope, versions)
            local_ms += (time.perf_counter() - t0) * 1000
            how = "exact" if e else ""
        if e is None and sem:
            v, ems = env.vec(r.text)
            t0 = time.perf_counter()
            e, sim, st2 = sem.get(r.text, v, scope, versions)
            local_ms += ems + (time.perf_counter() - t0) * 1000
            how, st = ("semantic", st2) if e else ("", st if st == "invalidated" else st2)
        calls, esc, judged = [], False, False
        if e is not None:
            served = e["value"]
        else:
            ctx, rms = env.context(r.text, cfg)
            calls, out, esc, judged = route(env, cfg, r.text, ctx)
            local_ms += rms
            served = {"answer": out["answer"], "intent": r.intent}
            deps = {int(c["note_id"]): versions.get(int(c["note_id"]), 0) for c in ctx}
            if exact:
                exact.put(r.text, scope, served, deps)
            if sem:
                sem.put(r.text, env.vec(r.text)[0], scope, served, deps)
        usd = sum(S.MODELS[c[0]].cost(c[1], c[2], (pre if c[0] != "judge" else prefix["judge_default"]) * c[3]) for c in calls)
        llm_s = sum(S.sim_latency_s(S.MODELS[c[0]], c[1] / c[3], c[2] / c[3], f"{r.rid}|{c[0]}|{k}") for c in calls for k in range(c[3]))
        local_ms += sum(c[4] for c in calls)
        gradable = r.form != "near_miss"
        rows.append({"rid": r.rid, "qid": r.qid, "intent": r.intent, "form": r.form, "fold": r.fold, "kind": r.kind, "qtype": r.qtype,
                     "hit": how, "status": st, "sim": sim, "wrong_hit": bool(how and served["intent"] != r.intent),
                     "stale": st == "stale", "invalidated": st == "invalidated", "calls": sum(c[3] for c in calls),
                     "small_calls": sum(c[3] for c in calls if c[0] == "small"), "big_calls": sum(c[3] for c in calls if c[0] == "big"),
                     "judge_calls": sum(c[3] for c in calls if c[0] == "judge"),
                     "pt": sum(c[1] for c in calls), "ct": sum(c[2] for c in calls),
                     "pt_small": sum(c[1] + c[2] for c in calls if c[0] == "small"),
                     "pt_big": sum(c[1] + c[2] for c in calls if c[0] in ("big", "judge")),
                     "usd": usd, "latency_s": llm_s + local_ms / 1000, "local_ms": local_ms, "escalated": esc, "judged": judged,
                     "status_out": served["answer"].status,
                     "correct": bool(is_correct(served["answer"], env.q_of[r.qid])) if gradable else np.nan})
    return pd.DataFrame(rows)


def metrics(name, d):
    hits = d.hit != ""
    return {"config": name, "requests": len(d), "usd_per_1k": float(d.usd.sum() / len(d) * 1000),
            "llm_calls_per_request": float(d.calls.mean()), "prompt_tokens_per_request": float(d.pt.mean()),
            "mean_s": float(d.latency_s.mean()), "p50_s": S.pct(d.latency_s, 50), "p95_s": S.pct(d.latency_s, 95), "hit_rate": float(hits.mean()),
            "wrong_hit_rate": float(d.wrong_hit.mean()), "stale_hits": int(d.stale.sum()),
            "quality": float(d.correct.dropna().mean()), "escalated_share": float(d.escalated.mean())}


def base_log(env, fold=None):
    qs = [q for q in env.queries if fold is None or (q["qid"] % 2 == 0) == (fold == "A")]
    return pd.DataFrame([{"rid": i, "qid": int(q["qid"]), "intent": str(q["qid"]), "form": "verbatim", "near_miss": "",
                          "kind": q["kind"], "qtype": q["qtype"], "text": q["query"], "fold": "A" if q["qid"] % 2 == 0 else "B"}
                         for i, q in enumerate(qs)])


def traffic(env):
    t = build_traffic(env.queries)
    return t, (t.attrs["update_at"], t.attrs["updated_notes"])


def line(m):
    return (f"${m['usd_per_1k']:.3f}/1k req, {m['llm_calls_per_request']:.2f} calls/req, {m['prompt_tokens_per_request']:.0f} prompt tok/req, "
            f"mean {m['mean_s']:.2f} s, p50 {m['p50_s']:.3f} s, p95 {m['p95_s']:.2f} s, hit {m['hit_rate']:.2f}, wrong hit {m['wrong_hit_rate']:.3f}, quality {m['quality']:.3f}")


# ---- the experiment ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--freeze-thresholds", action="store_true")
    a = ap.parse_args()
    env = Env(fast=a.fast)
    reqs, upd = traffic(env)
    card = {"mode": env.mode}

    # 1. data + traffic
    na = sum(q["kind"] == "answerable" for q in env.queries)
    print(f"== 1. Data: {len(env.queries)} questions over 80 SIMULATED discharge summaries ({na} answerable, {len(env.queries) - na} unanswerable); "
          f"{len(reqs)} SIMULATED requests ==")
    print(f"  retrieval = Day 49 full-router ({'MiniLM + BM25, RRF, cross-encoder rerank' if env.dense else 'LSA + BM25, RRF, lexical rerank (numpy)'}); "
          f"semantic cache embedder = {env.embedder.name}")
    fc = reqs.form.value_counts()
    print("  request forms: " + ", ".join(f"{f} {fc[f]}" for f in ["verbatim", "surface", "reworded", "near_miss"]) +
          f"; unique texts {reqs.text.nunique()}, unique intents {reqs.intent.nunique()}")
    top10 = reqs.qid.value_counts().head(10).sum() / len(reqs)
    print(f"  popularity (Zipf): the 10 most asked questions are {top10:.0%} of requests; notes {upd[1]} get an addendum at request {upd[0]}")
    for f in ["surface", "reworded", "near_miss"]:
        ex = reqs[reqs.form == f].iloc[3]
        print(f"  {f:9s} q{ex.qid}: {env.q_of[ex.qid]['query'][:52]!r} -> {ex.text[:60]!r}")
    print()
    card.update({"n_requests": len(reqs), "forms": fc.to_dict(), "unique_texts": int(reqs.text.nunique()),
                 "unique_intents": int(reqs.intent.nunique()), "top10_share": float(top10), "updated_notes": upd[1], "update_at": upd[0]})

    # 2. prices, latency model, prompt anatomy
    pre = prefix_tokens(env)
    q0 = env.queries[0]
    ctx0 = d50_context(env.chunks, env.retrieve(q0["query"])[0][:5])
    parts = {"system": G.est_tokens(G.SYSTEM), "rules + abstain + format": G.est_tokens(G.RULES + G.ABSTAIN + G.FORMAT),
             "context (5 chunks)": int(np.mean([G.est_tokens(G.context_block(d50_context(env.chunks, env.retrieve(q["query"])[0][:5]))) for q in env.queries])),
             "question": int(np.mean([G.est_tokens(q["query"]) for q in env.queries]))}
    jst = G.est_tokens(J.SYSTEM_J + J.RUBRIC + J.EXAMPLES + J.FORMAT_J)
    print("== 2. Price cards (list prices, USD per 1M tokens), ASSUMED latency, prompt anatomy ==")
    for k, m in S.MODELS.items():
        print(f"  {k:5s} {m.name:24s} in ${m.usd_in_per_m:.2f}  cached in ${m.usd_cached_in_per_m:.2f}  out ${m.usd_out_per_m:.2f}   "
              f"latency = {m.base_s:.2f} s + {m.prefill_ms_per_tok} ms/in tok + {m.decode_ms_per_tok:.0f} ms/out tok (x jitter, 3% slow tail)")
    print(f"  Batch API: {S.BATCH_DISCOUNT:.0%} off, results typically within 24 h. Tokens = characters / 4 (estimate).")
    print("  grounding prompt, average tokens: " + ", ".join(f"{k} {v}" for k, v in parts.items()))
    print(f"  shared prefix between two different requests: default layout {pre['default']} tokens, static parts first {pre['static_first']} tokens "
          f"(cacheable at the cached-input price if the provider caches a prefix this short; many need about 1,024 tokens, check yours)")
    print(f"  few-shot judge prompt: {jst} static tokens (system, rubric, 4 examples); default layout shares {pre['judge_default']}\n")
    card.update({"prompt_parts": parts, "prefix": pre, "judge_static_tokens": jst})

    # 3. baseline
    base_cfg = ServingConfig(name="baseline: big model, top 5 chunks, no cache")
    D0 = serve(env, reqs, base_cfg, pre, upd)
    m0 = metrics(base_cfg.name, D0)
    print("== 3. Baseline: every request -> big model, top 5 full chunks, no cache, one call at a time ==")
    print("  " + line(m0))
    print(f"  total for {len(reqs)} requests: {D0.calls.sum()} calls, {D0.pt.sum():,} prompt + {D0.ct.sum():,} completion tokens, ${D0.usd.sum():.3f}; "
          f"repairs (2nd call) {int((D0.calls > 1).sum())}\n")

    # 4. exact cache
    print("== 4. Exact cache: key = prompt version + scope + question ==")
    ex_rows = []
    for nm, kw in [("raw text key", dict(exact_cache=True)), ("normalized key", dict(exact_cache=True)),
                   ("normalized, no note versions", dict(exact_cache=True, versioned_keys=False))]:
        cfg = ServingConfig(name=nm, **kw)
        if nm == "raw text key":
            orig = S.normalize_q
            S.normalize_q = lambda q: q
            d = serve(env, reqs, cfg, pre, upd)
            S.normalize_q = orig
        else:
            d = serve(env, reqs, cfg, pre, upd)
        m = metrics(nm, d)
        by = d.groupby("form").apply(lambda x: (x.hit != "").mean(), include_groups=False)
        ex_rows.append({**m, **{f"hit_{k}": float(v) for k, v in by.items()}, "invalidated": int(d.invalidated.sum())})
        print(f"  {nm:30s} hit {m['hit_rate']:.3f} (verbatim {by['verbatim']:.2f}, surface {by['surface']:.2f}, reworded {by['reworded']:.2f}, "
              f"near miss {by['near_miss']:.2f}), ${m['usd_per_1k']:.3f}/1k, stale served {m['stale_hits']}, invalidated {int(d.invalidated.sum())}, "
              f"quality {m['quality']:.3f}")
    print("  normalizing case, spacing and punctuation is free; versioned keys turn stale answers into misses\n")
    card["exact"] = ex_rows

    # 5. semantic cache
    print(f"== 5. Semantic cache on top of the exact cache: threshold sweep on fold A (even qids), embedder = {env.embedder.name} ==")
    A, B = reqs[reqs.fold == "A"].reset_index(drop=True), reqs[reqs.fold == "B"].reset_index(drop=True)
    sweep = []
    for guard in (False, True):
        for th in THRESHOLDS:
            cfg = ServingConfig(name="sem", exact_cache=True, semantic_cache=True, sem_threshold=th, entity_guard=guard)
            d = serve(env, A, cfg, pre)
            sh = d.hit == "semantic"
            sweep.append({"guard": guard, "threshold": th, "sem_hit": float(sh.mean()), "wrong_hit": float(d.wrong_hit.mean()),
                          "wrong_near_miss": int((d.wrong_hit & (d.form == "near_miss")).sum()),
                          "reworded_hit": float((d[d.form == "reworded"].hit != "").mean()),
                          "guard_blocked": int((d.status == "guard_blocked").sum()), "quality": float(d.correct.dropna().mean())})
    SW = pd.DataFrame(sweep)
    print(SW.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    ok = SW[SW.guard & (SW.wrong_hit <= MAX_WRONG)]
    th_star = float(ok.sort_values(["sem_hit", "threshold"], ascending=[False, False]).iloc[0].threshold) if len(ok) else 0.98
    okn = SW[~SW.guard & (SW.wrong_hit <= MAX_WRONG)]
    th_ng = float(okn.sort_values(["sem_hit", "threshold"], ascending=[False, False]).iloc[0].threshold) if len(okn) else None
    sem_cfg = ServingConfig(name="sem", exact_cache=True, semantic_cache=True, sem_threshold=th_star)
    dB = serve(env, B, sem_cfg, pre)
    dBn = serve(env, B, sem_cfg.model_copy(update={"entity_guard": False}), pre)
    print(f"  chosen on fold A: guarded threshold {th_star} (most semantic hits with wrong hits <= {MAX_WRONG:.0%}); " +
          (f"without the guard the same rule picks {th_ng}" if th_ng else f"without the guard NO threshold keeps wrong hits <= {MAX_WRONG:.0%}"))
    print(f"  fold B check at {th_star}: semantic hit {(dB.hit == 'semantic').mean():.3f}, wrong hit {dB.wrong_hit.mean():.3f} with guard; "
          f"without guard: semantic hit {(dBn.hit == 'semantic').mean():.3f}, wrong hit {dBn.wrong_hit.mean():.3f}")
    # examples: near misses and their similarity to the cached original
    vq = {t: env.vec(t)[0] for t in set(reqs.text) | {q["query"] for q in env.queries}}
    nm = reqs[reqs.form == "near_miss"].drop_duplicates("intent").head(400)
    sims = [(float(vq[r.text] @ vq[env.q_of[r.qid]["query"]]), r.text, env.q_of[r.qid]["query"], r.near_miss) for r in nm.itertuples()]
    sims.sort(reverse=True)
    rw = reqs[reqs.form == "reworded"].drop_duplicates("text")
    rsims = np.array([float(vq[r.text] @ vq[env.q_of[r.qid]["query"]]) for r in rw.itertuples()])
    nsims = np.array([s[0] for s in sims])
    print(f"  cosine to the original question: reworded median {np.median(rsims):.3f} (10th pct {np.percentile(rsims, 10):.3f}); "
          f"near misses median {np.median(nsims):.3f} (90th pct {np.percentile(nsims, 90):.3f}): they overlap, so a threshold alone cannot separate them")
    def around(a, b):
        i = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        lo = max(0, i - 24)
        return ("..." if lo else "") + a[lo:i + 20], ("..." if lo else "") + b[lo:i + 24]
    for s, t, o, k in sims[:3]:
        x, y = around(o, t)
        print(f"    {s:.3f} [{k}] {x!r} vs {y!r}")
    print()
    card.update({"sem_sweep": sweep, "sem_threshold": th_star, "sem_threshold_unguarded": th_ng,
                 "sem_foldB": {"hit": float((dB.hit == "semantic").mean()), "wrong": float(dB.wrong_hit.mean()),
                               "hit_noguard": float((dBn.hit == "semantic").mean()), "wrong_noguard": float(dBn.wrong_hit.mean())},
                 "sims": {"reworded_median": float(np.median(rsims)), "reworded_p10": float(np.percentile(rsims, 10)),
                          "near_median": float(np.median(nsims)), "near_p90": float(np.percentile(nsims, 90)),
                          "reworded": rsims.round(4).tolist(), "near": nsims.round(4).tolist()},
                 "near_examples": [{"sim": s, "kind": k, "original": o, "near_miss": t} for s, t, o, k in sims[:3]]})

    # 6. token budgets
    print("== 6. Token budgets on the base questions (big model, no cache): context size and output cap ==")
    BL = base_log(env)
    bud = []
    for nm, kw in [("top 5 full chunks", {}), ("top 3 full chunks", {"context": "k3"})] + \
                  [(f"trim to {b} tokens", {"context": "trim", "budget_tokens": b}) for b in BUDGETS]:
        d = serve(env, BL, ServingConfig(name=nm, **kw), pre)
        bud.append({"context": nm, "budget": kw.get("budget_tokens", 0), "prompt_tokens": float(d.pt.mean()), "usd_per_1k": float(d.usd.mean() * 1000),
                    "p50_s": S.pct(d.latency_s, 50), "quality": float(d.correct.mean()),
                    "quality_A": float(d[d.fold == "A"].correct.mean()), "quality_answerable": float(d[d.kind == "answerable"].correct.mean())})
    BU = pd.DataFrame(bud)
    print(BU.drop(columns=["budget"]).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    k5A = BU.iloc[0].quality_A
    okb = BU[(BU.budget > 0) & (BU.quality_A >= k5A - 0.01)]
    b_star = int(okb.budget.min()) if len(okb) else None
    caps = []
    for c in CAPS:
        d = serve(env, BL, ServingConfig(name=f"cap {c}", max_output_tokens=c), pre)
        caps.append({"max_tokens": c, "repairs": int((d.calls > 1).sum()), "failed_closed_or_lost": float(1 - d.correct.mean()),
                     "usd_per_1k": float(d.usd.mean() * 1000), "quality": float(d.correct.mean()), "quality_A": float(d[d.fold == "A"].correct.mean()),
                     "ct": float(d.ct.mean())})
    CP = pd.DataFrame(caps)
    print(CP[["max_tokens", "repairs", "ct", "usd_per_1k", "quality"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    okc = CP[CP.quality_A >= CP.iloc[-1].quality_A - 1e-9]
    c_star = int(okc.max_tokens.min())
    print(f"  chosen on fold A: trim budget {b_star} tokens (smallest within 1 point of top 5 quality), output cap {c_star} "
          "(smallest that loses nothing). Too tight a cap cuts the JSON, costs a repair call and can fail closed.\n")
    card.update({"budgets": bud, "caps": caps, "budget": b_star, "cap": c_star})

    # 7. routing
    print("== 7. Model routing on the base questions (trimmed context, no cache) ==")
    rk = dict(context="trim" if b_star else "k5", budget_tokens=b_star, max_output_tokens=c_star)
    rts = []
    small_ok = {}
    for nm, kw in [("all big", {"route": "big"}), ("all small", {"route": "small"}), ("rule router (reads the question)", {"route": "rules"}),
                   ("cascade: small, escalate on signals", {"route": "cascade"}),
                   ("cascade, trust small abstain", {"route": "cascade", "accept_small_abstain": True}),
                   ("cascade + judge on small passes", {"route": "cascade_judge"})]:
        d = serve(env, BL, ServingConfig(name=nm, **rk, **kw), pre)
        if nm == "all small":
            small_ok = dict(zip(d.qid, d.correct))
        if nm == "all big":
            big_ok = dict(zip(d.qid, d.correct)); big_usd = dict(zip(d.qid, d.usd))
        rts.append((nm, kw, d))
    rows = []
    for nm, kw, d in rts:
        need = np.array([not small_ok[q] for q in d.qid])
        dec = d.escalated.values if kw["route"] != "big" else np.ones(len(d), bool)
        if kw["route"] == "small":
            dec = np.zeros(len(d), bool)
        tp, fp, fn = int((dec & need).sum()), int((dec & ~need).sum()), int((~dec & need).sum())
        rows.append({"strategy": nm, "quality": float(d.correct.mean()), "quality_A": float(d[d.fold == "A"].correct.mean()),
                     "usd_per_1k": float(d.usd.mean() * 1000), "p50_s": S.pct(d.latency_s, 50), "p95_s": S.pct(d.latency_s, 95),
                     "big_share": float((d.big_calls > 0).mean()), "judge_share": float(d.judged.mean()),
                     "route_acc": float((dec == need).mean()), "route_precision": tp / max(1, tp + fp), "route_recall": tp / max(1, tp + fn)})
    # oracle: a perfect router that knows when the small model would be wrong
    ds, db = rts[1][2], rts[0][2]
    orc = np.where([small_ok[q] for q in ds.qid], ds.usd.values, db.usd.values)
    oq = np.array([small_ok[q] or big_ok[q] for q in ds.qid])
    rows.append({"strategy": "oracle router (upper bound)", "quality": float(oq.mean()), "quality_A": float(oq[(ds.fold == "A").values].mean()),
                 "usd_per_1k": float(orc.mean() * 1000), "p50_s": np.nan, "p95_s": np.nan, "big_share": float(np.mean([not small_ok[q] for q in ds.qid])),
                 "judge_share": 0.0, "route_acc": 1.0, "route_precision": 1.0, "route_recall": 1.0})
    RT = pd.DataFrame(rows)
    print(RT.drop(columns=["quality_A"]).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    byq = pd.DataFrame({"qtype": ds.qtype, "kind": ds.kind, "small": ds.correct, "big": db.correct}).groupby(["kind", "qtype"])[["small", "big"]].mean()
    print("  correct rate by question type (small vs big): " + "; ".join(f"{k[1]} {v.small:.2f} vs {v.big:.2f}" for k, v in byq.iterrows()))
    bigA = RT.iloc[0].quality_A
    cand = RT[(RT.strategy != "oracle router (upper bound)") & (RT.quality_A >= bigA - 0.02)].sort_values("usd_per_1k")
    r_star = cand.iloc[0].strategy
    rkw = dict(rts[[x[0] for x in rts].index(r_star)][1])
    print(f"  chosen on fold A: {r_star!r} (cheapest within 2 points of all-big quality)\n")
    card.update({"routing": rows, "route": r_star, "by_qtype": {f"{k[0]}/{k[1]}": {"small": float(v.small), "big": float(v.big)} for k, v in byq.iterrows()}})

    # 8. batching
    print("== 8. Batching: concurrency for live traffic, packing and the Batch API for offline jobs ==")
    lat = [S.sim_latency_s(S.MODELS["big"], r.pt, r.ct, f"b{r.rid}") for r in rts[0][2].itertuples()]
    conc = []
    for w in (1, 4, 8, 16):
        wall = S.run_concurrent(lat, w)
        conc.append({"workers": w, "wall_s": wall, "req_per_s": len(lat) / wall})
    print("  " + "; ".join(f"{c['workers']} in flight: {c['wall_s']:.0f} s wall, {c['req_per_s']:.1f} req/s" for c in conc) +
          f"  ({len(lat)} big-model calls; simulated latencies, real thread pool; each request still takes its own latency)")
    texts = list(reqs.text.unique())
    t0 = time.perf_counter()
    for t in texts:
        env.embedder.encode([t])
    one = (time.perf_counter() - t0) * 1000 / len(texts)
    t0 = time.perf_counter()
    env.embedder.encode(texts)
    bat = (time.perf_counter() - t0) * 1000 / len(texts)
    print(f"  embeddings ({env.embedder.name}), measured: {one:.2f} ms per text one at a time vs {bat:.2f} ms per text in one batch of {len(texts)}")
    items = []
    for r in rts[0][2].itertuples():
        q = env.q_of[r.qid]
        ctx = S.trim_context(q["query"], d50_context(env.chunks, env.retrieve(q["query"])[0][:5]), b_star) if b_star else d50_context(env.chunks, env.retrieve(q["query"])[0][:5])
        o = env.generate("big", q["query"], ctx, c_star)
        if o["answer"].status == "answered":
            items.append((q["query"], ctx, o["answer"]))
    pk = []
    jc = S.MODELS["judge"]
    for k in (1, 5, 10, 20):
        groups = [items[i:i + k] for i in range(0, len(items), k)]
        pt = sum(S.packed_judge_tokens(g)[0] for g in groups) / len(items)
        ct = 45.0
        rt = jc.cost(pt, ct) * 1000
        pk.append({"items_per_call": k, "prompt_tokens_per_answer": pt, "usd_per_1k_realtime": rt, "usd_per_1k_batch_api": rt * (1 - S.BATCH_DISCOUNT)})
    PK = pd.DataFrame(pk)
    print("  judging answers offline (few-shot judge, big-model price, about 45 output tokens per verdict):")
    print(PK.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("  packing shares the rubric and examples; risk: one broken reply loses the whole pack, and items can leak into each other\n")
    card.update({"concurrency": conc, "embed_ms": {"one": one, "batch": bat, "n": len(texts)}, "packing": pk})

    # 9. ladder
    print("== 9. The habits ladder on the full SIMULATED traffic (each row adds one habit) ==")
    steps = [("0 baseline: big, top 5, no cache", {}),
             ("1 + exact cache (normalized, versioned)", dict(exact_cache=True)),
             (f"2 + semantic cache (guarded, {th_star})", dict(exact_cache=True, semantic_cache=True, sem_threshold=th_star)),
             (f"3 + token budget ({b_star} ctx, cap {c_star})", dict(exact_cache=True, semantic_cache=True, sem_threshold=th_star, **rk)),
             ("4 + routing: " + r_star.split(":")[0].split(" (")[0], dict(exact_cache=True, semantic_cache=True, sem_threshold=th_star, **rk, **rkw)),
             ("5 + static prefix first (prompt cache)", dict(exact_cache=True, semantic_cache=True, sem_threshold=th_star, **rk, **rkw, static_prefix_first=True))]
    lad, LD = [], {}
    for nm, kw in steps:
        cfg = ServingConfig(name=nm, **kw)
        d = serve(env, reqs, cfg, pre, upd)
        LD[nm] = d
        lad.append(metrics(nm, d))
        print(f"  {nm:44s} " + line(lad[-1]))
    ship = ServingConfig(name="ship", **steps[-1][1])
    risks = []
    for nm, kw in [("semantic cache WITHOUT the guard", dict(entity_guard=False)), ("cache keys WITHOUT note versions", dict(versioned_keys=False)),
                   (f"semantic threshold {th_star - 0.10:.2f}, no guard (loose)", dict(sem_threshold=round(th_star - 0.10, 2), entity_guard=False))]:
        d = serve(env, reqs, ship.model_copy(update=kw), pre, upd)
        risks.append({"variant": nm, **metrics(nm, d)})
        print(f"  risk check: {nm:38s} wrong hit {risks[-1]['wrong_hit_rate']:.3f}, stale served {risks[-1]['stale_hits']}, quality {risks[-1]['quality']:.3f}, "
              f"${risks[-1]['usd_per_1k']:.3f}/1k")
    m5 = lad[-1]
    print(f"  baseline -> ship: cost {m0['usd_per_1k']:.3f} -> {m5['usd_per_1k']:.3f} USD per 1k requests ({1 - m5['usd_per_1k'] / m0['usd_per_1k']:.0%} less), "
          f"mean {m0['mean_s']:.2f} -> {m5['mean_s']:.2f} s, p50 {m0['p50_s']:.2f} -> {m5['p50_s']:.3f} s, p95 {m0['p95_s']:.2f} -> {m5['p95_s']:.2f} s, quality {m0['quality']:.3f} -> {m5['quality']:.3f}\n")
    card.update({"ladder": lad, "risks": risks, "ship": json.loads(ship.model_dump_json())})

    # 10. by form
    dS = LD[steps[-1][0]]
    print("== 10. Ship config by request form ==")
    bf = dS.groupby("form").agg(n=("rid", "size"), hit=("hit", lambda x: (x != "").mean()), wrong_hit=("wrong_hit", "mean"),
                                usd_per_1k=("usd", lambda x: x.mean() * 1000), p50_s=("latency_s", lambda x: S.pct(x, 50)),
                                quality=("correct", "mean")).reset_index()
    print(bf.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    hl = dS[dS.hit != ""].latency_s
    print(f"  a cache hit answers in {hl.median() * 1000:.2f} ms median (measured: lookup + embedding); a miss takes {dS[dS.hit == ''].latency_s.median():.2f} s median (simulated LLM)\n")
    card["by_form"] = bf.to_dict("records")
    card["hit_ms"] = float(hl.median() * 1000)

    # 11. Snowflake estimate, card, thresholds
    def credits(d):
        return float(d.pt_small.sum() / 1e6 * S.SF_CREDITS["small"][1] + d.pt_big.sum() / 1e6 * S.SF_CREDITS["big"][1])
    c0, c5 = credits(D0), credits(dS)
    print("== 11. Snowflake estimate (NOT run), card and regression floors ==")
    print(f"  same token counts on AI_COMPLETE (llama3.1-8b small 0.132, llama3.3-70b big 0.432 AI credits per 1M tokens): baseline "
          f"{c0:.3f} AI credits, ship {c5:.3f} AI credits for {len(reqs)} requests, plus X-Small warehouse time (AUTO_SUSPEND = 60)")
    card["sf_credits"] = {"baseline": c0, "ship": c5}
    tm = CostThresholds(config=env.mode, max_usd_per_1k=round(m5["usd_per_1k"] * 1.10, 4), min_quality=round(m5["quality"] - 0.03, 3),
                        max_wrong_hit_rate=round(m5["wrong_hit_rate"] + 0.005, 3), min_hit_rate=round(m5["hit_rate"] - 0.03, 3),
                        max_p95_s=round(m5["p95_s"] * 1.15, 2), max_stale_hits=m5["stale_hits"], serving=ship)
    try:
        TH = json.load(open("cost_thresholds.json"))
    except FileNotFoundError:
        TH = {"frozen": None, "thresholds": []}
    if a.freeze_thresholds:
        TH["thresholds"] = [t for t in TH["thresholds"] if t["config"] != env.mode] + [json.loads(tm.model_dump_json())]
        TH["frozen"] = str(date.today())
        json.dump(TH, open("cost_thresholds.json", "w"), indent=1)
    ths = [CostThresholds.model_validate(t) for t in TH["thresholds"]]
    cc = CostCard(date=str(date.today()), data="SIMULATED discharge summaries and SIMULATED request log; not real patients",
                  llm="deterministic MOCK small and big models (no real LLM call); latency is an assumed model",
                  prices_checked="xAI list prices, docs.grok.com/developers/pricing, Dec 7, 2026",
                  models=list(S.MODELS.values()), ship=ship, ladder=[CostMetrics(**m) for m in lad], thresholds=ths,
                  caveats=["mock models: quality gaps between small and big are planted",
                           "latency is simulated from an assumed formula; cache, embedding, retrieval and checks are measured",
                           "tokens are estimated as characters / 4",
                           "prompt-cache savings assume every repeated prefix is cached; providers may need a minimum prefix length"])
    if env.mode == "ship-minilm" or a.fast:
        json.dump(json.loads(cc.model_dump_json()), open("cost_card.json" if not a.fast else "cost_card_fast.json", "w"), indent=1)
        json.dump(card, open("eval_card.json" if not a.fast else "eval_card_fast.json", "w"), indent=1, default=float)
    print("  cost_card.json validated and written" if not a.fast else "  cost_card_fast.json validated and written")
    for t in ths:
        print(f"  floors {t.config}: usd/1k <= {t.max_usd_per_1k}, quality >= {t.min_quality}, wrong hit <= {t.max_wrong_hit_rate}, "
              f"hit >= {t.min_hit_rate}, p95 <= {t.max_p95_s} s, stale served <= {t.max_stale_hits}")
    if a.freeze_thresholds:
        print(f"  cost_thresholds.json: {env.mode} frozen from this run")
    reqs.to_csv("day52_traffic.csv", index=False)
    dS.to_csv("results_ship.csv", index=False)
    D0.to_csv("results_baseline.csv", index=False)
    print("  written: day52_traffic.csv, results_ship.csv, results_baseline.csv")


if __name__ == "__main__":
    main()
```

### 5. Unit tests and regression floors on cost, quality, cache safety and latency (pytest)
```python
# Day 52 tests: price math and schemas, cache keys and invalidation, the semantic guard, token budgets, the output cap,
# routing signals, the latency model, and REGRESSION: replay the shipped serving config (numpy mode) on the simulated
# traffic and compare cost, quality, hit rate, wrong hits, p95 and stale answers with the frozen floors.
import json, os, sys
import numpy as np
import pytest
from pydantic import ValidationError

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import grounding as G
import serving as S
from answer_schema import GroundedAnswer
from cost_schema import CostThresholds, ModelCard, ServingConfig


# ---- prices and schemas --------------------------------------------------------------------------------------------
def test_cost_math_by_hand():
    big = S.MODELS["big"]
    # 1,000 prompt tokens (200 of them cached) + 100 output tokens at $2.00 / $0.50 / $6.00 per 1M
    assert big.cost(1000, 100, 200) == pytest.approx((800 * 2.0 + 200 * 0.5 + 100 * 6.0) / 1e6)
    assert big.cost(100, 0, 500) == pytest.approx(100 * 0.5 / 1e6)          # cached can never exceed the prompt


def test_schemas_reject_bad_configs():
    with pytest.raises(ValidationError):
        ModelCard(name="x", role="big", usd_in_per_m=1, usd_cached_in_per_m=2, usd_out_per_m=1, base_s=0, prefill_ms_per_tok=0, decode_ms_per_tok=1)
    with pytest.raises(ValidationError):
        ServingConfig(name="x", semantic_cache=True)                         # no threshold
    with pytest.raises(ValidationError):
        ServingConfig(name="x", context="trim")                              # no budget
    with pytest.raises(ValidationError):
        ServingConfig(name="x", semantic_cache=True, sem_threshold=1.3)
    with pytest.raises(ValidationError):
        ServingConfig(name="x", route="huge")


# ---- caches --------------------------------------------------------------------------------------------------------
def test_normalized_key_ignores_case_space_punctuation_not_numbers():
    k = S.cache_key("Furosemide 40 mg?", "s")
    assert S.cache_key("  furosemide   40 MG ", "s") == k
    assert S.cache_key("furosemide 40 mg.", "s") == k
    assert S.cache_key("furosemide 80 mg", "s") != k
    assert S.cache_key("lactate 4.8", "s") != S.cache_key("lactate 48", "s")
    assert S.cache_key("furosemide 40 mg", "other scope") != k


def test_versioned_cache_invalidates_unversioned_serves_stale():
    for versioned, expect in ((True, "invalidated"), (False, "stale")):
        c = S.ExactCache(versioned=versioned)
        c.put("q", "s", {"answer": 1}, {3: 0})
        assert c.get("q", "s", {3: 0})[1] == "hit"
        assert c.get("q", "s", {3: 1})[1] == expect


def test_semantic_cache_threshold_and_guard():
    v = np.array([1.0, 0.0])
    c = S.SemanticCache(threshold=0.9, guard=True)
    c.put("furosemide 40 mg twice daily", v, "s", {"answer": 1}, {})
    assert c.get("furosemide 40 mg twice daily please", v, "s", {})[2] == "hit"
    assert c.get("furosemide 80 mg twice daily", v, "s", {})[2] == "guard_blocked"     # identical vector, different number
    assert c.get("furosemide not 40 mg twice daily", v, "s", {})[2] == "guard_blocked"
    far = np.array([0.6, 0.8])
    assert c.get("furosemide 40 mg twice daily", far, "s", {})[2] == "miss"             # cosine 0.6 < 0.9
    off = S.SemanticCache(threshold=0.9, guard=False)
    off.put("furosemide 40 mg twice daily", v, "s", {"answer": 1}, {})
    assert off.get("furosemide 80 mg twice daily", v, "s", {})[2] == "hit"              # the failure the guard prevents


def test_char_ngram_embedder_is_unit_length_and_ranks_rewording_close():
    e = S.CharNgramEmbedder(dim=2 ** 12).fit(["furosemide 40 mg", "metoprolol dose", "home oxygen"])
    a, b, c = e.encode(["furosemide 40 mg", "Furosemide 40 mg, please", "home oxygen"])
    assert np.linalg.norm(a) == pytest.approx(1.0)
    assert a @ b > a @ c


# ---- budgets and caps ----------------------------------------------------------------------------------------------
def test_trim_context_respects_budget_and_keeps_ids():
    chunks = [{"id": "c1", "note_id": 1, "section": "PLAN", "text": "PLAN:\nFurosemide was increased to 40 mg twice daily. Walk daily."},
              {"id": "c2", "note_id": 2, "section": "HPI", "text": "HPI:\nThe patient enjoys gardening. Lives with a daughter."}]
    out = S.trim_context("water pill dose raised", chunks, 40)
    assert {c["id"] for c in out} <= {"c1", "c2"}
    assert "Furosemide was increased to 40 mg twice daily." in out[0]["text"]
    assert sum(G.est_tokens(s) + 1 for c in out for s in G.sentences_of(c["text"])) <= 40


def test_output_cap_cuts_json_and_fails_closed():
    ctx = [{"id": "c1", "note_id": 1, "section": "PLAN", "text": "PLAN:\nFurosemide was increased to 40 mg twice daily because the ankle swelling had not improved."}]
    o = G.Generator(S.Capped(G.MockGroundedLLM(fault_every=0), 10))("Which patient had furosemide increased to 40 mg twice daily?", ctx)
    assert o["attempts"] == 2 and o["failed_closed"] and o["answer"].status == "not_found"
    ok = G.Generator(S.Capped(G.MockGroundedLLM(fault_every=0), 400))("Which patient had furosemide increased to 40 mg twice daily?", ctx)
    assert ok["attempts"] == 1 and ok["answer"].status == "answered"


# ---- routing and latency -------------------------------------------------------------------------------------------
def test_rules_router_and_escalation_signals():
    assert S.rules_router("AECOPD pred 40 x5d") == "big"
    assert S.rules_router("water pill dose raised") == "big"
    assert S.rules_router("pulmonary rehabilitation") == "small"
    ans = GroundedAnswer(status="not_found")
    base = {"answer": ans, "failed_closed": False, "dropped": 0, "attempts": 1}
    assert S.needs_escalation(base) and not S.needs_escalation(base, accept_abstain=True)
    good = {**base, "answer": GroundedAnswer.model_validate({"status": "answered", "sentences": [{"text": "x y z.", "citations": ["c1"]}]},
                                                            context={"allowed_ids": {"c1"}})}
    assert not S.needs_escalation(good) and S.needs_escalation({**good, "dropped": 1})


def test_latency_model_is_deterministic_and_grows_with_tokens():
    m = S.MODELS["big"]
    assert S.sim_latency_s(m, 500, 50, "k") == S.sim_latency_s(m, 500, 50, "k")
    assert S.sim_latency_s(m, 500, 100, "k") > S.sim_latency_s(m, 500, 50, "k")
    assert S.pct([1, 2, 3, 4, 100], 50) == 3


def test_packing_shares_the_rubric():
    a = GroundedAnswer.model_validate({"status": "answered", "sentences": [{"text": "x y z.", "citations": ["c1"]}]}, context={"allowed_ids": {"c1"}})
    ctx = [{"id": "c1", "note_id": 1, "section": "PLAN", "text": "x y z."}]
    one, head = S.packed_judge_tokens([("q", ctx, a)])
    ten, _ = S.packed_judge_tokens([("q", ctx, a)] * 10)
    assert ten < 10 * one and ten - head == pytest.approx(10 * (one - head), abs=10)


# ---- regression: replay the shipped config (numpy mode) on the simulated traffic ------------------------------------
@pytest.fixture(scope="module")
def replay():
    import day52_cost_eval as D
    th = {t["config"]: t for t in json.load(open("cost_thresholds.json"))["thresholds"]}["ci-numpy"]
    env = D.Env(fast=True, quiet=True)
    reqs, upd = D.traffic(env)
    cfg = ServingConfig.model_validate(th["serving"])
    d = D.serve(env, reqs, cfg, D.prefix_tokens(env), upd)
    return CostThresholds.model_validate(th), D.metrics("replay", d)


def test_regression_cost_and_quality(replay):
    t, m = replay
    assert m["usd_per_1k"] <= t.max_usd_per_1k
    assert m["quality"] >= t.min_quality


def test_regression_cache_safety(replay):
    t, m = replay
    assert m["hit_rate"] >= t.min_hit_rate
    assert m["wrong_hit_rate"] <= t.max_wrong_hit_rate
    assert m["stale_hits"] <= t.max_stale_hits


def test_regression_latency(replay):
    t, m = replay
    assert m["p95_s"] <= t.max_p95_s
```

### 6. The same on Snowflake: cache table, routed AI_COMPLETE, AI_COUNT_TOKENS, usage view (reference SQL, NOT run)
```sql
-- Day 52 reference (NOT run by the lesson bot). Simulated data only.
CREATE WAREHOUSE IF NOT EXISTS DS90_XS WAREHOUSE_SIZE = 'XSMALL' AUTO_SUSPEND = 60 AUTO_RESUME = TRUE INITIALLY_SUSPENDED = TRUE;
USE WAREHOUSE DS90_XS;
CREATE DATABASE IF NOT EXISTS DS90; CREATE SCHEMA IF NOT EXISTS DS90.DAY52; USE SCHEMA DS90.DAY52;

-- 1. Before spending: estimated input tokens per route (output tokens come on top)
SELECT ROUTE, COUNT(*) AS requests, COUNT(DISTINCT QUESTION_NORM) AS distinct_questions,
       SUM(AI_COUNT_TOKENS('ai_complete', IFF(ROUTE = 'big', 'llama3.3-70b', 'llama3.1-8b'), PROMPT)) AS est_input_tokens
FROM DAY52_REQUESTS GROUP BY ROUTE;

-- 2. Your own exact cache: key = prompt version + model + normalized question
CREATE TABLE IF NOT EXISTS LLM_CACHE (
  CACHE_KEY STRING, MODEL STRING, PROMPT_VERSION STRING, QUESTION_NORM STRING, GUARD_SIG STRING,
  ANSWER STRING, CREATED_AT TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP());

-- 3. Answer only DISTINCT misses, routed: the small model for plain questions, the big one for shorthand and lay words.
--    One INSERT per model keeps the model name a constant. temperature 0 keeps it cacheable.
INSERT INTO LLM_CACHE (CACHE_KEY, MODEL, PROMPT_VERSION, QUESTION_NORM, GUARD_SIG, ANSWER)
SELECT k, 'llama3.1-8b', 'grounded-v50', QUESTION_NORM, GUARD_SIG,
       AI_COMPLETE('llama3.1-8b', PROMPT, {'temperature': 0, 'max_tokens': 64})
FROM (SELECT SHA2('grounded-v50|small|' || QUESTION_NORM) AS k, QUESTION_NORM, GUARD_SIG, ANY_VALUE(PROMPT) AS PROMPT
      FROM DAY52_REQUESTS WHERE ROUTE = 'small' GROUP BY 1, 2, 3) m
WHERE NOT EXISTS (SELECT 1 FROM LLM_CACHE c WHERE c.CACHE_KEY = m.k);

INSERT INTO LLM_CACHE (CACHE_KEY, MODEL, PROMPT_VERSION, QUESTION_NORM, GUARD_SIG, ANSWER)
SELECT k, 'llama3.3-70b', 'grounded-v50', QUESTION_NORM, GUARD_SIG,
       AI_COMPLETE('llama3.3-70b', PROMPT, {'temperature': 0, 'max_tokens': 64})
FROM (SELECT SHA2('grounded-v50|big|' || QUESTION_NORM) AS k, QUESTION_NORM, GUARD_SIG, ANY_VALUE(PROMPT) AS PROMPT
      FROM DAY52_REQUESTS WHERE ROUTE = 'big' GROUP BY 1, 2, 3) m
WHERE NOT EXISTS (SELECT 1 FROM LLM_CACHE c WHERE c.CACHE_KEY = m.k);

-- 4. Hit rate: how many requests the cache answers once each distinct question has been answered once
SELECT COUNT(*) AS requests, COUNT(DISTINCT QUESTION_NORM) AS llm_calls_needed,
       1 - COUNT(DISTINCT QUESTION_NORM) / COUNT(*) AS exact_hit_rate
FROM DAY52_REQUESTS;

-- 5. Semantic cache lookup (optional): nearest cached question by cosine similarity, guard signature must match.
--    The threshold must be re-tuned for THIS embedding model on labeled pairs (the local 0.80 was for MiniLM).
SELECT r.RID, r.QUESTION, c.QUESTION_NORM AS cached_question,
       VECTOR_COSINE_SIMILARITY(AI_EMBED('snowflake-arctic-embed-m-v1.5', r.QUESTION_NORM),
                                AI_EMBED('snowflake-arctic-embed-m-v1.5', c.QUESTION_NORM)) AS sim
FROM DAY52_REQUESTS r JOIN LLM_CACHE c ON c.GUARD_SIG = r.GUARD_SIG
WHERE r.RID < 50
QUALIFY ROW_NUMBER() OVER (PARTITION BY r.RID ORDER BY sim DESC) = 1;

-- 6. What did it cost? (account usage views lag; check the next day)
SELECT * FROM SNOWFLAKE.ACCOUNT_USAGE.CORTEX_FUNCTIONS_QUERY_USAGE_HISTORY ORDER BY 1 DESC LIMIT 20;

ALTER WAREHOUSE DS90_XS SUSPEND;
```

### 7. Reading the Snowflake cache from Python (reference Python, NOT run)
```python
# pip install snowflake-snowpark-python ; connection details live in ~/.snowflake/connections.toml, never in code
import pandas as pd
from snowflake.snowpark import Session
import serving as S

session = Session.builder.config("connection_name", "ds90").create()
session.sql("USE WAREHOUSE DS90_XS").collect()
cache = session.sql("SELECT QUESTION_NORM, MODEL, ANSWER FROM DS90.DAY52.LLM_CACHE").to_pandas()
reqs = pd.read_csv("day52_requests.csv")
hit = reqs.QUESTION_NORM.isin(cache.QUESTION_NORM)
print(f"exact cache covers {hit.mean():.0%} of requests; distinct LLM calls {reqs.QUESTION_NORM.nunique()}")
# score the answers with the Day 50 schema and support check before trusting them (see Day 50 and Day 51)
session.sql("ALTER WAREHOUSE DS90_XS SUSPEND").collect()
session.close()
```

### 8. Push to GitHub
```bash
cd ~/ds-genai-90-days
mkdir -p day52        # copy the exercise files, including tests/, .gitignore and cost_thresholds.json
cd day52 && pip install -r requirements.txt
python day52_cost_eval.py && pytest -q && cd ..
git status            # check: no results_*.csv, day52_requests.csv, llm_cache_*.json, .env or keys
git add day52
git commit -m "Day 52: cost and latency habits: exact + semantic cache with guard, token budgets, routing, prompt order, batching, regression tests"
git push
```

## Local run output (lesson box)
```
(system Python 3.13: numpy, pandas, pydantic; no sentence-transformers; no LLM key: MOCK small and big models)
$ python3 day52_cost_eval.py --fast --freeze-thresholds   (sections 1, 5 and 9 only)
== 1. Data: 162 questions over 80 SIMULATED discharge summaries (126 answerable, 36 unanswerable); 1000 SIMULATED requests ==
  retrieval = Day 49 full-router (LSA + BM25, RRF, lexical rerank (numpy)); semantic cache embedder = char 3-5 gram TF-IDF (numpy)
  request forms: verbatim 346, surface 157, reworded 321, near_miss 176; unique texts 463, unique intents 211
  popularity (Zipf): the 10 most asked questions are 50% of requests; notes [3, 6, 19, 29] get an addendum at request 600
  surface   q69: 'lisinopril 36 hour washout' -> 'lisinopril 36 hour washout?'
  reworded  q127: 'Which patient was started on warfarin for a mechanic' -> 'quick question: Which person was started on warfarin for a m'
  near_miss q128: 'Who had a kidney transplant and needed tacrolimus le' -> 'Who did not have a kidney transplant and needed tacrolimus l'

== 5. Semantic cache on top of the exact cache: threshold sweep on fold A (even qids), embedder = char 3-5 gram TF-IDF (numpy) ==
 guard  threshold  sem_hit  wrong_hit  wrong_near_miss  reworded_hit  guard_blocked  quality
 False      0.700    0.442      0.204               29         0.565              0    0.664
 False      0.750    0.366      0.201               26         0.513              0    0.664
 False      0.800    0.284      0.134               24         0.443              0    0.668
 False      0.850    0.229      0.128               18         0.374              0    0.668
 False      0.880    0.189      0.116               19         0.330              0    0.661
 False      0.900    0.119      0.104               17         0.304              0    0.653
 False      0.920    0.073      0.061               13         0.304              0    0.653
 False      0.940    0.034      0.030                6         0.287              0    0.653
 False      0.960    0.006      0.006                0         0.278              0    0.653
 False      0.980    0.000      0.000                0         0.278              0    0.653
  True      0.700    0.232      0.012                0         0.565             36    0.664
  True      0.750    0.198      0.015                0         0.504             31    0.664
  True      0.800    0.149      0.015                0         0.443             25    0.668
  True      0.850    0.113      0.012                0         0.374             20    0.668
  True      0.880    0.079      0.006                0         0.330             19    0.661
  True      0.900    0.015      0.000                0         0.304             18    0.653
  True      0.920    0.012      0.000                0         0.304             14    0.653
  True      0.940    0.003      0.000                0         0.287              6    0.653
  True      0.960    0.000      0.000                0         0.278              1    0.653
  True      0.980    0.000      0.000                0         0.278              0    0.653
  chosen on fold A: guarded threshold 0.88 (most semantic hits with wrong hits <= 1%); without the guard the same rule picks 0.96
  fold B check at 0.88: semantic hit 0.049, wrong hit 0.000 with guard; without guard: semantic hit 0.140, wrong hit 0.091
  cosine to the original question: reworded median 0.761 (10th pct 0.634); near misses median 0.896 (90th pct 0.956): they overlap, so a threshold alone cannot separate them
    0.966 [negation] 'kidney function wors' vs 'no kidney function worse'
    0.965 [negation] 'patient allergic to ' vs 'no patient allergic to p'
    0.962 [negation] 'new diabetes presenti' vs 'no new diabetes presentin'

== 9. The habits ladder on the full SIMULATED traffic (each row adds one habit) ==
  0 baseline: big, top 5, no cache             $2.049/1k req, 1.15 calls/req, 992 prompt tok/req, mean 1.78 s, p50 1.411 s, p95 4.36 s, hit 0.00, wrong hit 0.000, quality 0.731
  1 + exact cache (normalized, versioned)      $0.733/1k req, 0.46 calls/req, 360 prompt tok/req, mean 0.65 s, p50 0.000 s, p95 2.36 s, hit 0.57, wrong hit 0.000, quality 0.742
  2 + semantic cache (guarded, 0.88)           $0.688/1k req, 0.43 calls/req, 337 prompt tok/req, mean 0.62 s, p50 0.000 s, p95 2.31 s, hit 0.60, wrong hit 0.000, quality 0.751
  3 + token budget (80 ctx, cap 48)            $0.354/1k req, 0.45 calls/req, 172 prompt tok/req, mean 0.60 s, p50 0.000 s, p95 2.44 s, hit 0.60, wrong hit 0.000, quality 0.749
  4 + routing: rule router                     $0.300/1k req, 0.47 calls/req, 181 prompt tok/req, mean 0.46 s, p50 0.000 s, p95 1.88 s, hit 0.60, wrong hit 0.000, quality 0.712
  5 + static prefix first (prompt cache)       $0.205/1k req, 0.47 calls/req, 181 prompt tok/req, mean 0.46 s, p50 0.000 s, p95 1.88 s, hit 0.60, wrong hit 0.000, quality 0.712
  risk check: semantic cache WITHOUT the guard       wrong hit 0.088, stale served 0, quality 0.714, $0.186/1k
  risk check: cache keys WITHOUT note versions       wrong hit 0.002, stale served 145, quality 0.706, $0.179/1k
  risk check: semantic threshold 0.78, no guard (loose) wrong hit 0.151, stale served 0, quality 0.711, $0.155/1k
  baseline -> ship: cost 2.049 -> 0.205 USD per 1k requests (90% less), mean 1.78 -> 0.46 s, p50 1.41 -> 0.000 s, p95 4.36 -> 1.88 s, quality 0.731 -> 0.712

(separate venv: + sentence-transformers 6.3.0, torch 2.15.0 CPU, all-MiniLM-L6-v2, cross-encoder/ms-marco-MiniLM-L6-v2; MOCK models)
$ python day52_cost_eval.py --freeze-thresholds
== 1. Data: 162 questions over 80 SIMULATED discharge summaries (126 answerable, 36 unanswerable); 1000 SIMULATED requests ==
  retrieval = Day 49 full-router (MiniLM + BM25, RRF, cross-encoder rerank); semantic cache embedder = all-MiniLM-L6-v2 (sentence-transformers, CPU)
  request forms: verbatim 346, surface 157, reworded 321, near_miss 176; unique texts 463, unique intents 211
  popularity (Zipf): the 10 most asked questions are 50% of requests; notes [3, 6, 19, 29] get an addendum at request 600
  surface   q69: 'lisinopril 36 hour washout' -> 'lisinopril 36 hour washout?'
  reworded  q127: 'Which patient was started on warfarin for a mechanic' -> 'quick question: Which person was started on warfarin for a m'
  near_miss q128: 'Who had a kidney transplant and needed tacrolimus le' -> 'Who did not have a kidney transplant and needed tacrolimus l'

== 2. Price cards (list prices, USD per 1M tokens), ASSUMED latency, prompt anatomy ==
  big   grok-4.7 (role: big)     in $2.00  cached in $0.50  out $6.00   latency = 0.60 s + 0.15 ms/in tok + 25 ms/out tok (x jitter, 3% slow tail)
  small grok-4.3 (role: small)   in $1.25  cached in $0.20  out $2.50   latency = 0.30 s + 0.06 ms/in tok + 10 ms/out tok (x jitter, 3% slow tail)
  judge grok-4.7 (role: judge)   in $2.00  cached in $0.50  out $6.00   latency = 0.60 s + 0.15 ms/in tok + 25 ms/out tok (x jitter, 3% slow tail)
  Batch API: 20% off, results typically within 24 h. Tokens = characters / 4 (estimate).
  grounding prompt, average tokens: system 49, rules + abstain + format 163, context (5 chunks) 599, question 9
  shared prefix between two different requests: default layout 71 tokens, static parts first 234 tokens (cacheable at the cached-input price if the provider caches a prefix this short; many need about 1,024 tokens, check yours)
  few-shot judge prompt: 512 static tokens (system, rubric, 4 examples); default layout shares 62

== 3. Baseline: every request -> big model, top 5 full chunks, no cache, one call at a time ==
  $2.132/1k req, 1.15 calls/req, 1028 prompt tok/req, mean 1.90 s, p50 1.523 s, p95 4.48 s, hit 0.00, wrong hit 0.000, quality 0.754
  total for 1000 requests: 1154 calls, 1,028,461 prompt + 32,994 completion tokens, $2.132; repairs (2nd call) 154

== 4. Exact cache: key = prompt version + scope + question ==
  raw text key                   hit 0.488 (verbatim 0.69, surface 0.30, reworded 0.35, near miss 0.52), $0.936/1k, stale served 0, invalidated 49, quality 0.754
  normalized key                 hit 0.570 (verbatim 0.74, surface 0.70, reworded 0.35, near miss 0.52), $0.779/1k, stale served 0, invalidated 45, quality 0.771
  normalized, no note versions   hit 0.615 (verbatim 0.77, surface 0.75, reworded 0.41, near miss 0.57), $0.692/1k, stale served 175, invalidated 0, quality 0.771
  normalizing case, spacing and punctuation is free; versioned keys turn stale answers into misses

== 5. Semantic cache on top of the exact cache: threshold sweep on fold A (even qids), embedder = all-MiniLM-L6-v2 (sentence-transformers, CPU) ==
 guard  threshold  sem_hit  wrong_hit  wrong_near_miss  reworded_hit  guard_blocked  quality
 False      0.700    0.607      0.244               42         0.757              0    0.616
 False      0.750    0.585      0.241               41         0.722              0    0.653
 False      0.800    0.540      0.259               36         0.713              0    0.686
 False      0.850    0.488      0.241               36         0.643              0    0.701
 False      0.880    0.470      0.226               36         0.600              0    0.701
 False      0.900    0.415      0.207               33         0.539              0    0.705
 False      0.920    0.381      0.192               30         0.496              0    0.694
 False      0.940    0.305      0.140               25         0.443              0    0.701
 False      0.960    0.223      0.104               18         0.409              0    0.690
 False      0.980    0.131      0.049                4         0.357              0    0.694
  True      0.700    0.238      0.012                0         0.591             60    0.690
  True      0.750    0.235      0.009                0         0.600             56    0.705
  True      0.800    0.235      0.009                0         0.600             51    0.705
  True      0.850    0.223      0.009                0         0.583             45    0.712
  True      0.880    0.216      0.006                0         0.574             41    0.712
  True      0.900    0.183      0.006                0         0.530             33    0.712
  True      0.920    0.159      0.000                0         0.487             30    0.701
  True      0.940    0.137      0.000                0         0.452             24    0.705
  True      0.960    0.116      0.000                0         0.409             17    0.694
  True      0.980    0.082      0.000                0         0.357              5    0.690
  chosen on fold A: guarded threshold 0.8 (most semantic hits with wrong hits <= 1%); without the guard NO threshold keeps wrong hits <= 1%
  fold B check at 0.8: semantic hit 0.211, wrong hit 0.003 with guard; without guard: semantic hit 0.586, wrong hit 0.238
  cosine to the original question: reworded median 0.901 (10th pct 0.799); near misses median 0.965 (90th pct 0.989): they overlap, so a threshold alone cannot separate them
    0.996 [number] '...t on coumadin, INR goal 2-3' vs '...t on coumadin, INR goal 3-3'
    0.995 [opposite] '...ntibiotics de-escalated after the blood cult' vs '...ntibiotics de-escalated before the blood culture'
    0.994 [opposite] '...ent stop taking insulin before coming in?' vs '...ent stop taking insulin after coming in?'

== 6. Token budgets on the base questions (big model, no cache): context size and output cap ==
           context  prompt_tokens  usd_per_1k  p50_s  quality  quality_A  quality_answerable
 top 5 full chunks        940.463       1.940  1.588    0.735      0.667               0.675
 top 3 full chunks        672.821       1.404  1.517    0.710      0.654               0.651
 trim to 80 tokens        413.907       0.883  1.480    0.735      0.704               0.667
trim to 120 tokens        461.920       0.981  1.486    0.741      0.679               0.675
trim to 160 tokens        503.815       1.064  1.492    0.747      0.691               0.683
trim to 240 tokens        584.191       1.224  1.502    0.741      0.679               0.675
trim to 320 tokens        660.593       1.377  1.513    0.741      0.679               0.675
 max_tokens  repairs     ct  usd_per_1k  quality
         32       86 38.988       2.729    0.302
         48       21 30.074       1.996    0.735
         64       16 29.315       1.940    0.735
         96       16 29.315       1.940    0.735
        160       16 29.315       1.940    0.735
        400       16 29.315       1.940    0.735
  chosen on fold A: trim budget 80 tokens (smallest within 1 point of top 5 quality), output cap 48 (smallest that loses nothing). Too tight a cap cuts the JSON, costs a repair call and can fail closed.

== 7. Model routing on the base questions (trimmed context, no cache) ==
                           strategy  quality  usd_per_1k  p50_s  p95_s  big_share  judge_share  route_acc  route_precision  route_recall
                            all big    0.735       0.913  1.480  3.871      1.000        0.000      0.506            0.506         1.000
                          all small    0.494       0.502  0.642  1.500      0.000        0.000      0.494            0.000         0.000
   rule router (reads the question)    0.722       0.774  1.061  3.262      0.568        0.000      0.864            0.826         0.927
cascade: small, escalate on signals    0.747       1.123  1.562  3.613      0.710        0.000      0.772            0.696         0.976
       cascade, trust small abstain    0.519       0.528  0.642  1.765      0.031        0.000      0.525            1.000         0.061
    cascade + judge on small passes    0.747       1.558  2.015  4.009      0.728        0.290      0.753            0.678         0.976
        oracle router (upper bound)    0.747       0.748    NaN    NaN      0.506        0.000      1.000            1.000         1.000
  correct rate by question type (small vs big): abbrev 0.14 vs 0.60; keyword 0.90 vs 0.95; semantic 0.02 vs 0.45; plain 0.96 vs 0.96; shorthand 1.00 vs 1.00
  chosen on fold A: 'rule router (reads the question)' (cheapest within 2 points of all-big quality)

== 8. Batching: concurrency for live traffic, packing and the Batch API for offline jobs ==
  1 in flight: 243 s wall, 0.7 req/s; 4 in flight: 61 s wall, 2.6 req/s; 8 in flight: 31 s wall, 5.2 req/s; 16 in flight: 16 s wall, 9.9 req/s  (162 big-model calls; simulated latencies, real thread pool; each request still takes its own latency)
  embeddings (all-MiniLM-L6-v2 (sentence-transformers, CPU)), measured: 4.87 ms per text one at a time vs 0.63 ms per text in one batch of 463
  judging answers offline (few-shot judge, big-model price, about 45 output tokens per verdict):
 items_per_call  prompt_tokens_per_answer  usd_per_1k_realtime  usd_per_1k_batch_api
              1                   678.609                1.627                 1.302
              5                   282.115                0.834                 0.667
             10                   230.391                0.731                 0.585
             20                   207.529                0.685                 0.548
  packing shares the rubric and examples; risk: one broken reply loses the whole pack, and items can leak into each other

== 9. The habits ladder on the full SIMULATED traffic (each row adds one habit) ==
  0 baseline: big, top 5, no cache             $2.132/1k req, 1.15 calls/req, 1028 prompt tok/req, mean 1.90 s, p50 1.523 s, p95 4.48 s, hit 0.00, wrong hit 0.000, quality 0.754
  1 + exact cache (normalized, versioned)      $0.779/1k req, 0.47 calls/req, 381 prompt tok/req, mean 0.71 s, p50 0.000 s, p95 2.59 s, hit 0.57, wrong hit 0.000, quality 0.771
  2 + semantic cache (guarded, 0.8)            $0.579/1k req, 0.35 calls/req, 283 prompt tok/req, mean 0.53 s, p50 0.003 s, p95 2.26 s, hit 0.67, wrong hit 0.003, quality 0.766
  3 + token budget (80 ctx, cap 48)            $0.286/1k req, 0.36 calls/req, 138 prompt tok/req, mean 0.51 s, p50 0.003 s, p95 2.21 s, hit 0.68, wrong hit 0.003, quality 0.760
  4 + routing: rule router                     $0.242/1k req, 0.37 calls/req, 143 prompt tok/req, mean 0.40 s, p50 0.003 s, p95 1.89 s, hit 0.68, wrong hit 0.003, quality 0.728
  5 + static prefix first (prompt cache)       $0.163/1k req, 0.37 calls/req, 143 prompt tok/req, mean 0.40 s, p50 0.003 s, p95 1.89 s, hit 0.68, wrong hit 0.003, quality 0.728
  risk check: semantic cache WITHOUT the guard       wrong hit 0.218, stale served 0, quality 0.708, $0.107/1k
  risk check: cache keys WITHOUT note versions       wrong hit 0.005, stale served 196, quality 0.718, $0.132/1k
  risk check: semantic threshold 0.70, no guard (loose) wrong hit 0.217, stale served 0, quality 0.697, $0.094/1k
  baseline -> ship: cost 2.132 -> 0.163 USD per 1k requests (92% less), mean 1.90 -> 0.40 s, p50 1.52 -> 0.003 s, p95 4.48 -> 1.89 s, quality 0.754 -> 0.728

== 10. Ship config by request form ==
     form   n   hit  wrong_hit  usd_per_1k  p50_s quality
near_miss 176 0.523      0.000       0.227  0.000     NaN
 reworded 321 0.617      0.006       0.185  0.005   0.660
  surface 157 0.752      0.006       0.123  0.000   0.764
 verbatim 346 0.772      0.000       0.128  0.000   0.775
  a cache hit answers in 0.01 ms median (measured: lookup + embedding); a miss takes 1.05 s median (simulated LLM)

== 11. Snowflake estimate (NOT run), card and regression floors ==
  same token counts on AI_COMPLETE (llama3.1-8b small 0.132, llama3.3-70b big 0.432 AI credits per 1M tokens): baseline 0.459 AI credits, ship 0.045 AI credits for 1000 requests, plus X-Small warehouse time (AUTO_SUSPEND = 60)
  cost_card.json validated and written
  floors ci-numpy: usd/1k <= 0.2252, quality >= 0.682, wrong hit <= 0.005, hit >= 0.571, p95 <= 2.16 s, stale served <= 0
  floors ship-minilm: usd/1k <= 0.1792, quality >= 0.698, wrong hit <= 0.008, hit >= 0.645, p95 <= 2.17 s, stale served <= 0
  cost_thresholds.json: ship-minilm frozen from this run
  written: day52_traffic.csv, results_ship.csv, results_baseline.csv

$ pytest -q
14 passed in 8.47s
```

## What ran, and what did not (note)
Ran on the lesson box: day52_cost_eval.py twice, first with system Python (numpy, pandas and pydantic only: char n-gram semantic cache, LSA retrieval), then the full run in a separate venv with all-MiniLM-L6-v2 (semantic cache and Day 49 dense retrieval) and cross-encoder/ms-marco-MiniLM-L6-v2, both with --freeze-thresholds, plus pytest (14 passed, including the regression replay of the shipped config). Both runs used deterministic MOCK small and big models (no LLM key on the lesson box), so the quality gap between them is planted, and LLM latency comes from an assumed formula with seeded jitter. Measured for real: prompt token estimates of the actual prompts, cache lookups, embeddings, retrieval, the support check and the thread-pool wall time. Not run: a real LLM, and the Snowflake reference (no Snowflake connection on the lesson box).

## Coming up: Days 53-57
Planned outline for Days 53-57 (details may shift):
- Day 53: safety basics: PHI redaction before the prompt, prompt injection hidden in retrieved text.
- Day 54: mini project, a small RAG over simulated clinical documents with an evaluation, a judge and a cost log.
- Days 55-57: RAG frameworks begin (LangChain / LlamaIndex) and Snowflake Cortex.

## Tomorrow (Day 53)
Safety basics for LLM apps on clinical text: redact PHI (names, dates, record numbers) before anything reaches the prompt, detect prompt injection hidden inside retrieved chunks, and measure both with the Day 50-52 pipeline and pytest floors.

## Printables
- Cheat sheet: `day52_v1_cheat_sheet.png`
- Infographic: `day52_v2_infographic.png`
- Code worksheet: `day52_v3_worksheet.png`
- Practice quiz: `day52_v4_quiz.png`
- PDF: `day52_lesson.pdf`

## Podcast script
(Audio: `day52_podcast.mp3`)

Welcome to day fifty two of the Data Analyst to Data Scientist plan. Over the last few days you built grounded answers with citations, and yesterday you learned to measure them with a judge. Today is about the bill and the wait. Every call to a language model costs money for the words you send, money for the words you get back, and a second or two of someone staring at a spinner. So today we build five habits that cut both, and we measure what each one costs in quality.

We started from a simulated request log: one thousand questions about our simulated discharge notes. Real traffic repeats itself, so a few questions are asked again and again. Some come back word for word, some with different capitals or punctuation, some reworded, and some look the same but ask something different, like a dose of forty instead of eighty. Our baseline sent every request to the big model with five full chunks of context. That cost about two dollars and thirteen cents per thousand requests, with a typical wait of about one and a half seconds and a slow tail near four and a half.

Habit one is an exact cache. Before calling the model, normalize the question, so capitals, spaces and punctuation do not matter, but numbers and words do. That alone answered fifty seven percent of requests for free. One detail matters a lot in healthcare: store which version of each note an answer came from. When a note gets an addendum, the old answer becomes a miss, not a stale answer. Without that, our run served almost two hundred outdated answers.

Habit two is a semantic cache. We embed the question and reuse an answer when a past question is similar enough. Here is the surprise. A near miss, like a dose of forty versus eighty, often looks more similar to an embedding than an honest rewording does. Without protection, about one in five requests got another question's answer. So we added a guard: numbers, negations and opposite words must match before a cached answer is served. With the guard, the hit rate rose to about two thirds of requests, and wrong hits stayed under half a percent.

Habit three is a token budget. Instead of five whole chunks, we kept only the sentences that cover the question, about eighty tokens of context. Prompt size per call fell by more than half and quality held on our mock. We also capped the output, and learned that a cap that is too tight cuts the answer mid sentence, triggers a repair call, and costs more, not less.

Habit four is routing. A small, cheaper model can answer plain questions, while shorthand and lay words go to the big one. A simple rule that reads the question before any call kept quality close to the big model at a lower price. A cascade, small first and big when the checks fail, actually cost more here, because the small model failed often and we paid for both calls. Routing only pays when the small model handles most of the traffic.

Habit five is ordering the prompt. Put the static instructions first and the changing context last, so the provider can reuse the shared prefix at a cheaper cached price. And for work that can wait, like re-judging answers overnight, batch it: the Batch API is twenty percent cheaper, and packing ten answers per judge call cut the cost per answer by more than half.

Put together, cost fell from about two dollars and thirteen cents to sixteen cents per thousand requests, and the slow tail dropped from about four and a half seconds to under two. Quality dipped by about two and a half points, mostly from routing, which is a trade-off you should decide on purpose. A reminder: the models were mocks and the latency was simulated, so what you learned today is the method. Measure your own numbers on a real model.

Tomorrow, on Day 53, we cover safety basics: removing patient identifiers before the prompt, and catching instructions hidden inside retrieved text. See you then.
