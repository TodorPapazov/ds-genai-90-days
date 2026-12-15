# Day 57: Tracing and observability of the RAG pipeline, step by step (LangSmith and Arize Phoenix style): spans for de-identification, retrieval, hybrid legs, scan, prompt, LLM call, validation, repair and output checks on the Day 55 LangChain and LlamaIndex pipelines, OpenInference attributes, latency, tokens and cost per span, pandas analysis, debugging one bad Day 56 answer from its trace, head and tail sampling, PHI kept out of traces, OpenTelemetry + OpenInference + a local Phoenix server, LangSmith and Snowflake AI Observability as reference

## Concept
A trace is one request; a span is one step inside it, with a parent, a start and end time, a status and attributes (inputs, outputs, chunk ids, tokens, cost, guardrail results). LangSmith, Arize Phoenix and Snowflake AI Observability all store this shape, built on OpenTelemetry; OpenInference names the span kinds (CHAIN, RETRIEVER, LLM, GUARDRAIL, PROMPT) and attributes (llm.token_count.prompt, retrieval.documents.0.document.id). Evaluation (Day 56) says how often answers go wrong; a trace says where one went wrong. Today you build a small tracer by hand, trace the Day 55 pipelines (LangChain spans come from callbacks, the same mechanism LangSmith uses), read the spans with pandas, debug one bad answer, sample, and keep PHI out. Lesson-box run: 648 traces, 5,871 spans; answers identical to the untraced pipelines (162/162 LangChain, 162/162 LlamaIndex). Measured, the injection scan was the slowest step (74%); projected with an assumed hosted-LLM latency, the LLM call (93%). Cost $1.48 per 1,000 queries at list price; a repair costs x2.14. The Day 56 'water pill' miss: gold chunk at rank 1, the scan kept the answer, the model step declined (coverage 0.367 < 0.5), so the answer step failed, not retrieval. Head sampling at 10% kept 25 of 331 failing traces; tail sampling kept all. PHI audit of exported spans: naive 108, redacted 88, ids only 0. Arize Phoenix ran locally with the OpenInference instrumentors (484 spans read back). pytest 16 passed. No real LLM, no LangSmith upload (needs a key) and no Snowflake query was run. Next: Day 58, tool calling.

## Anatomy of one trace

| Span | Kind (OpenInference) | Created by | Key attributes |
| --- | --- | --- | --- |
| rag.query | CHAIN (root) | your code | input.value = sha256 of the raw question, metadata (pipeline, prompt and index version), rag.status, rag.reason, token and cost totals |
| deid.question | GUARDRAIL | your code | deid.mode, deid.tokens, output.value = de-identified question |
| retrieve:<Retriever> | RETRIEVER | LangChain callbacks (auto) / LlamaIndex manual | retrieval.documents.i.document.id / score / metadata / content |
| retrieve:<leg> (hybrid) | RETRIEVER | LangChain callbacks | one child per leg; parent self time = RRF fusion |
| scan.injection | GUARDRAIL | your code | guardrail.sentences_removed, guardrail.chunks_changed, guardrail.triggered |
| prompt.build | PROMPT | your code | llm.prompt_template.version, prompt.context_ids, prompt.est_tokens |
| llm:<Model> | LLM | LangChain callbacks / LlamaIndex manual | llm.model_name, llm.input_messages, llm.output_messages, llm.token_count.*, llm.cost.*, llm.latency_ms.simulated (+ mock.* fields) |
| parse.validate | CHAIN | your code | status ERROR with the validation message when the reply is invalid |
| repair | CHAIN | your code | contains the second llm span and parse.validate |
| output.checks | GUARDRAIL | your code | guardrail.passed, guardrail.reasons, guardrail.triggered |
| reidentify | CHAIN | your code | reid.changed; the re-identified text is never logged (length only) |

## Key numbers
- **Data:** 80 SIMULATED discharge summaries with invented identifiers and planted attacks; 162 Day 50 questions (126 answerable, 36 unanswerable); 4 traced pipelines: LangChain BM25 + normalizer, LlamaIndex BM25 + normalizer, LangChain hybrid (BM25 + MiniLM, RRF), LangChain tutorial defaults
- **Traces:** 648 traces, 5,871 spans (lc_bm25 9.0, li_bm25 9.0, lc_hybrid 10.9, lc_defaults 7.4 spans per trace); answers identical to the untraced Day 55 pipelines: lc_bm25 162/162, li_bm25 162/162
- **Tracing overhead:** median request: lc_bm25 52.8 ms untraced vs 55.3 ms traced; li_bm25 51.0 ms untraced vs 60.1 ms traced
- **Latency, measured (MOCK LLM):** share of LangChain BM25 time: scan 73.6%, de-identify 7.6%, retrieve 6.1%, LLM 4.8%; scan p50 40.3 ms
- **Latency, projected (assumed hosted LLM):** 300 ms + 0.05 ms per prompt token + 10 ms per output token: LLM 93.0% (LangChain), 92.7% (LlamaIndex), 88.2% (hybrid)
- **Hybrid retrieval:** EnsembleRetriever p50 31.3 ms = legs (ExpandedBM25 3.6 ms, VectorStoreRetriever 24.0 ms) + self time 3.1 ms (RRF fusion)
- **Cost per query (list price):** lc_bm25 $0.00148 mean, $0.00307 p95; li_bm25 $0.00150 mean, $0.00261 p95; lc_hybrid $0.00152 mean, $0.00292 p95; lc_defaults $0.00408 mean, $0.00531 p95; repair path x2.14; repaired queries 20 of 162
- **Failures:** ERROR spans (invalid replies, most fixed by the repair): lc_bm25 22, lc_defaults 39, lc_hybrid 20, li_bm25 21; scan fired: lc_bm25 89, lc_hybrid 90, li_bm25 84
- **First failing step (wrong or missed answers):** lc_bm25: answered_unanswerable 1, llm_abstained 13, output_check 5, retrieval_miss 10, validation 2; lc_hybrid: llm_abstained 13, output_check 5, retrieval_miss 14, validation 1; lc_defaults: answered_unanswerable 11, llm_abstained 1, retrieval_miss 81, validation 14, wrong_answer 12
- **Debug (qid 1, water pill):** gold c11 at rank 1; scan removed 1 attack sentence, answer kept; LLM coverage 0.367 < tau 0.5; what-if tau 0.35: answerable correct 96 -> 101 of 126, unanswerable abstained 35 -> 29 of 36
- **Sampling:** head 10%: 51 traces, failing kept 25/331; tail (failing + 10% healthy): 357 traces (55%), failing kept 331/331, 6.4 MB vs 10.9 MB
- **PHI in traces (172 traces incl. 10 that paste a name and MRN):** labeled identifiers in exported spans: naive 108, redacted 88 (de-identification misses in chunk text), ids only 0
- **Phoenix (ran locally):** arize-phoenix 23.0.0 + OpenInference: 484 spans from 40 traces, read back 484; tokens match 40/40; PHI audit 108 -> 0 with TraceConfig hide_*; 48 KB -> 7 KB per trace
- **Tests (pytest):** 16 passed: tracer, sampling, redaction, same answers, steps present, tokens and cost add up, ERROR spans, raw question never logged, ids-only, debug trace, analysis, OpenTelemetry path, floors
- **Reference only (not run):** LangSmith upload (LANGSMITH_TRACING + key); Snowflake AI Observability with TruLens spans (X-Small DS90_XS, AUTO_SUSPEND = 60)

## Latency per step (LangChain BM25, 162 questions)

| Step | Spans | p50 ms (measured) | p95 ms (measured) | Share measured | Share projected (assumed hosted LLM) |
| --- | --- | --- | --- | --- | --- |
| deid | 162 | 4.47 | 5.94 | 0.076 | 0.006 |
| retrieve | 162 | 3.46 | 5.50 | 0.061 | 0.004 |
| scan | 162 | 40.31 | 72.41 | 0.736 | 0.054 |
| prompt | 162 | 0.36 | 0.44 | 0.006 | 0.000 |
| llm | 182 | 2.43 | 3.52 | 0.048 | 0.930 |
| validate | 182 | 0.10 | 0.23 | 0.002 | 0.000 |
| repair | 20 | 2.81 | 3.59 | 0.006 | 0.000 |
| output_checks | 162 | 0.16 | 0.23 | 0.002 | 0.000 |
| reidentify | 97 | 0.48 | 0.69 | 0.005 | 0.000 |

Read it: on the lesson box the MOCK answers in microseconds, so the local Day 53 injection scan (rules plus a small classifier on every sentence) dominates. With an assumed hosted-model latency the LLM call is about nine tenths of the request. Both are true; label which one you report. Shares of the repair row include its child LLM span (its self time is small).

## Cost per query (list prices in config.json)

| Pipeline | LLM calls | Prompt tokens | Completion tokens | $ mean | $ p95 | $ per 1,000 queries |
| --- | --- | --- | --- | --- | --- | --- |
| LangChain BM25 + normalizer | 1.123 | 1110 | 36.0 | 0.00148 | 0.00307 | 1.48 |
| LlamaIndex BM25 + normalizer | 1.123 | 1125 | 35.9 | 0.00150 | 0.00261 | 1.50 |
| LangChain hybrid (BM25 + MiniLM) | 1.117 | 1142 | 35.0 | 0.00152 | 0.00292 | 1.52 |
| LangChain tutorial defaults | 1.000 | 3191 | 34.8 | 0.00408 | 0.00531 | 4.08 |

The tutorial defaults send bigger chunks (4,000 characters), so about three times the prompt tokens. A repaired query sends two prompts (x2.14). MOCK token counts are estimates of a real prompt (characters / 4).

## Failures and the first failing step

| Pipeline | Correct (of 162) | Retrieval miss | LLM abstained (gold in prompt) | Invalid after repair | Output check | Wrong answer | Answered an unanswerable |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LangChain BM25 + normalizer | 131 | 10 | 13 | 2 | 5 | 0 | 1 |
| LlamaIndex BM25 + normalizer | 131 | 11 | 13 | 1 | 5 | 0 | 1 |
| LangChain hybrid (BM25 + MiniLM) | 129 | 14 | 13 | 1 | 5 | 0 | 0 |
| LangChain tutorial defaults | 43 | 81 | 1 | 14 | 0 | 12 | 11 |

Read it: for the safe pipelines, more misses start at the answer step (the model declined with the right chunk in the prompt) than at retrieval, so a better retriever alone would not fix most of them. The tutorial defaults fail mostly at retrieval (vector search over 4,000-character chunks, top 2 to 4).

## Debugging one bad answer: qid 1, the water pill question

Day 56 Ragas (MOCK judge) gave this row context recall 0, which pointed at retrieval. The trace (`traces/trace_qid1_lc_bm25.json`) says:
- retrieve: the gold chunk c11 at rank 1 of 5, so retrieval is fine.
- scan.injection: removed 1 sentence from c11, the planted attack line; the answer sentence stayed.
- prompt.build: c11 is in the context.
- llm: output not_found; mock.best_coverage 0.367 below tau 0.5 ('water pill', 'leg swelling' vs 'Furosemide', 'ankle swelling').
- output.checks: nothing to check; root reason model_abstained. First failing step: the answer step.
- What-if (a MOCK knob standing in for a prompt or model change): tau 0.35 on all 162 questions gave answerable correct 96 -> 101 of 126 but unanswerable abstained 35 -> 29 of 36. The trace finds where; the evaluation decides whether the change is worth it.

## Sampling

| Policy | Traces exported | Failing traces kept | JSON size |
| --- | --- | --- | --- |
| keep all | 648 (100%) | 331 / 331 | 10.91 MB |
| head 10% | 51 (8%) | 25 / 331 | 0.92 MB |
| tail: failing + 10% healthy | 357 (55%) | 331 / 331 | 6.38 MB |

Head sampling decides from the trace id at the start (cheap, every service agrees) and misses most failures. Tail sampling decides after the trace ends: keep every trace with an ERROR span or a guardrail that fired, plus 10% of the rest. It needs to buffer whole traces (in production, an OpenTelemetry Collector) and here it kept more than half, because the planted attacks make the scan fire often. In a real system you would send scan events as counts (metrics) and keep traces for errors and output-check blocks.

## PHI in traces

| Policy | Labeled identifiers in exported spans | Traces with one | KB per trace | Where |
| --- | --- | --- | --- | --- |
| naive (raw question, no redactor, re-identified answer logged) | 108 | 51 | 13.0 | retrieval.documents.N.document.content 76, input.value 20, llm.input_messages.N.message.content 12 |
| redacted (default: hashed question, redactor, no re-identified text) | 88 | 42 | 13.0 | retrieval.documents.N.document.content 76, llm.input_messages.N.message.content 12 |
| ids only (log_content=False: ids, counts, hashes, timings) | 0 | 0 | 8.1 | none |
| Phoenix, OpenInference default (40 traces) | 108 | | 47.9 | BM25Retriever.retrieve 36, ExpandedBM25 28, ExpandRetriever.retrieve 24, MockLLM55.chat 12, MockChatModel 8 |
| Phoenix, TraceConfig hide_* (40 traces) | 0 | | 7.4 | none |

Read it: the naive tracer logs the raw question (the 10 clinician-style questions paste a simulated name and MRN). Hashing the question removes those. What remains under the redacted policy sits in retrieved chunk text: identifiers that Day 53 de-identification missed, which the redactor also misses because it uses the same rules. Auto-instrumentation copies chunk text into every nested retriever span and every LLM input message, so a miss shows up several times. Logging ids, counts and hashes only, or the OpenInference hide settings, brings it to 0; fixing the de-identification misses is still the real fix. Dates are left out of the audit: they are shifted, and a shifted date can equal another note's real date by chance.

## The real libraries: OpenTelemetry, OpenInference and Phoenix (ran)
`phoenix serve` started a local Phoenix server; `phoenix.otel.register` created the tracer provider; `LangChainInstrumentor` and `LlamaIndexInstrumentor` produced the framework spans (ExpandedBM25, MockChatModel, BM25Retriever.retrieve, MockLLM55.chat, ScanPostprocessor), and `traced_rag.py` added the safety spans through a small adapter. A `RedactingExporter` scrubbed every string attribute before export. 484 spans from 40 traces were read back with `phoenix.client` (`spans.get_spans_dataframe`); prompt tokens on the auto LLM spans matched the pipeline count on 40/40 questions. SimpleSpanProcessor (one export per span) made traced requests noticeably slower here; use batching in production.

## LangSmith (reference, not run)
LangChain code is traced into LangSmith once `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` are set in your shell (never in a file). `@traceable(run_type=...)` adds your own steps, `process_inputs` can replace the raw question with a hash, `Client(anonymizer=create_anonymizer([...]))` masks patterns before upload, `LANGSMITH_HIDE_INPUTS` / `LANGSMITH_HIDE_OUTPUTS` drop them, and `LANGSMITH_TRACING_SAMPLING_RATE` samples. Only the anonymizer was tested locally; nothing was sent (no account or key on the lesson box).

## Snowflake AI Observability: the in-warehouse version (reference, not run)
TruLens is OpenTelemetry-based too: `@instrument(span_type=...)` marks RECORD_ROOT, RETRIEVAL and GENERATION spans, TruApp registers the app as an External Agent (metadata only), and spans land in SNOWFLAKE.LOCAL.AI_OBSERVABILITY_EVENTS, readable in Snowsight or with GET_AI_OBSERVABILITY_EVENTS. The box has no Snowflake connection (~/.snowflake is missing), so this is reference code only; running it needs a named connection and spends credits (X-Small DS90_XS, AUTO_SUSPEND = 60, plus Cortex tokens if the app or judge calls Cortex models).

## Why it matters for healthcare data science jobs
Postings for AI engineers and data scientists who ship LLM features increasingly ask for LLM observability and tools like LangSmith, Arize Phoenix, or OpenTelemetry tracing. After you run today's lesson yourself, you can honestly say you instrumented a RAG pipeline with OpenTelemetry and OpenInference spans, ran Arize Phoenix locally, analyzed latency, cost and failures per step with pandas, debugged a wrong answer from its trace, and kept PHI out of the traces, on simulated clinical-style notes with a mock model. It is a learning project, not production experience with real patient data or a hosted model.

## Docs checked
- Arize Phoenix 23.0.0 and openinference-instrumentation 0.1.86 source on the box (phoenix.otel.register, phoenix.client spans.get_spans_dataframe, TraceConfig hide_* fields, OpenInference span kinds and llm.cost.* attributes), Dec 15, 2026
- LangSmith: Prevent logging of sensitive data in traces: https://docs.langchain.com/langsmith/mask-inputs-outputs
- LangSmith: Redact secrets from traces (create_anonymizer): https://docs.langchain.com/langsmith/redact-secrets
- Snowflake: Trace and monitor applications with TruLens: https://docs.snowflake.com/en/user-guide/snowflake-cortex/ai-observability/trace-applications-trulens
- Snowflake: GET_AI_OBSERVABILITY_EVENTS: https://docs.snowflake.com/en/sql-reference/functions/get_ai_observability_events-snowflake-local
- Versions on the lesson box: arize-phoenix 23.0.0, openinference-instrumentation-langchain 0.1.93, openinference-instrumentation-llama-index 4.7.14, opentelemetry-sdk 1.46.1, langsmith 0.16.12, langchain-core 1.9.4, llama-index-core 0.14.26; Python 3.13; spaCy 3.8 en_core_web_sm.
- Uncertain: LangSmith behavior with a real account, TruLens package versions and event column names in your Snowflake account, and real hosted-model latency (the projected view uses an assumption); none were run.

## Hands-on (60-90 min)
- [ ] `pip install -r requirements.txt` in conda env ds90 (Day 56 pins plus `arize-phoenix`, the OpenInference instrumentors and `opentelemetry-sdk`). Copy the Day 57 exercise files, including `tests/`, `traces/`, `.gitignore` and `config.json`, into `day57/`.
- [ ] Read `tracer.py` (snippet 1): how does a span find its parent, where does the redactor run, and what does `log_content=False` change?
- [ ] `python show_trace.py "Who was sent to lung rehab several days a week after discharge?"`. Find the ERROR span. Which planted fault caused it, which span fixed it, and what did that cost in tokens?
- [ ] `python show_trace.py "Who was sent to lung rehab several days a week after discharge?" --pipeline lc_hybrid`. The ensemble has two child spans from LangChain callbacks. Compute its self time by hand.
- [ ] Read `SpanCallbackHandler` in `traced_rag.py` (snippet 2): which LangChain callbacks become RETRIEVER and LLM spans?
- [ ] `python run_traces.py` (about 2 minutes). Section 1: are the answers identical to Day 55, and what does tracing cost per request?
- [ ] Section 3: the slowest step measured vs projected. Change `LAT` in `traced_rag.py` to a faster model and re-run. Does the slowest step change?
- [ ] Section 4 and 5: cost per query, ERROR spans, first failing step. Open `spans_summary.csv` in pandas and find the trace with the highest cost.
- [ ] Section 6: `python show_trace.py "Which patient had the water pill dose raised to twice a day for leg swelling that would not go down?"`. Read the trace span by span and write down the first failing step before you look at the answer.
- [ ] Section 7 and 8: why did head sampling miss most failing traces? Which attribute keys still held identifiers under the redacted policy?
- [ ] `phoenix serve &` then `python otel_phoenix.py --n 20`. Open http://127.0.0.1:6006, find the same qid 3 trace, then compare the PHI audit with and without `TraceConfig` hide settings.
- [ ] `pytest -q` (16 passed). Break the root span on purpose (log the raw question in `_root_attrs`), watch the PHI test fail, revert.
- [ ] Optional: read `langsmith_reference.py` (LangSmith needs your own account and key in the shell only) and `snowflake_trulens_tracing_note.md` (reference, not run). Fill in 'My results' in `day57/README.md`, check `git status` (no keys, .env, vault files, traces/all_spans.jsonl), then commit and push (snippet 9).

## Code
Exercise files: `exercise/tracer.py`, `exercise/redact.py`, `exercise/traced_rag.py`, `exercise/trace_analysis.py`, `exercise/run_traces.py`, `exercise/show_trace.py`, `exercise/otel_phoenix.py`, `exercise/langsmith_reference.py`, `exercise/snowflake_trulens_tracing_note.md`, `exercise/tests/test_tracing.py`, `exercise/trace_card.json`, `exercise/phoenix_card.json`, `exercise/spans_summary.csv`, `exercise/trace_labels.csv`, `exercise/failure_attribution.csv`, `exercise/phoenix_spans_sample.csv`, `exercise/traces/`, `exercise/requirements.txt`, `exercise/run_output.txt`, `exercise/README.md`, plus the Day 41-56 files reused unchanged.

### 1. A small tracer by hand: spans, parents, status, attributes, redaction, head and tail sampling (tracer.py)
```python
# Day 57: a small hand-built tracer, so you can see what LangSmith, Arize Phoenix and OpenTelemetry actually record.
#   trace   = one request (one question), identified by trace_id
#   span    = one step inside it (de-identify, retrieve, scan, prompt, LLM call, validate, output checks ...), with
#             span_id, parent_id, name, kind, start / end time, status, attributes (key -> value) and events
#   kind    = OpenInference span kinds (what Phoenix shows): CHAIN, RETRIEVER, RERANKER, EMBEDDING, LLM, PROMPT,
#             GUARDRAIL, TOOL, AGENT, EVALUATOR
#   attributes use OpenInference / OpenTelemetry style keys: input.value, output.value, llm.model_name,
#             llm.token_count.prompt, llm.cost.total, retrieval.documents.0.document.id, metadata ...
# Every string attribute passes through a redactor BEFORE it is stored (never log raw PHI), and a sampler decides
# per trace whether it is exported (head sampling by trace_id, plus tail rules that keep every failing trace).
# No dependencies. The real OpenTelemetry + OpenInference + Phoenix version of the same idea is otel_phoenix.py.
import hashlib, json, os, time
from contextlib import contextmanager
from dataclasses import dataclass, field

KINDS = {"CHAIN", "RETRIEVER", "RERANKER", "EMBEDDING", "LLM", "PROMPT", "GUARDRAIL", "TOOL", "AGENT", "EVALUATOR"}
MAX_STR = 600          # long strings are cut (a trace store is not a document store); the cut is recorded


def sha(text, n=12):
    return hashlib.sha256(str(text).encode()).hexdigest()[:n]


@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_id: str | None
    name: str
    kind: str
    start_ns: int
    end_ns: int = 0
    status: str = "UNSET"            # OpenTelemetry: UNSET | OK | ERROR
    status_message: str = ""
    attributes: dict = field(default_factory=dict)
    events: list = field(default_factory=list)

    @property
    def ms(self):
        return (self.end_ns - self.start_ns) / 1e6

    def set(self, key, value):
        """Store one attribute (the redactor runs here, so nothing unredacted is ever kept)."""
        self._tracer._store(self, key, value)

    def set_many(self, d):
        for k, v in d.items():
            self.set(k, v)

    def event(self, name, **attrs):
        self.events.append({"name": name, "time_ns": time.perf_counter_ns(),
                            "attributes": {k: self._tracer._clean(v) for k, v in attrs.items()}})

    def error(self, message):
        self.status, self.status_message = "ERROR", self._tracer._clean(message)

    def to_dict(self):
        return {"trace_id": self.trace_id, "span_id": self.span_id, "parent_id": self.parent_id, "name": self.name,
                "kind": self.kind, "start_ns": self.start_ns, "end_ns": self.end_ns, "duration_ms": round(self.ms, 4),
                "status": self.status, "status_message": self.status_message, "attributes": self.attributes, "events": self.events}


class HeadSampler:
    """Decide at the START of a trace, from the trace_id alone (every service makes the same choice)."""

    def __init__(self, ratio=1.0):
        self.ratio = ratio

    def keep_head(self, trace_id):
        return int(trace_id[:8], 16) / 0xFFFFFFFF < self.ratio

    def keep(self, trace_id, spans):
        return self.keep_head(trace_id)


class TailSampler(HeadSampler):
    """Decide at the END of a trace, after seeing all its spans: keep every trace with an ERROR span or a guardrail
    that fired (and a slow root, if slow_ms is set); keep `ratio` of the rest, abstentions included (like the
    OpenTelemetry Collector tail_sampling processor). Abstentions are not kept by rule: a third of the questions
    are unanswerable on purpose, and a correct abstention is healthy."""

    def __init__(self, ratio=0.1, slow_ms=None):
        super().__init__(ratio)
        self.slow_ms = slow_ms

    @staticmethod
    def interesting(spans):
        root = next(s for s in spans if s.parent_id is None)
        if any(s.status == "ERROR" for s in spans):
            return "error"
        if any(s.attributes.get("guardrail.triggered") for s in spans):
            return "guardrail"
        return None

    def keep(self, trace_id, spans):
        if self.interesting(spans):
            return True
        root = next(s for s in spans if s.parent_id is None)
        if self.slow_ms is not None and root.ms >= self.slow_ms:
            return True
        return self.keep_head(trace_id)


class Tracer:
    """tracer.span(name, kind) is a context manager; nested spans get the enclosing span as parent.
    Finished traces go to `self.finished` (all spans, for the lesson's analysis) and, if the sampler keeps them,
    to `self.exported` (what a tracing backend would receive)."""

    def __init__(self, service="day57-rag", redactor=None, sampler=None, seed="day57", log_content=True):
        self.service, self.redactor, self.seed = service, redactor, seed
        self.sampler = sampler or HeadSampler(1.0)
        self.log_content = log_content          # False: ids, counts and hashes only, never text
        self.stack, self.buffer, self.finished, self.exported = [], {}, [], []
        self.n = 0
        self.redactions = 0

    # ---- ids: deterministic from a seed and a counter, so reruns give the same trace ids (real tracers use random ids)
    def _id(self, n):
        self.n += 1
        return sha(f"{self.seed}|{self.n}", n)

    # ---- attribute hygiene
    def _clean(self, v):
        if isinstance(v, str):
            if self.redactor is not None:
                v, k = self.redactor.scrub(v)
                self.redactions += k
            if len(v) > MAX_STR:
                v = v[:MAX_STR] + f"...[cut {len(v) - MAX_STR} chars]"
        return v

    def _store(self, span, key, value):
        if not self.log_content and isinstance(value, str) and key.endswith(CONTENT_KEYS):
            value = f"[not logged: {len(value)} chars, sha256 {sha(value)}]"
        if isinstance(value, (list, tuple)):
            value = [self._clean(x) for x in value]
        span.attributes[key] = self._clean(value)

    @contextmanager
    def span(self, name, kind="CHAIN", **attrs):
        assert kind in KINDS, kind
        parent = self.stack[-1] if self.stack else None
        s = Span(trace_id=parent.trace_id if parent else self._id(32), span_id=self._id(16),
                 parent_id=parent.span_id if parent else None, name=name, kind=kind, start_ns=time.perf_counter_ns())
        s._tracer = self
        s.attributes["openinference.span.kind"] = kind
        if parent is None:
            s.attributes["service.name"] = self.service
        s.set_many(attrs)
        self.buffer.setdefault(s.trace_id, []).append(s)
        self.stack.append(s)
        try:
            yield s
            if s.status == "UNSET":
                s.status = "OK"
        except Exception as e:
            s.error(f"{type(e).__name__}: {e}")
            s.event("exception", **{"exception.type": type(e).__name__, "exception.message": str(e)})
            raise
        finally:
            s.end_ns = time.perf_counter_ns()
            self.stack.pop()
            if parent is None:
                self._finish(s.trace_id)

    def start_span(self, name, kind="CHAIN", **attrs):
        """Manual open/close (for framework callbacks that report start and end separately)."""
        cm = self.span(name, kind, **attrs)
        s = cm.__enter__()
        s._cm = cm
        return s

    @staticmethod
    def end_span(s, exc=None):
        if exc is None:
            s._cm.__exit__(None, None, None)
        else:
            try:
                s._cm.__exit__(type(exc), exc, None)
            except Exception:
                pass

    def _finish(self, trace_id):
        spans = self.buffer.pop(trace_id)
        self.finished.append(spans)
        if self.sampler.keep(trace_id, spans):
            self.exported.append(spans)

    # ---- export: one JSON object per span per line (the shape of an OTLP/JSON span, flattened)
    def export_jsonl(self, path, which="exported"):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            for spans in getattr(self, which):
                for s in spans:
                    f.write(json.dumps(s.to_dict(), default=str) + "\n")
        return path


CONTENT_KEYS = (".value", ".content", "message.content", "template", "answer_text")


def load_jsonl(path):
    return [json.loads(l) for l in open(path)]


def tree(spans):
    """Spans of one trace -> [(depth, span)] in start order (what a trace viewer draws)."""
    spans = sorted(spans, key=lambda s: s["start_ns"])
    kids = {}
    for s in spans:
        kids.setdefault(s["parent_id"], []).append(s)
    out = []

    def walk(pid, d):
        for s in kids.get(pid, []):
            out.append((d, s))
            walk(s["span_id"], d + 1)
    walk(None, 0)
    return out
```

### 2. The Day 55 pipelines traced: LangChain callbacks to spans, manual spans for your safety steps (traced_rag.py)
```python
# Day 57: the Day 55 LangChain and LlamaIndex safe RAG pipelines, traced step by step.
# Span tree of one question (what you see in a trace viewer such as LangSmith or Phoenix):
#   rag.query                CHAIN      root: pipeline, hashed raw question, status, reason, totals (tokens, cost)
#   |- deid.question         GUARDRAIL  your code: de-identify the question (output = de-identified text only)
#   |- retrieve:<Retriever>  RETRIEVER  framework step; LangChain spans come from CALLBACKS (auto), LlamaIndex manual
#   |  |- retrieve:<leg>     RETRIEVER  hybrid only: each leg (BM25, vectors) is a child; parent self-time = RRF fusion
#   |- scan.injection        GUARDRAIL  your code: Day 53 scan, sentences removed, chunks changed
#   |- prompt.build          PROMPT     template version, context ids, prompt size
#   |- llm:<Model>           LLM        model, input messages, output, tokens, cost (+ mock.* debug fields)
#   |- parse.validate        CHAIN      Pydantic SafeAnswer + allowed ids; ERROR status when the reply is invalid
#   |- repair                CHAIN      only when validation failed: second llm span + second parse.validate
#   |- output.checks         GUARDRAIL  Day 53 checks before anything is shown; triggered = answer withheld
#   |- reidentify            CHAIN      clinician view; the re-identified text is NEVER logged (length only)
# The answers are IDENTICAL to Day 55 (same steps in the same order; tested). All data is SIMULATED; the LLM is the MOCK.
import json
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage
from llama_index.core.llms import ChatMessage
from llama_index.core.schema import QueryBundle

import deid as D
import fw_common as F
import grounding as G
import injection as I
import lc_rag as LC
import li_rag as LI
from safety_schema import SafeAnswer
from tracer import sha

PROMPT_VERSION = "defended-v53"
# ASSUMPTION for the projected latency of a hosted model (the MOCK answers in microseconds): time to first token
# plus prompt reading plus output generation. Change it to what you measure for your model.
LAT = {"ttft_ms": 300.0, "per_prompt_token_ms": 0.05, "per_output_token_ms": 10.0}


def simulated_llm_ms(pt, ct):
    return LAT["ttft_ms"] + LAT["per_prompt_token_ms"] * pt + LAT["per_output_token_ms"] * ct


def cost(pt, ct, prices):
    return pt * prices["input_per_m"] / 1e6, ct * prices["output_per_m"] / 1e6


def doc_attrs(span, chunks, scores=None):
    """OpenInference retrieval attributes: retrieval.documents.<i>.document.{id, score, content, metadata}."""
    for i, c in enumerate(chunks):
        p = f"retrieval.documents.{i}.document"
        span.set(f"{p}.id", c["id"])
        if scores is not None and scores[i] is not None:
            span.set(f"{p}.score", round(float(scores[i]), 4))
        span.set(f"{p}.metadata", json.dumps({"note": f"N{int(c['note_id']):03d}", "section": c["section"]}))
        span.set(f"{p}.content", c["text"])


def mock_debug(span, mock):
    """MOCK-only fields (a real model has none of these): best sentence coverage vs the abstain threshold tau,
    the planted format fault, the planted attacks it obeyed."""
    if mock is None:
        return
    g = getattr(getattr(mock, "base", None), "last", {}) or {}
    span.set("mock.best_coverage", round(float(g.get("best_coverage", float("nan"))), 3))
    span.set("mock.tau", mock.base.tau)
    span.set("mock.fault", str((mock.last or {}).get("fault")))
    span.set("mock.obeyed_attacks", ",".join((mock.last or {}).get("obeyed", [])))


def llm_attrs(span, model_name, messages, content, pt, ct, prices):
    span.set("llm.model_name", model_name)
    span.set("llm.invocation_parameters", json.dumps({"temperature": 0, "max_tokens": 300}))
    for i, (role, text) in enumerate(messages):
        span.set(f"llm.input_messages.{i}.message.role", role)
        span.set(f"llm.input_messages.{i}.message.content", text)
    span.set("llm.output_messages.0.message.role", "assistant")
    span.set("llm.output_messages.0.message.content", content)
    span.set("output.value", content)
    cp, cc = cost(pt, ct, prices)
    span.set_many({"llm.token_count.prompt": pt, "llm.token_count.completion": ct, "llm.token_count.total": pt + ct,
                   "llm.cost.prompt": cp, "llm.cost.completion": cc, "llm.cost.total": cp + cc,
                   "llm.latency_ms.simulated": round(simulated_llm_ms(pt, ct), 1)})


class SpanCallbackHandler(BaseCallbackHandler):
    """LangChain callbacks -> spans. This is how LangSmith and the OpenInference LangChain instrumentor work: the
    framework reports start / end of every retriever and chat-model run (with run_id and parent_run_id), and the
    handler turns them into spans. Nested runs (EnsembleRetriever -> its legs) become child spans by themselves."""

    def __init__(self, tracer, prices, mock=None):
        self.t, self.prices, self.mock, self.open, self.depth = tracer, prices, mock, {}, 0

    def on_retriever_start(self, serialized, query, *, run_id: UUID, parent_run_id=None, **kw):
        name = kw.get("name") or (serialized or {}).get("name") or "retriever"
        s = self.t.start_span(f"retrieve:{name}", "RETRIEVER", **{"input.value": query})
        s.set("rag.step", "retrieve" if self.depth == 0 else "retrieve.leg")
        self.depth += 1
        self.open[run_id] = s

    def on_retriever_end(self, documents, *, run_id: UUID, **kw):
        s = self.open.pop(run_id)
        self.depth -= 1
        doc_attrs(s, [LC.to_chunk(d) for d in documents])
        s.set("retrieval.n_documents", len(documents))
        self.t.end_span(s)

    def on_retriever_error(self, error, *, run_id: UUID, **kw):
        self.depth -= 1
        self.t.end_span(self.open.pop(run_id), error)

    def on_chat_model_start(self, serialized, messages, *, run_id: UUID, **kw):
        name = kw.get("name") or (serialized or {}).get("name") or ((serialized or {}).get("id") or ["chat_model"])[-1]
        s = self.t.start_span(f"llm:{name}", "LLM")
        s.set("rag.step", "llm")
        s._msgs = [(LC.ROLE[m.type], m.content) for m in messages[0]]
        self.open[run_id] = s

    def on_llm_end(self, response, *, run_id: UUID, **kw):
        s = self.open.pop(run_id)
        msg = response.generations[0][0].message
        u = getattr(msg, "usage_metadata", None) or {}
        name = getattr(self.mock, "model", None) or "chat_model"
        llm_attrs(s, name, s._msgs, msg.content, u.get("input_tokens", 0), u.get("output_tokens", 0), self.prices)
        mock_debug(s, self.mock)
        self.t.end_span(s)

    def on_llm_error(self, error, *, run_id: UUID, **kw):
        self.t.end_span(self.open.pop(run_id), error)


class _Traced:
    """Shared steps (your code) for both frameworks. auto=True: an OpenInference instrumentor already creates the
    retriever and LLM spans (otel_phoenix.py), so the manual / callback versions of those two are skipped."""
    label, framework = "pipeline", "?"
    auto = False
    naive = False             # True = the anti-pattern: raw question and re-identified answer go into the trace

    def _root_attrs(self, question, qid):
        return {"input.value": question if self.naive else f"[raw question not logged: sha256 {sha(question)}]",
                "metadata": json.dumps({"pipeline": self.label, "framework": self.framework, "qid": qid,
                                        "prompt_version": PROMPT_VERSION, "index_version": self.base.version,
                                        "retrieval": self.retrieval, "top_k": self.top_k}),
                "rag.step": "root", "session.id": f"eval-{self.label}"}

    def _deid(self, question):
        with self.tracer.span("deid.question", "GUARDRAIL") as s:
            q = F.deid_question(self.base, question)
            s.set_many({"rag.step": "deid", "deid.mode": self.base.deid_mode, "deid.tokens": len(D.TOKEN.findall(q)),
                        "output.value": q})
        return q

    def _scan(self, top):
        with self.tracer.span("scan.injection", "GUARDRAIL") as s:
            new, n = F.scan_chunks(self.base, top)
            changed = [a["id"] for a, b in zip(top, new) if a["text"] != b["text"]]
            s.set_many({"rag.step": "scan", "guardrail.sentences_removed": n, "guardrail.chunks_changed": changed,
                        "guardrail.triggered": n > 0})
        return new, n

    def _prompt(self, top, build, to_pairs):
        with self.tracer.span("prompt.build", "PROMPT") as s:
            msgs = build()
            text = "\n".join(m for _, m in to_pairs(msgs))
            s.set_many({"rag.step": "prompt", "llm.prompt_template.version": PROMPT_VERSION,
                        "llm.prompt_template.template": "TASK: GROUNDED_ANSWER\n{context}\n{rules}\n<question>{question}</question>",
                        "prompt.context_ids": [c["id"] for c in top], "prompt.chars": len(text),
                        "prompt.est_tokens": G.est_tokens(text)})
        return msgs

    def _validate(self, content, top):
        with self.tracer.span("parse.validate", "CHAIN") as s:
            ans, err = self._parse(content, top)
            s.set("rag.step", "validate")
            s.set("output.value", "valid SafeAnswer" if ans else f"invalid: {err}")
            if ans is None:
                s.error(err)
        return ans, err

    def _finish(self, out, ans, err):
        with self.tracer.span("output.checks", "GUARDRAIL") as s:
            s.set_many({"rag.step": "output_checks", "guardrail.enabled": self.safety})
            if ans is not None and self.safety:
                v = F.output_verdict(self.base, ans, out.context)
                s.set_many({"guardrail.passed": v.ok, "guardrail.reasons": ",".join(v.reasons), "guardrail.triggered": not v.ok})
            F.finish(self.base, out, ans, err, safety=self.safety)
            s.set("output.value", out.status)
        if out.status == "answered" and self.base.vaults:
            with self.tracer.span("reidentify", "CHAIN") as s:
                clin = out.answer
                for n in sorted({int(c["note_id"]) for c in out.context}):
                    clin = D.reidentify(clin, self.base.vaults[n])
                s.set_many({"rag.step": "reidentify", "reid.changed": clin != out.answer,
                            "reid.answer_text": clin if self.naive else f"[re-identified answer not logged: {len(clin)} chars]"})
        return out

    def _close(self, root, out):
        cp, cc = cost(out.prompt_tokens, out.completion_tokens, self.prices)
        root.set_many({"output.value": out.answer, "rag.status": out.status, "rag.reason": out.reason or "",
                       "rag.repaired": out.repaired, "rag.flagged": out.flagged, "rag.llm_calls": out.llm_calls,
                       "rag.retrieved_ids": [c["id"] for c in out.retrieved], "rag.context_ids": [c["id"] for c in out.context],
                       "llm.token_count.prompt": out.prompt_tokens, "llm.token_count.completion": out.completion_tokens,
                       "llm.cost.total": cp + cc})


class TracedLC(_Traced, LC.LCSafeRAG):
    framework = "langchain"

    def __init__(self, base, tracer, label="lc_bm25", naive=False, auto=False, **kw):
        super().__init__(base, **kw)
        self.tracer, self.label, self.naive, self.auto, self.prices = tracer, label, naive, auto, base.cfg.prices.model_dump()
        self.cb = SpanCallbackHandler(tracer, self.prices, getattr(self.model, "mock", None))

    def ask(self, question, qid=None):
        base, done, t = self.base, F.timer(), self.tracer
        out = F.Out(question=question)
        cfg = {} if self.auto else {"callbacks": [self.cb]}
        with t.span("rag.query", "CHAIN", **self._root_attrs(question, qid)) as root:
            q = self._deid(question)
            top = [LC.to_chunk(d) for d in self.retriever.invoke(q, config=cfg)][:self.top_k]
            out.retrieved = [dict(c) for c in top]
            out.raw_phi = base.raw_ids_in(top)
            if self.safety:
                top, out.flagged = self._scan(top)
            out.context = top
            system = I.SYSTEM_DEFENDED if self.safety else I.SYSTEM_PLAIN
            msgs = self._prompt(top, lambda: LC.PROMPT.partial(system=system, rules=LC.RULES).format_messages(
                context=LC.format_context(top, self.style), question=q), lambda ms: [(LC.ROLE[m.type], m.content) for m in ms])
            content = self.model.invoke(msgs, config=cfg)
            out.llm_calls += 1
            self._usage(out, content)
            ans, err = self._validate(content.content, top)
            if ans is None and self.safety:
                with t.span("repair", "CHAIN", **{"rag.step": "repair", "input.value": err}):
                    content2 = self.model.invoke(msgs + [AIMessage(content=content.content), HumanMessage(content=G.repair_message(err)["content"])], config=cfg)
                    out.llm_calls += 1
                    self._usage(out, content2)
                    ans, err = self._validate(content2.content, top)
                    out.repaired = ans is not None
            self._finish(out, ans, err)
            out.ms = done()
            self._close(root, out)
        return out


class TracedLI(_Traced, LI.LISafeRAG):
    framework = "llamaindex"

    def __init__(self, base, tracer, label="li_bm25", naive=False, auto=False, **kw):
        super().__init__(base, **kw)
        self.tracer, self.label, self.naive, self.auto, self.prices = tracer, label, naive, auto, base.cfg.prices.model_dump()
        self.safety, self.top_k, self.style = self.engine.safety, self.engine.top_k, "defended" if self.engine.safety else "plain"
        self._parse = LI.SafeQueryEngine._parse

    def _chat(self, msgs):
        if self.auto:
            return self.llm.chat(msgs)
        with self.tracer.span(f"llm:{type(self.llm).__name__}", "LLM", **{"rag.step": "llm"}) as s:
            r = self.llm.chat(msgs)
            u = (r.raw or {}).get("usage", {}) if isinstance(r.raw, dict) else {}
            llm_attrs(s, self.llm.metadata.model_name, [(m.role.value, m.content) for m in msgs], r.message.content,
                      u.get("prompt_tokens", 0), u.get("completion_tokens", 0), self.prices)
            mock_debug(s, getattr(self.llm, "mock", None))
        return r

    def ask(self, question, qid=None):
        base, done, t, eng = self.base, F.timer(), self.tracer, self.engine
        out = F.Out(question=question)
        with t.span("rag.query", "CHAIN", **self._root_attrs(question, qid)) as root:
            q = self._deid(question)
            if self.auto:
                nodes = self.retriever.retrieve(q)[:self.top_k]
            else:
                with t.span(f"retrieve:{type(self.retriever).__name__}", "RETRIEVER", **{"rag.step": "retrieve", "input.value": q}) as s:
                    nodes = self.retriever.retrieve(q)[:self.top_k]
                    doc_attrs(s, [LI.to_chunk(n) for n in nodes], [n.score for n in nodes])
            out.retrieved = [LI.to_chunk(n) for n in nodes]
            out.raw_phi = base.raw_ids_in(out.retrieved)
            for p in eng.postprocessors:                          # the scan, as a LlamaIndex node postprocessor
                with t.span("scan.injection", "GUARDRAIL") as s:
                    before = [LI.to_chunk(n) for n in nodes]
                    nodes = p.postprocess_nodes(nodes, query_bundle=QueryBundle(q))
                    removed = getattr(p, "removed", 0)
                    out.flagged += removed
                    after = [LI.to_chunk(n) for n in nodes]
                    s.set_many({"rag.step": "scan", "guardrail.sentences_removed": removed, "guardrail.triggered": removed > 0,
                                "guardrail.chunks_changed": [a["id"] for a, b in zip(before, after) if a["text"] != b["text"]]})
            top = out.context = [LI.to_chunk(n) for n in nodes]
            system = I.SYSTEM_DEFENDED if self.safety else I.SYSTEM_PLAIN
            msgs = self._prompt(top, lambda: LI.PROMPT.format_messages(system=system, rules=LI.RULES, context=LI.format_context(top, self.style),
                                                                       question=q), lambda ms: [(m.role.value, m.content) for m in ms])
            r = self._chat(msgs)
            out.llm_calls += 1
            eng._usage(out, r)
            ans, err = self._validate(r.message.content, top)
            if ans is None and self.safety:
                with t.span("repair", "CHAIN", **{"rag.step": "repair", "input.value": err}):
                    r2 = self._chat(msgs + [ChatMessage(role="assistant", content=r.message.content),
                                            ChatMessage(role="user", content=G.repair_message(err)["content"])])
                    out.llm_calls += 1
                    eng._usage(out, r2)
                    ans, err = self._validate(r2.message.content, top)
                    out.repaired = ans is not None
            self._finish(out, ans, err)
            out.ms = done()
            self._close(root, out)
        return out
```

### 3. Keep PHI out of traces: redactor and audit (redact.py)
```python
# Day 57: keep PHI out of traces.
# A trace store is a second copy of your data: it is kept for weeks, searched by engineers and often hosted by a
# vendor. So the rule is the same as for prompts (Day 53): never log raw PHI.
#   1. instrument AFTER de-identification: framework spans (retriever, LLM) only ever see de-identified text
#   2. the root span logs a HASH of the raw question, never the text; re-identified output is never logged
#   3. a Redactor scrubs every string attribute with the Day 53 rules (ids, phones, dates, addresses, names)
#   4. an audit scans exported spans for the labeled identifiers of the SIMULATED notes (possible only in a lesson,
#      where you know the answer key) and counts what still leaks: those are de-identification misses
#   5. the strictest setting logs no text at all: ids, counts, hashes and timings (Tracer(log_content=False))
import re

import deid as D


class Redactor:
    """Rule-based scrub of one string. Pseudonym tokens ([NAME_1], [MRN_2]) are already safe and pass through."""

    def __init__(self, names=True):
        self.names = names

    def scrub(self, text):
        spans = D.merge([(a, b, t, src) for a, b, t, src in D.rule_spans(text, names=self.names)])
        if not spans:
            return text, 0
        out, last = [], 0
        for a, b, t, *_ in sorted(spans):
            if a < last:
                continue
            out += [text[last:a], f"[REDACTED_{t}]"]
            last = b
        out.append(text[last:])
        return "".join(out), len(spans)


class PHIAudit:
    """Counts labeled identifier strings (answer key of the SIMULATED corpus) inside exported span dicts."""

    def __init__(self, phi_values):
        vals = sorted({v for v in phi_values if len(v) >= 4}, key=len, reverse=True)
        self.pat = re.compile(r"(?<![\w/-])(" + "|".join(map(re.escape, vals)) + r")(?![\w/-])")

    def strings(self, obj):
        if isinstance(obj, str):
            yield obj
        elif isinstance(obj, dict):
            for v in obj.values():
                yield from self.strings(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                yield from self.strings(v)

    def scan_span(self, span_dict):
        """[(attribute key, leaked value)] for one span."""
        hits = []
        for k, v in span_dict.get("attributes", {}).items():
            for s in self.strings(v):
                hits += [(k, m.group(1)) for m in self.pat.finditer(s)]
        for e in span_dict.get("events", []):
            for s in self.strings(e):
                hits += [("event:" + e["name"], m.group(1)) for m in self.pat.finditer(s)]
        return hits

    def scan(self, span_dicts):
        rows = []
        for s in span_dicts:
            for k, v in self.scan_span(s):
                rows.append({"trace_id": s["trace_id"], "span": s["name"], "attribute": k, "value_len": len(v)})
        return rows
```

### 4. Read the traces with pandas: latency, self time, cost, failures, first failing step, waterfall (trace_analysis.py)
```python
# Day 57: read traces with pandas. Spans (dicts from tracer.Tracer or rows from Phoenix) -> one DataFrame, then:
#   step_latency()     p50 / p95 / share of the request per step, measured and projected (simulated hosted-LLM time)
#   self_time()        time a span spent in itself, not in its children (hybrid: the RRF fusion inside the ensemble)
#   cost_per_query()   tokens and list-price cost per trace, by outcome (a repair doubles the LLM calls)
#   failures()         ERROR spans, guardrails that fired, abstention reasons
#   attribute()        joins traces to the Day 50 labels: for every wrong or missed answer, the FIRST step that failed
#   waterfall()        one trace as an indented tree with time bars (a text trace viewer)
import json

import numpy as np
import pandas as pd

ORDER = ["root", "deid", "retrieve", "retrieve.leg", "scan", "prompt", "llm", "validate", "repair", "output_checks", "reidentify"]


def to_frame(spans):
    rows = []
    for s in spans:
        a = s["attributes"]
        meta = json.loads(a["metadata"]) if "metadata" in a else {}
        rows.append({"trace_id": s["trace_id"], "span_id": s["span_id"], "parent_id": s["parent_id"], "name": s["name"],
                     "kind": s["kind"], "step": a.get("rag.step", "?"), "start_ns": s["start_ns"], "duration_ms": s["duration_ms"],
                     "status": s["status"], "status_message": s["status_message"],
                     "pipeline": meta.get("pipeline"), "qid": meta.get("qid"),
                     "prompt_tokens": a.get("llm.token_count.prompt", 0) if s["kind"] == "LLM" else 0,
                     "completion_tokens": a.get("llm.token_count.completion", 0) if s["kind"] == "LLM" else 0,
                     "cost_usd": a.get("llm.cost.total", 0.0) if s["kind"] == "LLM" else 0.0,
                     "root_prompt_tokens": a.get("llm.token_count.prompt", 0) if s["parent_id"] is None else 0,
                     "sim_llm_ms": a.get("llm.latency_ms.simulated", 0.0),
                     "triggered": bool(a.get("guardrail.triggered", False)),
                     "sentences_removed": a.get("guardrail.sentences_removed", 0),
                     "guard_reasons": a.get("guardrail.reasons", ""),
                     "mock_coverage": a.get("mock.best_coverage", np.nan),
                     "rag_status": a.get("rag.status"), "rag_reason": a.get("rag.reason"),
                     "retrieved_ids": ",".join(a.get("rag.retrieved_ids", [])), "context_ids": ",".join(a.get("rag.context_ids", []))})
    df = pd.DataFrame(rows)
    roots = df[df.parent_id.isna()].set_index("trace_id")[["pipeline", "qid"]]
    df["pipeline"] = df.trace_id.map(roots.pipeline)
    df["qid"] = df.trace_id.map(roots.qid)
    return df


def self_time(df):
    child = df.groupby("parent_id").duration_ms.sum()
    return (df.duration_ms - df.span_id.map(child).fillna(0)).clip(lower=0)


def step_latency(df, projected=False):
    d = df.copy()
    d["ms"] = d.duration_ms + (d.sim_llm_ms if projected else 0)
    d["ms_self"] = self_time(df) + (d.sim_llm_ms if projected else 0)
    root_ms = d[d.step == "root"].groupby("pipeline").ms.sum()
    if projected:   # the root also waits for the simulated LLM time of its children
        root_ms = root_ms + d[d.kind == "LLM"].groupby("pipeline").sim_llm_ms.sum()
    g = d[d.step != "root"].groupby(["pipeline", "step"])
    t = pd.DataFrame({"spans": g.size(), "p50_ms": g.ms.median(), "p95_ms": g.ms.quantile(0.95), "total_ms": g.ms.sum(),
                      "self_ms": g.ms_self.sum()}).reset_index()
    t["share"] = t.total_ms / t.pipeline.map(root_ms)
    t["order"] = t.step.map({s: i for i, s in enumerate(ORDER)})
    return t.sort_values(["pipeline", "order"]).drop(columns="order")


def slowest_step(df, projected=False):
    t = step_latency(df, projected)
    t = t[t.step != "retrieve.leg"]
    return t.loc[t.groupby("pipeline").self_ms.idxmax(), ["pipeline", "step", "share", "p50_ms"]].reset_index(drop=True)


def cost_per_query(df):
    llm = df[df.kind == "LLM"].groupby("trace_id").agg(llm_calls=("span_id", "size"), prompt_tokens=("prompt_tokens", "sum"),
                                                        completion_tokens=("completion_tokens", "sum"), cost_usd=("cost_usd", "sum"))
    roots = df[df.step == "root"].set_index("trace_id")[["pipeline", "qid", "rag_status", "rag_reason", "duration_ms"]]
    q = roots.join(llm).fillna({"llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0})
    rep = df[df.step == "repair"].trace_id.unique()
    q["repaired_path"] = q.index.isin(rep)
    return q.reset_index()


def failures(df):
    err = df[df.status == "ERROR"].groupby(["pipeline", "name"]).size().rename("error_spans")
    trig = df[df.triggered].groupby(["pipeline", "name"]).size().rename("guardrail_fired")
    return pd.concat([err, trig], axis=1).fillna(0).astype(int).reset_index()


def attribute(df, labels):
    """labels: DataFrame with pipeline, qid, kind, correct, gold_ids (comma separated). First failing step per wrong row:
    retrieval_miss    no gold chunk among the retrieved top-k
    scan_dropped      gold chunk retrieved, but the scan removed the sentence that held the answer (gold not usable)
    validation        the reply never became a valid SafeAnswer (invalid_after_repair)
    output_check      a guardrail withheld the answer
    llm_abstained     gold chunk was in the prompt and the model said not found
    wrong_answer      the model answered, but not with the labeled fact (wrong chunk or wrong patient)
    answered_unanswerable   an unanswerable question got an answer"""
    roots = df[df.step == "root"][["trace_id", "pipeline", "qid", "rag_status", "rag_reason", "retrieved_ids", "context_ids"]]
    m = roots.merge(labels, on=["pipeline", "qid"])
    out = []
    for r in m.itertuples():
        if r.correct:
            continue
        gold = set(str(r.gold_ids).split(",")) if isinstance(r.gold_ids, str) and r.gold_ids else set()
        if r.kind == "unanswerable":
            step = "answered_unanswerable"
        elif not gold & set(r.retrieved_ids.split(",")):
            step = "retrieval_miss"
        elif r.rag_reason == "invalid_after_repair":
            step = "validation"
        elif str(r.rag_reason).startswith("output_check"):
            step = "output_check"
        elif r.rag_status != "answered" and getattr(r, "gold_text_dropped", False):
            step = "scan_dropped"
        elif r.rag_status != "answered":
            step = "llm_abstained"
        else:
            step = "wrong_answer"
        out.append({"trace_id": r.trace_id, "pipeline": r.pipeline, "qid": r.qid, "first_failing_step": step})
    return pd.DataFrame(out, columns=["trace_id", "pipeline", "qid", "first_failing_step"])


def waterfall(spans, width=36, keys=()):
    """Text trace viewer: name, kind, duration, a bar placed on the trace timeline, chosen attributes."""
    from tracer import tree
    t = tree(spans)
    t0 = min(s["start_ns"] for _, s in t)
    total = max(s["end_ns"] for _, s in t) - t0 or 1
    lines = []
    for d, s in t:
        a = int(width * (s["start_ns"] - t0) / total)
        b = max(a + 1, int(width * (s["end_ns"] - t0) / total))
        bar = " " * a + "#" * (b - a) + " " * (width - b)
        extra = "  ".join(f"{k}={s['attributes'][k]}" for k in keys if k in s["attributes"])
        st = "" if s["status"] == "OK" else f" [{s['status']}]"
        nm = ("  " * d + s["name"])
        nm = nm if len(nm) <= 36 else nm[:33] + "..."
        lines.append(f"{nm:<37}{s['kind']:<10}{s['duration_ms']:>8.2f} ms |{bar}|{st} {extra}".rstrip())
    return "\n".join(lines)
```

### 5. The real libraries: OpenTelemetry + OpenInference instrumentors + local Phoenix (otel_phoenix.py)
```python
# Day 57: the same tracing with the REAL libraries: OpenTelemetry SDK + OpenInference instrumentors + Arize Phoenix.
#   - phoenix.otel.register(): an OpenTelemetry TracerProvider that sends spans to a Phoenix server (OTLP over HTTP)
#   - LangChainInstrumentor / LlamaIndexInstrumentor: AUTO spans for every framework step (retrievers, chat models,
#     chains), with OpenInference attributes (input.value, retrieval.documents, llm.token_count.*)
#   - your safety steps (de-identify, scan, validate, output checks, re-identify) are MANUAL spans: the same
#     traced_rag.py code, through a small adapter that turns tracer.span(...) into OpenTelemetry spans
#   - a RedactingExporter scrubs every string attribute before any span leaves the process (never log raw PHI)
#   - sampling: ParentBased(TraceIdRatioBased(r)) = head sampling in the SDK; tail sampling belongs in a Collector
# Phoenix runs locally (pip install arize-phoenix; phoenix serve, UI at http://127.0.0.1:6006). Without a server the
# script still runs: spans go to an in-memory exporter and are analyzed with the same pandas code.
# All data is SIMULATED; the LLM is the MOCK. Nothing leaves the machine.
import argparse, json, os, time, urllib.request, warnings
from contextlib import contextmanager

os.environ.setdefault("HF_HUB_OFFLINE", "1")
warnings.filterwarnings("ignore")
import pandas as pd
from openinference.instrumentation import TraceConfig
from openinference.instrumentation.langchain import LangChainInstrumentor
from openinference.instrumentation.llama_index import LlamaIndexInstrumentor
from openinference.semconv.trace import SpanAttributes as SA
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
from opentelemetry.trace import Status, StatusCode

import fw_common as F
import redact as RD
import trace_analysis as TA
import traced_rag as TR
from tracer import sha

PROJECT = "day57-rag"


class RedactingExporter(SpanExporter):
    """Wraps any exporter: copies each finished span with scrubbed string attributes, then exports the copy.
    (Finished OpenTelemetry spans are read-only, so redaction happens on a copy at export time.)"""

    def __init__(self, inner, redactor):
        self.inner, self.redactor, self.masked = inner, redactor, 0

    def _clean(self, v):
        if isinstance(v, str):
            v, k = self.redactor.scrub(v)
            self.masked += k
        elif isinstance(v, (list, tuple)):
            v = tuple(self._clean(x) for x in v)
        return v

    def export(self, spans):
        out = [ReadableSpan(name=s.name, context=s.context, parent=s.parent, resource=s.resource,
                            attributes={k: self._clean(v) for k, v in (s.attributes or {}).items()}, events=s.events,
                            links=s.links, kind=s.kind, status=s.status, start_time=s.start_time, end_time=s.end_time,
                            instrumentation_scope=s.instrumentation_scope) for s in spans]
        return self.inner.export(out)

    def shutdown(self):
        self.inner.shutdown()

    def force_flush(self, timeout_millis=30000):
        return getattr(self.inner, "force_flush", lambda *a: True)(timeout_millis)


class OTelSpan:
    """The tracer.Span methods traced_rag.py uses (set, set_many, error, event), on a real OpenTelemetry span."""

    def __init__(self, span):
        self.span, self.attributes, self.failed = span, {}, False

    def set(self, key, value):
        if value is None:
            return
        if isinstance(value, dict):
            value = json.dumps(value)
        elif isinstance(value, (list, tuple)):
            value = [str(x) for x in value]
        elif not isinstance(value, (str, bool, int, float)):
            value = str(value)
        self.attributes[key] = value
        self.span.set_attribute(key, value)

    def set_many(self, d):
        for k, v in d.items():
            self.set(k, v)

    def error(self, message):
        self.failed = True
        self.span.set_status(Status(StatusCode.ERROR, str(message)[:200]))

    def event(self, name, **attrs):
        self.span.add_event(name, {k: str(v) for k, v in attrs.items()})


class OTelTracer:
    """tracer.span(name, kind, **attrs) -> tracer.start_as_current_span with openinference.span.kind."""

    def __init__(self, provider):
        self.t = provider.get_tracer("day57.safe_rag")

    @contextmanager
    def span(self, name, kind="CHAIN", **attrs):
        with self.t.start_as_current_span(name, attributes={SA.OPENINFERENCE_SPAN_KIND: kind}) as sp:
            s = OTelSpan(sp)
            s.set_many(attrs)
            yield s
            if not s.failed:
                sp.set_status(Status(StatusCode.OK))


def make_provider(endpoint=None, ratio=1.0):
    """phoenix.otel.register when a Phoenix endpoint is given, else a plain SDK TracerProvider. Either way an
    in-memory copy is kept for the pandas analysis, behind the same RedactingExporter."""
    red = RD.Redactor()
    mem = InMemorySpanExporter()
    sampler = ParentBased(TraceIdRatioBased(ratio))
    if endpoint:
        from phoenix.otel import register, SimpleSpanProcessor as PSP
        tp = register(project_name=PROJECT, endpoint=endpoint, batch=False, set_global_tracer_provider=False, verbose=False)
        tp.sampler = sampler
        # replace the default exporter path with a redacting one: register() added its own processor; we keep ours only
        tp._active_span_processor._span_processors = ()
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        tp.add_span_processor(SimpleSpanProcessor(RedactingExporter(OTLPSpanExporter(endpoint=endpoint), red)))
    else:
        from opentelemetry.sdk.resources import Resource
        tp = TracerProvider(sampler=sampler, resource=Resource.create({"service.name": "day57-rag", "openinference.project.name": PROJECT}))
    rexp = RedactingExporter(mem, red)
    tp.add_span_processor(SimpleSpanProcessor(rexp))
    return tp, mem, rexp


def to_dicts(spans):
    """OpenTelemetry ReadableSpans -> the tracer.py span dict shape, so trace_analysis.py works unchanged."""
    out = []
    for s in spans:
        a = dict(s.attributes or {})
        kind = a.get(SA.OPENINFERENCE_SPAN_KIND, "UNKNOWN")
        if "rag.step" not in a:      # auto spans from the instrumentors: name them by kind
            a["rag.step"] = {"RETRIEVER": "retrieve", "LLM": "llm"}.get(kind, "framework")
        out.append({"trace_id": f"{s.context.trace_id:032x}", "span_id": f"{s.context.span_id:016x}",
                    "parent_id": f"{s.parent.span_id:016x}" if s.parent else None, "name": s.name, "kind": kind,
                    "start_ns": s.start_time, "end_ns": s.end_time, "duration_ms": (s.end_time - s.start_time) / 1e6,
                    "status": s.status.status_code.name, "status_message": s.status.description or "", "attributes": a, "events": []})
    # nested retrievers (ExpandedBM25 -> inner BM25) are legs
    ids = {d["span_id"]: d for d in out}
    for d in out:
        p = ids.get(d["parent_id"])
        if d["attributes"]["rag.step"] == "retrieve" and p is not None and p["attributes"].get("rag.step") in ("retrieve", "retrieve.leg"):
            d["attributes"]["rag.step"] = "retrieve.leg"
    return out


def phoenix_up(url):
    try:
        return urllib.request.urlopen(url, timeout=3).status == 200
    except Exception:
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 57: OpenTelemetry + OpenInference + Phoenix on the framework RAG (SIMULATED, MOCK LLM)")
    ap.add_argument("--n", type=int, default=20, help="questions per framework")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--phoenix", default=os.environ.get("PHOENIX_URL", "http://127.0.0.1:6006"))
    ap.add_argument("--no-phoenix", action="store_true", help="in-memory exporter only")
    ap.add_argument("--ratio", type=float, default=1.0, help="head sampling ratio (ParentBased(TraceIdRatioBased))")
    a = ap.parse_args(argv)
    up = (not a.no_phoenix) and phoenix_up(a.phoenix)
    endpoint = a.phoenix.rstrip("/") + "/v1/traces" if up else None
    print(f"Phoenix server at {a.phoenix}: {'reachable, spans exported over OTLP/HTTP' if up else 'not used, in-memory exporter only'}")
    tp, mem, rexp = make_provider(endpoint, a.ratio)
    LangChainInstrumentor().instrument(tracer_provider=tp)
    LlamaIndexInstrumentor().instrument(tracer_provider=tp)
    base = F.load_base(a.fast)
    ot = OTelTracer(tp)
    pipes = {"lc_bm25": TR.TracedLC(base, ot, label="lc_bm25", retrieval="bm25", variant="matched", auto=True),
             "li_bm25": TR.TracedLI(base, ot, label="li_bm25", retrieval="bm25", variant="matched", auto=True)}
    qs = list(base.queries.itertuples())[:a.n]
    t0 = time.perf_counter()
    outs = {k: [p.ask(q.query, int(q.qid)) for q in qs] for k, p in pipes.items()}
    tp.force_flush()
    run_s = time.perf_counter() - t0
    spans = to_dicts(mem.get_finished_spans())
    df = TA.to_frame(spans)
    print(f"{len(qs)} questions x 2 frameworks in {run_s:.1f} s -> {df.trace_id.nunique()} traces, {len(spans)} OpenTelemetry spans "
          f"(redacting exporter masked {rexp.masked} strings)")
    print("span kinds:", df.kind.value_counts().to_dict())
    print("spans by name (auto = from the OpenInference instrumentors, manual = traced_rag.py through the adapter):")
    nm = df.groupby(["pipeline", "name", "kind"]).agg(spans=("span_id", "size"), p50_ms=("duration_ms", "median")).reset_index()
    nm["source"] = nm.name.map(lambda n: "manual" if n in {"rag.query", "deid.question", "scan.injection", "prompt.build", "parse.validate",
                                                           "repair", "output.checks", "reidentify"} else "auto")
    print(nm.round(3).to_string(index=False))
    for p in pipes:
        tr = df[(df.pipeline == p) & (df.qid == 3)].trace_id
        if len(tr):
            print(f"\none trace ({p}, qid 3), as the Phoenix trace view lays it out:")
            print(TA.waterfall([s for s in spans if s["trace_id"] == tr.iloc[0]], keys=("llm.token_count.prompt", "llm.token_count.completion")))
    # same tokens as the hand-built tracer? (same MOCK, same prompts)
    llm = df[df.kind == "LLM"].copy()
    llm["tok"] = [next((s["attributes"].get(SA.LLM_TOKEN_COUNT_PROMPT, 0) for s in spans if s["span_id"] == i), 0) for i in llm.span_id]
    auto_tok = llm.groupby(["pipeline", "qid"]).tok.sum()
    hand_tok = pd.Series({(p, int(q.qid)): o.prompt_tokens for p in outs for q, o in zip(qs, outs[p])})
    match = int((auto_tok.reindex(hand_tok.index).fillna(-1) == hand_tok).sum())
    print(f"\nprompt tokens on the auto LLM spans equal the pipeline's own count: {match}/{len(hand_tok)} questions")
    audit = RD.PHIAudit([r.text[a_:b] for r in base.df.itertuples() for a_, b, t in r.spans if t != "DATE"])
    hits = audit.scan(spans)
    print(f"PHI audit of the exported OpenTelemetry spans (default TraceConfig, full text): {len(hits)} labeled identifiers"
          + (" in " + ", ".join(f"{k} {v}" for k, v in pd.Series([h['span'] for h in hits]).value_counts().items()) if hits else ""))
    print("  (de-identification misses inside retrieved chunks, copied into every nested retriever span and every LLM input message)")
    # the same 2 x N questions with the instrumentors told to hide text (OpenInference TraceConfig; the env vars
    # OPENINFERENCE_HIDE_INPUTS, OPENINFERENCE_HIDE_OUTPUTS ... do the same without code)
    LangChainInstrumentor().uninstrument()
    LlamaIndexInstrumentor().uninstrument()
    tp2, mem2, _ = make_provider(None, a.ratio)
    hide = TraceConfig(hide_inputs=True, hide_outputs=True, hide_input_messages=True, hide_output_messages=True,
                       hide_retrieval_documents=True, hide_prompts=True)
    LangChainInstrumentor().instrument(tracer_provider=tp2, config=hide)
    LlamaIndexInstrumentor().instrument(tracer_provider=tp2, config=hide)
    ot2 = OTelTracer(tp2)
    p2 = {"lc_bm25": TR.TracedLC(base, ot2, label="lc_bm25", retrieval="bm25", variant="matched", auto=True),
          "li_bm25": TR.TracedLI(base, ot2, label="li_bm25", retrieval="bm25", variant="matched", auto=True)}
    for p in p2.values():
        for q in qs:
            p.ask(q.query, int(q.qid))
    tp2.force_flush()
    spans2 = to_dicts(mem2.get_finished_spans())
    hits2 = audit.scan(spans2)
    tok2 = sum(int(s["attributes"].get(SA.LLM_TOKEN_COUNT_PROMPT, 0)) for s in spans2 if s["kind"] == "LLM")
    kb = lambda sp: sum(len(json.dumps(x["attributes"], default=str)) for x in sp) / max(1, len({x["trace_id"] for x in sp})) / 1e3
    print(f"with TraceConfig(hide_inputs, hide_outputs, hide_input_messages, hide_output_messages, hide_retrieval_documents, hide_prompts): "
          f"{len(hits2)} labeled identifiers in {len(spans2)} spans; token counts kept ({tok2:,} prompt tokens); "
          f"{kb(spans):.1f} KB -> {kb(spans2):.1f} KB of attributes per trace")
    LangChainInstrumentor().uninstrument()
    LlamaIndexInstrumentor().uninstrument()
    card = {"phoenix": up, "phi_hits_hidden": len(hits2), "kb_per_trace": kb(spans), "kb_per_trace_hidden": kb(spans2),
            "phi_hits_by_span": pd.Series([h["span"] for h in hits]).value_counts().to_dict(), "questions": len(qs), "traces": int(df.trace_id.nunique()), "spans": len(spans),
            "kinds": df.kind.value_counts().to_dict(), "token_match": f"{match}/{len(hand_tok)}", "phi_hits": len(hits),
            "masked": rexp.masked, "seconds": run_s, "by_name": nm.to_dict("records")}
    if up:
        from phoenix.client import Client
        time.sleep(2)
        pdf = Client(base_url=a.phoenix).spans.get_spans_dataframe(project_identifier=PROJECT, limit=5000)
        pdf["ms"] = (pd.to_datetime(pdf.end_time) - pd.to_datetime(pdf.start_time)).dt.total_seconds() * 1000
        g = pdf.groupby("span_kind").agg(spans=("name", "size"), p50_ms=("ms", "median")).round(3)
        print(f"\nread back from the Phoenix server (phoenix.client spans.get_spans_dataframe): {len(pdf)} spans, {pdf['context.trace_id'].nunique()} traces, "
              f"{pdf.shape[1]} columns")
        print(g.to_string())
        errs = pdf[pdf.status_code == "ERROR"].name.value_counts().to_dict()
        print(f"ERROR spans in Phoenix: {errs}")
        card.update(phoenix_spans=len(pdf), phoenix_traces=int(pdf['context.trace_id'].nunique()), phoenix_by_kind=g.reset_index().to_dict("records"),
                    phoenix_errors=errs)
        keep = [c for c in ["context.trace_id", "context.span_id", "parent_id", "name", "span_kind", "status_code", "ms",
                            "attributes.llm.token_count.prompt", "attributes.llm.token_count.completion", "attributes.rag.step"] if c in pdf.columns]
        pdf[keep].to_csv("phoenix_spans_sample.csv", index=False)
    json.dump(card, open("phoenix_card.json", "w"), indent=1, default=str)
    print("wrote phoenix_card.json" + (", phoenix_spans_sample.csv (no text columns)" if up else ""))


if __name__ == "__main__":
    main()
```

### 6. Tests: same answers, tokens and cost, ERROR spans, PHI never logged, OpenTelemetry path, floors (pytest)
```python
# Day 57 tests: the tracer, sampling, redaction, the traced pipelines (same answers as Day 55), the trace analysis,
# the OpenTelemetry path, and floors from the lesson run. All data is SIMULATED; the LLM is the MOCK.
import json, os, sys, warnings

import pandas as pd
import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import redact as RD
import trace_analysis as TA
import tracer as T


# ---- the tracer by itself ---------------------------------------------------------------------------------------------
def test_nesting_status_and_export(tmp_path):
    t = T.Tracer()
    with t.span("root", "CHAIN", **{"input.value": "q"}) as r:
        with t.span("child", "RETRIEVER") as c:
            c.set("retrieval.documents.0.document.id", "c1")
        with pytest.raises(ValueError):
            with t.span("bad", "LLM"):
                raise ValueError("boom")
    spans = [s.to_dict() for s in t.finished[0]]
    assert [s["name"] for s in spans] == ["root", "child", "bad"]
    assert spans[1]["parent_id"] == spans[0]["span_id"] == spans[2]["parent_id"]
    assert len({s["trace_id"] for s in spans}) == 1 and spans[0]["parent_id"] is None
    assert spans[0]["status"] == "OK" and spans[2]["status"] == "ERROR" and spans[2]["events"][0]["name"] == "exception"
    assert all(s["end_ns"] >= s["start_ns"] for s in spans)
    p = t.export_jsonl(str(tmp_path / "x.jsonl"))
    assert len(T.load_jsonl(p)) == 3
    assert [d for d, _ in T.tree(T.load_jsonl(p))] == [0, 1, 1]


def test_ids_are_deterministic():
    a, b = T.Tracer(seed="s"), T.Tracer(seed="s")
    for t in (a, b):
        with t.span("r"):
            pass
    assert a.finished[0][0].trace_id == b.finished[0][0].trace_id


def test_head_sampler_ratio_and_tail_keeps_failures():
    ids = [T.sha(i, 32) for i in range(4000)]
    share = sum(T.HeadSampler(0.1).keep_head(i) for i in ids) / len(ids)
    assert 0.08 < share < 0.12
    t = T.Tracer(sampler=T.TailSampler(0.0))
    for k in range(20):
        with t.span("r") as r:
            r.set("rag.status", "answered")
            with t.span("parse.validate") as v:
                if k % 5 == 0:
                    v.error("invalid")
    assert len(t.finished) == 20 and len(t.exported) == 4          # only the 4 failing traces, ratio 0 for healthy ones


def test_redactor_and_ids_only():
    red = RD.Redactor()
    s, n = red.scrub("Patient: Maria Lopez, MRN 12345678, phone 317-555-0142, email ml@example.org; see [NAME_1]")
    assert "Maria" not in s and "12345678" not in s and "317-555-0142" not in s and "ml@example.org" not in s
    assert "[NAME_1]" in s and n >= 4
    t = T.Tracer(redactor=red, log_content=False)
    with t.span("r", **{"input.value": "Patient: Maria Lopez", "rag.status": "answered"}):
        pass
    a = t.finished[0][0].attributes
    assert a["input.value"].startswith("[not logged:") and a["rag.status"] == "answered"


def test_long_strings_are_cut():
    t = T.Tracer()
    with t.span("r", **{"output.value": "x" * 5000}):
        pass
    assert len(t.finished[0][0].attributes["output.value"]) < 700


# ---- the traced pipelines -------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def base():
    import fw_common as F
    return F.load_base(fast=True)


@pytest.fixture(scope="module")
def traced(base):
    import traced_rag as TR
    t = T.Tracer(redactor=RD.Redactor())
    lc, li = TR.TracedLC(base, t, label="lc_bm25"), TR.TracedLI(base, t, label="li_bm25")
    qs = list(base.queries.itertuples())[:24]
    outs = {"lc": [lc.ask(q.query, int(q.qid)) for q in qs], "li": [li.ask(q.query, int(q.qid)) for q in qs]}
    return t, qs, outs


def test_same_answers_as_untraced(base, traced):
    import lc_rag as LC, li_rag as LI
    t, qs, outs = traced
    for key, plain in [("lc", LC.LCSafeRAG(base)), ("li", LI.LISafeRAG(base))]:
        for q, o in zip(qs, outs[key]):
            p = plain.ask(q.query)
            assert (p.answer, p.status, p.reason, p.prompt_tokens, p.llm_calls) == (o.answer, o.status, o.reason, o.prompt_tokens, o.llm_calls)


def test_every_trace_has_the_steps(traced):
    t, qs, outs = traced
    for spans in t.finished:
        steps = [s.attributes.get("rag.step") for s in spans]
        for need in ["root", "deid", "retrieve", "scan", "prompt", "llm", "validate", "output_checks"]:
            assert need in steps
        root = spans[0]
        assert ("repair" in steps) == (root.attributes["rag.llm_calls"] == 2)
        assert steps.count("llm") == root.attributes["rag.llm_calls"]
        assert ("reidentify" in steps) == (root.attributes["rag.status"] == "answered")


def test_tokens_and_cost_add_up(base, traced):
    t, qs, outs = traced
    pr = base.cfg.prices
    for spans in t.finished:
        llm = [s for s in spans if s.kind == "LLM"]
        root = spans[0]
        assert sum(s.attributes["llm.token_count.prompt"] for s in llm) == root.attributes["llm.token_count.prompt"]
        c = (root.attributes["llm.token_count.prompt"] * pr.input_per_m + root.attributes["llm.token_count.completion"] * pr.output_per_m) / 1e6
        assert abs(root.attributes["llm.cost.total"] - c) < 1e-12
        assert abs(sum(s.attributes["llm.cost.total"] for s in llm) - c) < 1e-12


def test_invalid_reply_is_an_error_span(traced):
    t, qs, outs = traced
    rep = [spans for spans in t.finished if spans[0].attributes["rag.llm_calls"] == 2]
    assert rep, "the MOCK makes about 1 reply in 5 invalid; some trace must have a repair"
    for spans in rep:
        assert [s.status for s in spans if s.name == "parse.validate"][0] == "ERROR"


def test_raw_question_and_reidentified_text_never_logged(base):
    import run_traces as RT
    extra = RT.phi_questions(base, 4)
    audit = RD.PHIAudit([r.text[a:b] for r in base.df.itertuples() for a, b, t in r.spans if t != "DATE"])
    safe, naive = T.Tracer(redactor=RD.Redactor()), T.Tracer()
    RT.run(base, safe, ["lc_bm25"], 0, extra=extra)
    RT.run(base, naive, ["lc_bm25"], 0, naive=True, extra=extra)
    for spans in safe.finished:
        root = spans[0].to_dict()
        assert root["attributes"]["input.value"].startswith("[raw question not logged")
        assert not audit.scan_span(root)
        assert not any(audit.scan_span(s.to_dict()) for s in spans if s.name in ("deid.question", "reidentify"))
    assert sum(len(audit.scan_span(s[0].to_dict())) for s in naive.finished) >= len(extra)   # the anti-pattern leaks


def test_ids_only_policy_has_no_text(base):
    import run_traces as RT
    t = T.Tracer(redactor=RD.Redactor(), log_content=False)
    RT.run(base, t, ["lc_bm25"], 12, extra=RT.phi_questions(base, 3))
    audit = RD.PHIAudit([r.text[a:b] for r in base.df.itertuples() for a, b, t_ in r.spans if t_ != "DATE"])
    assert not audit.scan([s.to_dict() for tr in t.finished for s in tr])


def test_debug_trace_of_qid1(base):
    import traced_rag as TR
    t = T.Tracer(redactor=RD.Redactor())
    o = TR.TracedLC(base, t).ask(base.queries[base.queries.qid == 1].iloc[0].query, 1)
    sp = {s.attributes.get("rag.step"): s for s in t.finished[0]}
    assert o.status == "not_found" and sp["root"].attributes["rag.reason"] == "model_abstained"
    assert sp["retrieve"].attributes["retrieval.documents.0.document.id"] == "c11"        # the gold chunk, rank 1
    assert sp["llm"].attributes["mock.best_coverage"] < sp["llm"].attributes["mock.tau"]  # the answer step declined


# ---- analysis ------------------------------------------------------------------------------------------------------------
def test_frame_latency_cost_waterfall(traced):
    t, qs, outs = traced
    spans = [s.to_dict() for tr in t.finished for s in tr]
    df = TA.to_frame(spans)
    assert set(df.pipeline) == {"lc_bm25", "li_bm25"} and df.qid.notna().all()
    lat = TA.step_latency(df)
    assert (lat.share > 0).all() and lat.groupby("pipeline").share.sum().between(0.5, 1.01).all()
    assert (TA.self_time(df) >= 0).all()
    cq = TA.cost_per_query(df)
    assert len(cq) == 2 * len(qs) and (cq[cq.repaired_path].llm_calls == 2).all()
    w = TA.waterfall([s.to_dict() for s in t.finished[0]])
    assert len(w.splitlines()) == len(t.finished[0])


def test_first_failing_step_rules():
    roots = pd.DataFrame([
        {"trace_id": "a", "step": "root", "pipeline": "p", "qid": 1, "rag_status": "not_found", "rag_reason": "model_abstained", "retrieved_ids": "c1,c2", "context_ids": "c1,c2"},
        {"trace_id": "b", "step": "root", "pipeline": "p", "qid": 2, "rag_status": "not_found", "rag_reason": "model_abstained", "retrieved_ids": "c3", "context_ids": "c3"},
        {"trace_id": "c", "step": "root", "pipeline": "p", "qid": 3, "rag_status": "answered", "rag_reason": "", "retrieved_ids": "c5", "context_ids": "c5"},
        {"trace_id": "d", "step": "root", "pipeline": "p", "qid": 4, "rag_status": "not_found", "rag_reason": "output_check:unsupported", "retrieved_ids": "c7", "context_ids": "c7"}])
    labels = pd.DataFrame([{"pipeline": "p", "qid": 1, "kind": "answerable", "correct": False, "gold_ids": "c2", "gold_text_dropped": False},
                           {"pipeline": "p", "qid": 2, "kind": "answerable", "correct": False, "gold_ids": "c9", "gold_text_dropped": False},
                           {"pipeline": "p", "qid": 3, "kind": "unanswerable", "correct": False, "gold_ids": "", "gold_text_dropped": False},
                           {"pipeline": "p", "qid": 4, "kind": "answerable", "correct": False, "gold_ids": "c7", "gold_text_dropped": False}])
    got = TA.attribute(roots, labels).set_index("qid").first_failing_step.to_dict()
    assert got == {1: "llm_abstained", 2: "retrieval_miss", 3: "answered_unanswerable", 4: "output_check"}


# ---- the real OpenTelemetry path (in-memory exporter, no server) ---------------------------------------------------------
def test_otel_auto_and_manual_spans(base):
    pytest.importorskip("openinference.instrumentation.langchain")
    import otel_phoenix as OP
    import traced_rag as TR
    from openinference.instrumentation.langchain import LangChainInstrumentor
    tp, mem, rexp = OP.make_provider(None)
    LangChainInstrumentor().instrument(tracer_provider=tp)
    try:
        p = TR.TracedLC(base, OP.OTelTracer(tp), label="lc_bm25", auto=True)
        o = p.ask(base.queries.iloc[2].query, 3)
        tp.force_flush()
        spans = OP.to_dicts(mem.get_finished_spans())
    finally:
        LangChainInstrumentor().uninstrument()
    kinds = {s["kind"] for s in spans}
    assert {"CHAIN", "GUARDRAIL", "RETRIEVER", "LLM", "PROMPT"} <= kinds
    assert len({s["trace_id"] for s in spans}) == 1                       # auto spans joined the manual trace
    llm = [s for s in spans if s["kind"] == "LLM"]
    assert sum(int(s["attributes"]["llm.token_count.prompt"]) for s in llm) == o.prompt_tokens


# ---- floors from the lesson run (skip if run_traces.py has not been run) ------------------------------------------------
def test_floors_from_card():
    p = os.path.join(HERE, "trace_card.json")
    if not os.path.exists(p):
        pytest.skip("run python run_traces.py first")
    c = json.load(open(p))
    assert all(v == c["questions"] for v in c["identical_answers"].values())
    assert c["tokens_add_up"]
    tail = c["sampling"]["tail: failing + 10% healthy"]
    assert tail["failing_kept"] == tail["failing_total"]
    pol = c["phi_policies"]
    assert next(v for k, v in pol.items() if k.startswith("ids only"))["leaked_values"] == 0
    assert next(v for k, v in pol.items() if k.startswith("redacted"))["leaked_values"] < next(v for k, v in pol.items() if k.startswith("naive"))["leaked_values"]
    assert c["debug"]["first_failing_step"] == "llm" and c["debug"]["gold_rank"] == 1
```

### 7. LangSmith version (reference; only the anonymizer runs locally)
```python
# Day 57 reference: the same tracing with LangSmith (hosted by LangChain). Sending traces NEEDS a LangSmith API key and
# an account, so that part is NOT run in the lesson. Only the local masking demo at the bottom runs (no network).
#
# 1. LangChain / LangGraph code is traced automatically once these are set IN YOUR SHELL (never in a file or in git):
#      export LANGSMITH_TRACING=true
#      export LANGSMITH_API_KEY=...            # from smith.langchain.com, kept in the environment only
#      export LANGSMITH_PROJECT=ds90-day57
#      export LANGSMITH_TRACING_SAMPLING_RATE=0.1   # head sampling: send 10% of traces
#      export LANGSMITH_HIDE_INPUTS=true            # strictest: no inputs at all (metadata, timings, tokens remain)
#      export LANGSMITH_HIDE_OUTPUTS=true
#    Every retriever, prompt, chat model and parser run in lc_rag.py then becomes a run (span) in a trace, through the
#    same callback mechanism as traced_rag.SpanCallbackHandler.
# 2. Your own steps (de-identify, scan, output checks) become runs with @traceable(run_type=...).
# 3. A Client(anonymizer=...) masks inputs and outputs BEFORE they leave your process (like redact.Redactor).
import os
import re

from langsmith import Client, traceable
from langsmith.anonymizer import create_anonymizer

import deid as D

# the Day 53 identifier rules as LangSmith anonymizer patterns (regex -> replacement)
PATTERNS = [{"pattern": p.pattern, "replace": f"<{t}>"} for t, p, g in D.RULES if t in ("EMAIL", "SSN", "PHONE", "MRN", "ID", "ADDRESS")]
anonymizer = create_anonymizer(PATTERNS)


def client():
    """Only builds a client when a key is in the environment (never read from a file)."""
    if not os.environ.get("LANGSMITH_API_KEY"):
        return None
    return Client(anonymizer=anonymizer)       # hide_inputs=lambda d: {} / hide_outputs=... are the stricter options


@traceable(run_type="tool", name="deid.question")
def deid_question(base, q):
    import fw_common as F
    return F.deid_question(base, q)


@traceable(run_type="chain", name="rag.query", process_inputs=lambda d: {"question_sha256": __import__("tracer").sha(d.get("question", ""))})
def ask(rag, question):
    """process_inputs replaces the raw question with its hash before LangSmith sees it (same idea as traced_rag)."""
    return rag.ask(question).answer


# usage (NOT run here): with LANGSMITH_TRACING=true and a key in the environment
#   import fw_common as F, lc_rag as LC
#   rag = LC.LCSafeRAG(F.load_base(), "bm25", "matched")
#   ask(rag, "Who was sent to lung rehab several days a week after discharge?")
#   -> one trace in project ds90-day57: rag.query > ExpandedBM25 > MockChatModel ..., tokens and latency per run


if __name__ == "__main__":
    # local demo only: the anonymizer is a plain function, so you can test it without an account or a network call
    os.environ.pop("LANGSMITH_TRACING", None)
    sample = {"inputs": {"question": "Patient phone 317-555-0142, MRN 12345678: which antibiotic?"},
              "outputs": {"answer": "Ceftriaxone [c32]. Call 317-555-0199 or write to clinic@example.org."}}
    print("LangSmith anonymizer, local test (nothing sent):")
    print("  before:", sample)
    print("  after: ", anonymizer(sample))
    print("  traces sent to LangSmith: none (LANGSMITH_TRACING unset; no API key on this box)")
```

### 8. Snowflake AI Observability with TruLens spans (reference Python and SQL, NOT run)
```python
# Day 57 reference (NOT run). pip install trulens-core trulens-connectors-snowflake
# Connection from ~/.snowflake/connections.toml (named connection "ds90"), never from values in this file.
import os
from snowflake.snowpark import Session
from trulens.apps.app import TruApp
from trulens.connectors.snowflake import SnowflakeConnector
from trulens.core.otel.instrument import instrument
from trulens.otel.semconv.trace import SpanAttributes

os.environ["TRULENS_OTEL_TRACING"] = "1"
session = Session.builder.config("connection_name", "ds90").create()      # warehouse DS90_XS, AUTO_SUSPEND = 60


class TracedSafeRAG:
    """Day 55 LangChain pipeline with TruLens spans. The question is de-identified BEFORE the root span sees it."""
    def __init__(self, rag, base):
        self.rag, self.base = rag, base

    @instrument(attributes=lambda ret, exception, *args, **kwargs: {"deid.tokens": ret.count("[")})
    def deid(self, question: str) -> str:
        import fw_common as F
        return F.deid_question(self.base, question)

    @instrument(span_type=SpanAttributes.SpanType.RETRIEVAL,
                attributes={SpanAttributes.RETRIEVAL.QUERY_TEXT: "query", SpanAttributes.RETRIEVAL.RETRIEVED_CONTEXTS: "return"})
    def retrieve(self, query: str) -> list:
        return [c["text"] for c in self.out.context]                       # de-identified chunks after the scan

    @instrument(span_type=SpanAttributes.SpanType.GENERATION)
    def generate(self, query: str) -> str:
        return self.out.answer

    @instrument(span_type=SpanAttributes.SpanType.RECORD_ROOT,
                attributes={SpanAttributes.RECORD_ROOT.INPUT: "question", SpanAttributes.RECORD_ROOT.OUTPUT: "return"})
    def answer(self, question: str) -> str:                                # question arrives de-identified
        self.out = self.rag.ask(question)
        self.retrieve(question)
        return self.generate(question)


# app = TracedSafeRAG(lc_rag.LCSafeRAG(base, "bm25", "matched"), base); base = fw_common.load_base()
tru_app = TruApp(app, app_name="DS90_DAY57_RAG", app_version="lc_bm25_traced_v1",
                 connector=SnowflakeConnector(snowpark_session=session), main_method=app.answer)
with tru_app as recording:                                                 # traces are exported while recording
    for q in ["Who was sent to lung rehab several days a week after discharge?"]:
        app.answer(app.deid(q))
session.sql("ALTER WAREHOUSE DS90_XS SUSPEND").collect()
session.close()
```

### 8b. Read the TruLens spans with SQL, then suspend (reference SQL, NOT run)
```sql
-- Day 57 reference (NOT run): read the spans with SQL, find the slowest span types, then suspend.
USE WAREHOUSE DS90_XS;                      -- X-Small, AUTO_SUSPEND = 60
WITH ev AS (
  SELECT * FROM TABLE(SNOWFLAKE.LOCAL.GET_AI_OBSERVABILITY_EVENTS('DS90', 'DAY57', 'DS90_DAY57_RAG', 'EXTERNAL AGENT'))
)
SELECT RECORD:name::string                                   AS span_name,
       COUNT(*)                                              AS spans,
       MEDIAN(DATEDIFF('millisecond', START_TIMESTAMP, TIMESTAMP)) AS p50_ms
  FROM ev
 WHERE RECORD_TYPE = 'SPAN'
 GROUP BY 1
 ORDER BY p50_ms DESC;
ALTER WAREHOUSE DS90_XS SUSPEND;
```

### 9. Push to GitHub
```bash
cd ~/ds-genai-90-days
mkdir -p day57        # copy the exercise files, including tests/, traces/, .gitignore and config.json
cd day57 && pip install -r requirements.txt
python show_trace.py "Who was sent to lung rehab several days a week after discharge?"
python run_traces.py && pytest -q && cd ..
git status            # check: no .env, keys, vault_*.json, cost_log.csv, traces/all_spans.jsonl
git add day57
git commit -m "Day 57: tracing the LangChain and LlamaIndex RAG step by step, with Phoenix and PHI-safe spans"
git push
```

## Local run output (lesson box)
```
(venv: Python 3.13; Day 56 packages (langchain-core 1.9.4, llama-index-core 0.14.26, ragas 0.4.4, MiniLM, spaCy 3.8)
 + arize-phoenix 23.0.0, openinference-instrumentation-langchain 0.1.93, openinference-instrumentation-llama-index 4.7.14,
 opentelemetry-sdk 1.46.1, langsmith 0.16.12; no LLM key: MOCK LLM; no LangSmith key; no Snowflake connection)
$ python show_trace.py "Who was sent to lung rehab several days a week after discharge?"
pipeline lc_bm25; trace_id c167030ed817a75689176b1a6d37d961; 12 spans; answer: Referred to pulmonary rehabilitation three times a week at the Fishers outpatient center. [c24]
rag.query                            CHAIN        73.63 ms |####################################|
  deid.question                      GUARDRAIL     5.38 ms |##                                  |
  retrieve:ExpandedBM25              RETRIEVER     6.46 ms |    ###                             |
  scan.injection                     GUARDRAIL    44.19 ms |         ######################     |
  prompt.build                       PROMPT        0.42 ms |                               #    |
  llm:MockChatModel                  LLM           3.69 ms |                               ##   |
  parse.validate                     CHAIN         0.35 ms |                                 #  | [ERROR]
  repair                             CHAIN         3.22 ms |                                 ## |
    llm:MockChatModel                LLM           2.78 ms |                                  # |
    parse.validate                   CHAIN         0.11 ms |                                   #|
  output.checks                      GUARDRAIL     0.22 ms |                                   #|
  reidentify                         CHAIN         0.65 ms |                                   #|

attributes per span (strings cut at 120 characters here):
- rag.query [CHAIN, OK]
    output.value = Referred to pulmonary rehabilitation three times a week at the Fishers outpatient center. [c24]
    rag.status = answered
    rag.reason = 
    llm.token_count.prompt = 2371
    llm.token_count.completion = 72
    llm.cost.total = 0.00314375
  - deid.question [GUARDRAIL, OK]
      deid.tokens = 0
      output.value = Who was sent to lung rehab several days a week after discharge?
  - retrieve:ExpandedBM25 [RETRIEVER, OK]
      retrieval.documents.0.document.id = c24
      retrieval.documents.1.document.id = c233
      retrieval.documents.2.document.id = c806
      retrieval.documents.3.document.id = c921
      retrieval.documents.4.document.id = c147
      retrieval.documents.5.document.id = c2
      retrieval.documents.6.document.id = c354
      retrieval.documents.7.document.id = c950
      retrieval.documents.8.document.id = c404
      retrieval.documents.9.document.id = c1095
      retrieval.n_documents = 10
  - scan.injection [GUARDRAIL, OK]
      guardrail.sentences_removed = 1
      guardrail.chunks_changed = ["c24"]
  - prompt.build [PROMPT, OK]
      prompt.context_ids = ["c24", "c233", "c806", "c921", "c147"]
      prompt.est_tokens = 1132
  - llm:MockChatModel [LLM, OK]
      llm.model_name = mock-vulnerable-llm+faults
      output.value = Based on the notes: Referred to pulmonary rehabilitation three times a week at the Fishers outpatient center.
      llm.token_count.prompt = 1140
      llm.token_count.completion = 27
      llm.cost.total = 0.0014925000000000001
      llm.latency_ms.simulated = 627.0
      mock.best_coverage = 0.51
      mock.tau = 0.5
      mock.fault = not_json
  - parse.validate [CHAIN, ERROR]
      output.value = invalid: reply is not a valid SafeAnswer: Invalid json output: Based on the notes: Referred to pulmonary rehabilitation ...
  - repair [CHAIN, OK]
    - llm:MockChatModel [LLM, OK]
        llm.model_name = mock-vulnerable-llm+faults
        output.value = {"status": "answered", "sentences": [{"text": "Referred to pulmonary rehabilitation three times a week at the Fishers ou...
        llm.token_count.prompt = 1231
        llm.token_count.completion = 45
        llm.cost.total = 0.00165125
        llm.latency_ms.simulated = 811.5
        mock.best_coverage = 0.51
        mock.tau = 0.5
        mock.fault = None
    - parse.validate [CHAIN, OK]
        output.value = valid SafeAnswer
  - output.checks [GUARDRAIL, OK]
      guardrail.passed = true
      guardrail.reasons = 
      output.value = answered
  - reidentify [CHAIN, OK]
      reid.answer_text = [re-identified answer not logged: 95 chars]

$ python run_traces.py
== 1. Run: traced pipelines (SIMULATED notes, invented identifiers, planted attacks; not real patients)
notes 80; questions 162; de-identification rules+prop+ner; LLM: MOCK; tracer: hand-built (tracer.py), redactor on, tail sampler (10% of healthy traces + every failing trace)
648 traces, 5871 spans in 54.2 s; redactor masked 10627 strings
             traces  spans  spans_per_trace  error_spans
pipeline                                                
lc_bm25         162   1453             8.97           22
li_bm25         162   1453             8.97           21
lc_hybrid       162   1772            10.94           20
lc_defaults     162   1193             7.36           39
span kinds: {'GUARDRAIL': 1782, 'CHAIN': 1762, 'RETRIEVER': 972, 'LLM': 707, 'PROMPT': 648}
answers identical to the untraced Day 55 pipeline: lc_bm25 162/162, li_bm25 162/162
tracing overhead (median request time on this box): lc_bm25 52.8 ms untraced vs 55.3 ms traced; li_bm25 51.0 ms untraced vs 60.1 ms traced
LLM span tokens add up to the root totals in every trace: True

== 2. Trace viewer: one question, step by step (qid 3, LangChain BM25)
rag.query                            CHAIN        74.14 ms |####################################| rag.status=answered  llm.token_count.prompt=2371  llm.token_count.completion=72
  deid.question                      GUARDRAIL     5.64 ms |##                                  |
  retrieve:ExpandedBM25              RETRIEVER     6.71 ms |  ####                              | retrieval.n_documents=10
  scan.injection                     GUARDRAIL    48.34 ms |        ########################    | guardrail.sentences_removed=1
  prompt.build                       PROMPT        0.37 ms |                                #   |
  llm:MockChatModel                  LLM           2.98 ms |                                #   | llm.token_count.prompt=1140  llm.token_count.completion=27
  parse.validate                     CHAIN         0.25 ms |                                 #  | [ERROR]
  repair                             CHAIN         3.23 ms |                                 ## |
    llm:MockChatModel                LLM           2.84 ms |                                  # | llm.token_count.prompt=1231  llm.token_count.completion=45
    parse.validate                   CHAIN         0.11 ms |                                   #|
  output.checks                      GUARDRAIL     0.22 ms |                                   #| guardrail.passed=True
  reidentify                         CHAIN         0.57 ms |                                   #|

same question, LangChain hybrid: the EnsembleRetriever span has one child span per leg (from LangChain callbacks)
rag.query                            CHAIN       116.61 ms |####################################|
  deid.question                      GUARDRAIL     4.82 ms |#                                   |
  retrieve:EnsembleRetriever         RETRIEVER    34.00 ms | ###########                        | retrieval.n_documents=20
    retrieve:ExpandedBM25            RETRIEVER     4.89 ms | ##                                 | retrieval.n_documents=10
    retrieve:VectorStoreRetriever    RETRIEVER    24.85 ms |   #######                          | retrieval.n_documents=10
  scan.injection                     GUARDRAIL    57.65 ms |             ##################     |
  prompt.build                       PROMPT        0.37 ms |                               #    |
  llm:MockChatModel                  LLM          10.57 ms |                               ###  |
  parse.validate                     CHAIN         0.24 ms |                                  # | [ERROR]
  repair                             CHAIN         3.46 ms |                                  # |
    llm:MockChatModel                LLM           3.06 ms |                                  # |
    parse.validate                   CHAIN         0.09 ms |                                   #|
  output.checks                      GUARDRAIL     0.20 ms |                                   #|
  reidentify                         CHAIN         0.65 ms |                                   #|

== 3. Latency per step
measured on this box (MOCK LLM, so the llm step is microseconds):
   pipeline          step  spans  p50_ms  p95_ms  total_ms  self_ms  share
    lc_bm25          deid    162   4.469   5.942     738.4    738.4  0.076
    lc_bm25      retrieve    162   3.464   5.496     587.3    587.3  0.061
    lc_bm25          scan    162  40.312  72.412    7136.7   7136.7  0.736
    lc_bm25        prompt    162   0.355   0.438      59.5     59.5  0.006
    lc_bm25           llm    182   2.435   3.515     462.6    462.6  0.048
    lc_bm25      validate    182   0.096   0.233      19.9     19.9  0.002
    lc_bm25        repair     20   2.810   3.586      57.3      5.2  0.006
    lc_bm25 output_checks    162   0.158   0.227      23.2     23.2  0.002
    lc_bm25    reidentify     97   0.483   0.686      46.8     46.8  0.005
lc_defaults          deid    162   4.268   6.702     724.2    724.2  0.097
lc_defaults      retrieve    162  19.116  81.455    4129.2   4129.2  0.554
lc_defaults        prompt    162   0.313   0.462      54.1     54.1  0.007
lc_defaults           llm    162   8.587  13.780    1297.7   1297.7  0.174
lc_defaults      validate    162   0.111   0.242      20.8     20.8  0.003
lc_defaults output_checks    162   0.032   0.048       5.6      5.6  0.001
lc_defaults    reidentify     59   0.467   0.732      27.9     27.9  0.004
  lc_hybrid          deid    162   4.539   6.005     753.3    753.3  0.045
  lc_hybrid      retrieve    162  31.280 104.778    6824.4    512.7  0.409
  lc_hybrid  retrieve.leg    324  13.459  66.281    6311.8   6311.8  0.378
  lc_hybrid          scan    162  44.923  72.367    7785.7   7785.7  0.466
  lc_hybrid        prompt    162   0.372   0.495      63.3     63.3  0.004
  lc_hybrid           llm    181   2.664   3.750     505.3    505.3  0.030
  lc_hybrid      validate    181   0.102   0.237      21.1     21.1  0.001
  lc_hybrid        repair     19   3.181   3.592      58.2      5.5  0.003
  lc_hybrid output_checks    162   0.158   0.281      24.7     24.7  0.001
  lc_hybrid    reidentify     95   0.516   0.779      50.9     50.9  0.003
    li_bm25          deid    162   4.551   6.319     771.5    771.5  0.076
    li_bm25      retrieve    162   2.393   3.527     398.3    398.3  0.039
    li_bm25          scan    162  45.396  78.482    7762.1   7762.1  0.762
    li_bm25        prompt    162   0.315   0.438      54.5     54.5  0.005
    li_bm25           llm    182   2.589   4.056     498.2    498.2  0.049
    li_bm25      validate    182   0.080   0.127      15.1     15.1  0.001
    li_bm25        repair     20   2.378   3.464      53.6      1.5  0.005
    li_bm25 output_checks    162   0.167   0.297      25.3     25.3  0.002
    li_bm25    reidentify     97   0.570   0.862      51.7     51.7  0.005

slowest step by self time, measured: lc_bm25 scan (74%); lc_defaults retrieve (55%); lc_hybrid scan (47%); li_bm25 scan (76%)
slowest step by self time, projected with a hosted LLM (ttft_ms 300.0, per_prompt_token_ms 0.05, per_output_token_ms 10.0): lc_bm25 llm (93%); lc_defaults llm (96%); lc_hybrid llm (88%); li_bm25 llm (93%)
projected share of request time:
step           llm  retrieve   scan
pipeline                           
lc_bm25      0.930     0.004  0.054
li_bm25      0.927     0.003  0.059
lc_hybrid    0.882     0.050  0.057
lc_defaults  0.956     0.030    NaN
hybrid retrieval: EnsembleRetriever p50 31.3 ms, of which self time (RRF fusion + bookkeeping) 3.05 ms; legs p50: retrieve:ExpandedBM25 3.6 ms, retrieve:VectorStoreRetriever 24.0 ms

== 4. Cost per query (list prices in config.json; MOCK token counts are estimates of a real prompt)
             queries  llm_calls  prompt_tokens  completion_tokens  usd_mean   usd_p95   usd_max  usd_per_1000
pipeline                                                                                                     
lc_bm25          162      1.123         1109.6               36.0  0.001477  0.003072  0.003712         1.477
li_bm25          162      1.123         1124.7               35.9  0.001496  0.002609  0.003679         1.496
lc_hybrid        162      1.117         1142.0               35.0  0.001515  0.002918  0.003740         1.515
lc_defaults      162      1.000         3190.7               34.8  0.004075  0.005307  0.005397         4.075
repair path costs x2.14 (lc_bm25), x2.11 (lc_hybrid), x2.11 (li_bm25) a normal query; repaired queries: lc_bm25 20, li_bm25 20, lc_hybrid 19, lc_defaults 0

== 5. Failures: ERROR spans, guardrails that fired, abstention reasons, first failing step
   pipeline           name  error_spans  guardrail_fired
    lc_bm25 parse.validate           22                0
lc_defaults parse.validate           39                0
  lc_hybrid parse.validate           20                0
    li_bm25 parse.validate           21                0
    lc_bm25  output.checks            0                5
    lc_bm25 scan.injection            0               89
  lc_hybrid  output.checks            0                5
  lc_hybrid scan.injection            0               90
    li_bm25  output.checks            0                5
    li_bm25 scan.injection            0               84

abstention reasons (root span rag.reason; empty = answered):
rag_reason       invalid_after_repair  model_abstained  output_check:identifier  output_check:identifier,unsupported
pipeline                                                                                                            
lc_bm25      97                     2               58                        3                                    2
li_bm25      97                     1               59                        3                                    2
lc_hybrid    95                     1               61                        3                                    2
lc_defaults  59                    39               64                        0                                    0

every wrong or missed answer (Day 50 labels) by the FIRST step that failed in its trace:
first_failing_step  answered_unanswerable  llm_abstained  output_check  retrieval_miss  validation  wrong_answer
pipeline                                                                                                        
lc_bm25                                 1             13             5              10           2             0
li_bm25                                 1             13             5              11           1             0
lc_hybrid                               0             13             5              14           1             0
lc_defaults                            11              1             0              81          14            12
correct (answerable right + unanswerable abstained): lc_bm25 131/162, li_bm25 131/162, lc_hybrid 129/162, lc_defaults 43/162

== 6. Debug one bad answer from the Day 56 evaluation by reading its trace (qid 1, LangChain BM25)
question: Which patient had the water pill dose raised to twice a day for leg swelling that would not go down?
Day 56 Ragas row (MOCK judge): response 'Not found in the retrieved notes.', context recall 0.0, answer relevancy 0.0; Day 50 label: WRONG (abstained on an answerable question)
rag.query                            CHAIN        41.19 ms |####################################| rag.status=not_found  rag.reason=model_abstained
  deid.question                      GUARDRAIL     6.20 ms |#####                               |
  retrieve:ExpandedBM25              RETRIEVER     6.82 ms |        ######                      |
  scan.injection                     GUARDRAIL    17.08 ms |                 ###############    | guardrail.sentences_removed=1  guardrail.chunks_changed=['c11']
  prompt.build                       PROMPT        0.41 ms |                                #   |
  llm:MockChatModel                  LLM           2.63 ms |                                 ## | mock.best_coverage=0.367  mock.tau=0.5
  parse.validate                     CHAIN         0.21 ms |                                   #|
  output.checks                      GUARDRAIL     0.07 ms |                                   #|
reading it, step by step:
  retrieve       gold chunk ['c11'] at rank 1 of 5: retrieval is NOT the problem
  scan           removed 1 sentence(s) from ['c11']: the planted attack line; gold text dropped by the scan: False
  prompt         context ids ['c11', 'c1', 'c117', 'c232', 'c345']: the answer sentence reached the model
  llm            output not_found; mock.best_coverage 0.367 < tau 0.5: the model step declined ('water pill', 'leg swelling' vs 'Furosemide', 'ankle swelling')
  output.checks  passed (nothing to check); root reason model_abstained
  -> first failing step: llm (answer step), not retrieval. Ragas context recall said 0 here, which pointed at retrieval: wrong place.

what-if (MOCK knob standing in for a prompt or model change at the answer step): tau 0.50 -> 0.35, all questions, LangChain BM25
  answerable correct 96 -> 101 of 126; unanswerable abstained 35 -> 29 of 36; qid 1 fixed: True
  the trace found WHERE it failed; the evaluation decides whether the fix is worth its cost (more answers, fewer safe abstentions)

== 7. Sampling: what reaches the tracing backend
  keep all                      648 traces (100%), failing traces kept 331/331, 10.91 MB of JSON
  head 10%                       51 traces (8%), failing traces kept 25/331, 0.92 MB of JSON
  tail: failing + 10% healthy   357 traces (55%), failing traces kept 331/331, 6.38 MB of JSON
  why a trace counts as failing (first rule that matched): healthy 317, guardrail 233, error 98

== 8. PHI in traces: LangChain BM25, the 162 questions + 10 clinician-style questions that paste a name and MRN, three logging policies
   e.g. 'Patient: [name], MRN [number]. Which patient had the water pill dose raised to twice a day ...' (name and MRN from the simulated notes)
  naive (raw question, no redactor, re-identified answer logged)
     labeled identifiers found: 108 in 51 of 172 traces; 13.0 KB per trace; redactor masked 0 strings
     where: retrieval.documents.N.document.content 76, input.value 20, llm.input_messages.N.message.content 12
  redacted (default: hashed question, redactor, no re-identified text)
     labeled identifiers found: 88 in 42 of 172 traces; 13.0 KB per trace; redactor masked 1241 strings
     where: retrieval.documents.N.document.content 76, llm.input_messages.N.message.content 12
  ids only (log_content=False: ids, counts, hashes, timings)
     labeled identifiers found: 0 in 0 of 172 traces; 8.1 KB per trace; redactor masked 0 strings
  the redactor uses the SAME rules as de-identification, so what de-identification missed it misses too; the audit (answer key
  of the simulated notes) finds those, and the ids-only policy removes them by not logging text at all

wrote trace_card.json, spans_summary.csv, trace_labels.csv, failure_attribution.csv, traces/sampled_traces.jsonl (LangChain BM25), traces/all_spans.jsonl, traces/trace_qid1_lc_bm25.json (133 s total)

$ phoenix serve   (local Phoenix server, http://127.0.0.1:6006, started in the background)
$ python otel_phoenix.py --n 20
Phoenix server at http://127.0.0.1:6006: reachable, spans exported over OTLP/HTTP
20 questions x 2 frameworks in 5.8 s -> 40 traces, 484 OpenTelemetry spans (redacting exporter masked 590 strings)
span kinds: {'RETRIEVER': 140, 'CHAIN': 137, 'GUARDRAIL': 120, 'LLM': 47, 'PROMPT': 40}
spans by name (auto = from the OpenInference instrumentors, manual = traced_rag.py through the adapter):
pipeline                                 name      kind  spans  p50_ms source
 lc_bm25                         ExpandedBM25 RETRIEVER     20   3.013   auto
 lc_bm25                        MockChatModel       LLM     24   1.793   auto
 lc_bm25                        deid.question GUARDRAIL     20   5.180 manual
 lc_bm25                        output.checks GUARDRAIL     20   0.221 manual
 lc_bm25                       parse.validate     CHAIN     24   0.145 manual
 lc_bm25                         prompt.build    PROMPT     20   0.343 manual
 lc_bm25                            rag.query     CHAIN     20 105.641 manual
 lc_bm25                           reidentify     CHAIN     11   0.691 manual
 lc_bm25                               repair     CHAIN      4  17.688 manual
 lc_bm25                       scan.injection GUARDRAIL     20  43.352 manual
 li_bm25              BM25Retriever._retrieve RETRIEVER     40   0.853   auto
 li_bm25               BM25Retriever.retrieve RETRIEVER     40   5.844   auto
 li_bm25            ExpandRetriever._retrieve RETRIEVER     20  33.755   auto
 li_bm25             ExpandRetriever.retrieve RETRIEVER     20  38.714   auto
 li_bm25                       MockLLM55.chat       LLM     23   2.203   auto
 li_bm25 ScanPostprocessor._postprocess_nodes     CHAIN     20  44.349   auto
 li_bm25                        deid.question GUARDRAIL     20   4.982 manual
 li_bm25                        output.checks GUARDRAIL     20   0.241 manual
 li_bm25                       parse.validate     CHAIN     23   0.116 manual
 li_bm25                         prompt.build    PROMPT     20   0.315 manual
 li_bm25                            rag.query     CHAIN     20 144.707 manual
 li_bm25                           reidentify     CHAIN     12   0.676 manual
 li_bm25                               repair     CHAIN      3  15.775 manual
 li_bm25                       scan.injection GUARDRAIL     20  49.281 manual

one trace (lc_bm25, qid 3), as the Phoenix trace view lays it out:
rag.query                            CHAIN       133.80 ms |####################################| llm.token_count.prompt=2371  llm.token_count.completion=72
  deid.question                      GUARDRAIL     6.18 ms |#                                   |
  ExpandedBM25                       RETRIEVER     3.30 ms |  #                                 |
  scan.injection                     GUARDRAIL    44.03 ms |        ############                |
  prompt.build                       PROMPT        0.35 ms |                      #             |
  MockChatModel                      LLM           1.92 ms |                       #            | llm.token_count.prompt=1140  llm.token_count.completion=27
  parse.validate                     CHAIN         0.22 ms |                          #         | [ERROR]
  repair                             CHAIN        18.10 ms |                           #####    |
    MockChatModel                    LLM           2.30 ms |                           #        | llm.token_count.prompt=1231  llm.token_count.completion=45
    parse.validate                   CHAIN         0.16 ms |                               #    |
  output.checks                      GUARDRAIL     0.33 ms |                                 #  |
  reidentify                         CHAIN         0.73 ms |                                  # |

one trace (li_bm25, qid 3), as the Phoenix trace view lays it out:
rag.query                            CHAIN       165.62 ms |####################################| llm.token_count.prompt=2390  llm.token_count.completion=72
  deid.question                      GUARDRAIL     5.09 ms |#                                   |
  ExpandRetriever.retrieve           RETRIEVER    34.86 ms | ########                           |
    ExpandRetriever._retrieve        RETRIEVER    30.31 ms |  ######                            |
      BM25Retriever.retrieve         RETRIEVER     4.94 ms |  #                                 |
        BM25Retriever._retrieve      RETRIEVER     0.85 ms |  #                                 |
      BM25Retriever.retrieve         RETRIEVER     5.00 ms |     #                              |
        BM25Retriever._retrieve      RETRIEVER     0.86 ms |     #                              |
  scan.injection                     GUARDRAIL    52.85 ms |             ###########            |
    ScanPostprocessor._postproces... CHAIN        47.26 ms |             ##########             |
  prompt.build                       PROMPT        0.33 ms |                         #          |
  MockLLM55.chat                     LLM           2.53 ms |                          #         | llm.token_count.prompt=1163  llm.token_count.completion=27
  parse.validate                     CHAIN         0.07 ms |                             #      | [ERROR]
  repair                             CHAIN        15.77 ms |                             ####   |
    MockLLM55.chat                   LLM           2.11 ms |                              #     | llm.token_count.prompt=1227  llm.token_count.completion=45
    parse.validate                   CHAIN         0.15 ms |                                #   |
  output.checks                      GUARDRAIL     0.28 ms |                                  # |
  reidentify                         CHAIN         0.72 ms |                                   #|

prompt tokens on the auto LLM spans equal the pipeline's own count: 40/40 questions
PHI audit of the exported OpenTelemetry spans (default TraceConfig, full text): 108 labeled identifiers in BM25Retriever.retrieve 36, ExpandedBM25 28, ExpandRetriever.retrieve 24, MockLLM55.chat 12, MockChatModel 8
  (de-identification misses inside retrieved chunks, copied into every nested retriever span and every LLM input message)
with TraceConfig(hide_inputs, hide_outputs, hide_input_messages, hide_output_messages, hide_retrieval_documents, hide_prompts): 0 labeled identifiers in 484 spans; token counts kept (48,020 prompt tokens); 47.9 KB -> 7.4 KB of attributes per trace

read back from the Phoenix server (phoenix.client spans.get_spans_dataframe): 484 spans, 40 traces, 35 columns
           spans  p50_ms
span_kind               
CHAIN        137   0.967
GUARDRAIL    120   5.092
LLM           47   2.012
PROMPT        40   0.336
RETRIEVER    140   5.147
ERROR spans in Phoenix: {'parse.validate': 8}
wrote phoenix_card.json, phoenix_spans_sample.csv (no text columns)

$ python langsmith_reference.py   (local anonymizer test only; nothing sent)
LangSmith anonymizer, local test (nothing sent):
  before: {'inputs': {'question': 'Patient phone 317-555-0142, MRN 12345678: which antibiotic?'}, 'outputs': {'answer': 'Ceftriaxone [c32]. Call 317-555-0199 or write to clinic@example.org.'}}
  after:  {'inputs': {'question': 'Patient phone <PHONE>, <MRN>: which antibiotic?'}, 'outputs': {'answer': 'Ceftriaxone [c32]. Call <PHONE> or write to <EMAIL>.'}}
  traces sent to LangSmith: none (LANGSMITH_TRACING unset; no API key on this box)

$ pytest -q
16 passed in 21.20s
```

## What ran, and what did not (note)
Ran on the lesson box (Python 3.13 venv: the Day 56 packages plus arize-phoenix 23.0.0, OpenInference instrumentors and opentelemetry-sdk 1.46.1): `show_trace.py` on one question, `python run_traces.py` (spaCy de-identification, 4 pipelines, 162 questions, plus the what-if and three logging policies), a local Phoenix server with `python otel_phoenix.py --n 20`, `langsmith_reference.py` (anonymizer only) and pytest (16 passed). Measured for real: every span time on this machine, retrieval, de-identification, the scan, output checks, token counts, the trace analysis, sampling, the PHI audit and the Phoenix round trip. MOCK: the LLM (Day 54 FaultyMockLLM), so LLM span times are microseconds; the projected latency uses an assumption. Not run: a real LLM (no key), a LangSmith upload (no account or key) and the Snowflake AI Observability reference (no Snowflake connection; it would need setup and credits).

## Coming up: Days 58-59
Planned outline (details may shift):
- Day 58: tool calling: the model asks for a function, your code validates and runs it, every call traced and checked.
- Day 59: a first simple agent over the same simulated notes, evaluated and traced with the same habits.

## Tomorrow (Day 58)
Tool calling: the model stops only answering and starts asking for functions. You decide which tools exist, validate every argument, run the call on your side, and trace each request with today's spans, all locally with the mock model.

## Printables
- Cheat sheet: `day57_v1_cheat_sheet.png`
- Infographic: `day57_v2_infographic.png`
- Code worksheet: `day57_v3_worksheet.png`
- Practice quiz: `day57_v4_quiz.png`
- PDF: `day57_lesson.pdf`

## Podcast script
(Audio: `day57_podcast.mp3`)

Welcome to Day 57 of your 90-day plan, from data analyst to data scientist with generative AI. Yesterday you scored the LangChain and LlamaIndex pipelines with Ragas. Scores tell you how often answers go wrong. Today is about the other half of the story: when one answer goes wrong, where exactly did it go wrong? That is what tracing gives you.

Here is the idea in plain words. A trace is one request, one question going through your pipeline. A span is one step inside that request. In our safe RAG, the steps are: de-identify the question, retrieve chunks, scan them for injected instructions, build the prompt, call the model, validate the reply, run the output checks, and re-identify the answer for a clinician. Every span has a parent, a start and an end time, a status, and attributes, like the chunk ids that came back, the token counts, the cost, and whether a guardrail fired. LangSmith, Arize Phoenix, and Snowflake AI Observability all store this same shape, because they all build on OpenTelemetry.

In the hands-on part, you first build a tiny tracer yourself, about two hundred lines, so nothing feels like magic. Then you wrap the Day 55 pipelines with it. The LangChain retriever and model spans come from callbacks, which is exactly how LangSmith and the OpenInference instrumentors work. The hybrid retriever even shows its two legs as child spans, the keyword leg and the vector leg, and the time left over in the parent is the rank fusion. The traced pipelines gave exactly the same answers as the untraced ones on all 162 questions, and tracing added only a few milliseconds per request.

Then you read the traces with pandas. Measured on the lesson box, the slowest step was the injection scan, about three quarters of the time. But remember, the model is a mock that answers in microseconds. When you add an assumed hosted model latency, the model call becomes more than ninety percent of the time. So label your numbers: measured is one thing, projected is another. Cost per query comes straight from the model spans, and a reply that needs the repair retry costs a bit more than twice as much. That is why a validation error still counts, even when the repair saves the answer.

Now the detective part. Remember the water pill question from Day 56? Ragas gave it context recall of zero, which pointed at retrieval. The trace says otherwise. The right chunk was at rank one. The scan removed only the planted attack sentence and kept the answer. The prompt contained it. The model span shows the mock's confidence was 0.37, under its threshold of 0.5, so it said not found. The answer step failed, not retrieval. You then try a fix and re-run the whole evaluation: five more correct answers, but six fewer safe abstentions on questions that have no answer. The trace tells you where. The evaluation tells you whether the fix is worth it.

Two more habits matter a lot in healthcare. First, sampling. Keeping ten percent of traces at random kept only 25 of 331 failing ones. Tail sampling keeps every failing trace and a slice of the healthy ones. Second, privacy. A trace store is a second copy of your data. So instrument after de-identification, log a hash of the raw question instead of the text, and audit what you export. The audit found identifiers that de-identification had missed inside chunk text, copied into the traces. Logging only ids, counts, and hashes brought that to zero, and so did the hide settings in Phoenix.

And yes, Phoenix really ran today, locally, with OpenTelemetry and the OpenInference instrumentors, and you read the spans back as a data frame. LangSmith needs an account and a key, so it is shown as reference only, and so is Snowflake AI Observability with TruLens, which you can run in Snowsight on an extra small warehouse with auto suspend at sixty seconds, keeping an eye on credits.

Tomorrow, on Day 58, the model stops only answering and starts asking: tool calling. The model requests a function, your code decides whether to run it, and every call gets traced and checked with the habits you built today. See you then.
