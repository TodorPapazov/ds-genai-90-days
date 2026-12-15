# Day 57: tracing and observability of the RAG pipeline, step by step (LangSmith / Arize Phoenix style)

Day 56 scored the LangChain and LlamaIndex pipelines with Ragas: it says HOW OFTEN answers go wrong. Today you trace
the same pipelines so you can see WHERE one answer went wrong: a span for every step (de-identify, retrieve, scan,
prompt, LLM call, validate, repair, output checks, re-identify) with inputs, outputs, latency, tokens, cost and
guardrail results. Same 80 SIMULATED discharge summaries and 162 Day 50 questions, MOCK LLM, no API key, no real
patients, no Snowflake connection used.

## What ran and what did not

| Part | Status on the lesson box |
| --- | --- |
| `tracer.py` hand-built tracer (spans, OpenInference kinds and attributes, redactor, head and tail sampling, JSONL export) | ran |
| `traced_rag.py` Day 55 pipelines traced (LangChain spans from callbacks, LlamaIndex manual), same answers as Day 55 | ran, 162/162 identical |
| `run_traces.py` 4 pipelines x 162 questions, pandas analysis, debug of one bad answer, sampling, PHI policies | ran |
| `otel_phoenix.py` OpenTelemetry SDK + OpenInference instrumentors + a local Phoenix server, spans read back with phoenix.client | ran (arize-phoenix 23.0.0, 20 questions x 2 frameworks) |
| `langsmith_reference.py` LangSmith tracing (`LANGSMITH_TRACING`, `@traceable`, anonymizer, sampling) | reference; only the anonymizer ran locally, nothing sent (needs an account and key) |
| `snowflake_trulens_tracing_note.md` Snowflake AI Observability with TruLens spans | reference, NOT run (no connection; credits) |

## Quick start

```bash
pip install -r requirements.txt
python show_trace.py "Who was sent to lung rehab several days a week after discharge?"
python show_trace.py "Who was sent to lung rehab several days a week after discharge?" --pipeline lc_hybrid
python show_trace.py "Which patient had the water pill dose raised to twice a day for leg swelling that would not go down?"
python run_traces.py            # about 2 minutes: 4 traced pipelines, trace_card.json, spans_summary.csv, traces/
python run_traces.py --fast     # rules-only de-identification (no spaCy)
phoenix serve &                 # local Phoenix UI at http://127.0.0.1:6006 (data stays on your machine)
python otel_phoenix.py --n 20   # real OpenTelemetry + OpenInference spans into Phoenix (or --no-phoenix: in memory)
python langsmith_reference.py   # local anonymizer test only
pytest -q
```

## Files

| File | What it does |
| --- | --- |
| `tracer.py` | `Span`, `Tracer.span()` context manager (parents from nesting), `HeadSampler`, `TailSampler`, redaction on every attribute, `log_content=False` (ids-only), JSONL export, `tree()` |
| `redact.py` | `Redactor` (Day 53 rules over every string attribute) and `PHIAudit` (labeled identifiers of the simulated notes found in exported spans) |
| `traced_rag.py` | `TracedLC` / `TracedLI`: the Day 55 pipelines with a span per step; `SpanCallbackHandler` turns LangChain callbacks into spans; cost and an ASSUMED hosted-LLM latency per LLM span |
| `trace_analysis.py` | spans to pandas: latency per step (measured and projected), self time, cost per query, failure spans, first failing step per wrong answer, text waterfall |
| `run_traces.py` | the full run, sections 1-8; writes `trace_card.json`, `spans_summary.csv`, `trace_labels.csv`, `failure_attribution.csv`, `traces/` |
| `show_trace.py` | one question as a waterfall with every span's attributes |
| `otel_phoenix.py` | `phoenix.otel.register`, `LangChainInstrumentor`, `LlamaIndexInstrumentor`, manual spans through an adapter, `RedactingExporter`, `TraceConfig(hide_*)`, `phoenix.client` read-back |
| `langsmith_reference.py`, `snowflake_trulens_tracing_note.md` | reference versions (see the table above) |
| `tests/test_tracing.py` | tracer, sampling, redaction, same answers as Day 55, tokens and cost add up, ERROR spans, PHI never logged, debug trace, OpenTelemetry path, floors |
| Day 41-56 files | notes, questions, chunker, BM25, de-identification, injection defenses, `rag.py`, `lc_rag.py`, `li_rag.py`, `compare.py`, `ragas_scores.csv` (Day 56), reused unchanged |

## Notes

- The MOCK answers in microseconds, so measured LLM spans are tiny and the injection scan looks like the bottleneck.
  `traced_rag.LAT` adds an assumed hosted-model latency (300 ms + 0.05 ms per prompt token + 10 ms per output token)
  for the projected view. Replace it with what you measure for your model.
- `mock.best_coverage` and `mock.tau` on LLM spans exist only because the model is a mock; a real model has no such field.
- `otel_phoenix.py` uses `SimpleSpanProcessor` (exports every span immediately) so the run is easy to follow; that added
  noticeable time per request here. Production code uses batching (`register(batch=True)` or `BatchSpanProcessor`).
- Traces are a second copy of your data. Instrument after de-identification, hash the raw question, never log the
  re-identified answer, and audit what you export. The redactor uses the same rules as de-identification, so it misses
  what de-identification missed; ids-only logging (or `TraceConfig` hide settings) is the strict option.
- `traces/all_spans.jsonl` (about 11 MB) is git-ignored; `traces/sampled_traces.jsonl` holds the tail-sampled LangChain traces.

## My results
(fill in after your run: the slowest step measured vs projected, one bad answer you debugged from its trace and its first
failing step, how many failing traces head vs tail sampling kept, what the PHI audit found)
