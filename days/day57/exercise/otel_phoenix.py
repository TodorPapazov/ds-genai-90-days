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
