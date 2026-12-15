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
