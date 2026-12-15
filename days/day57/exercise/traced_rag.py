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
