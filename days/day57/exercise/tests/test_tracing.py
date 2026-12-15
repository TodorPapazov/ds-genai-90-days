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
