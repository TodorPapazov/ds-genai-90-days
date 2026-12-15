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
