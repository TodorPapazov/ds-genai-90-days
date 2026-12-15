# Day 57: one question through a traced pipeline, shown like a trace viewer (waterfall + every span's attributes).
#   python show_trace.py "Who was sent to lung rehab several days a week after discharge?"
#   python show_trace.py "<question>" --pipeline lc_hybrid      # see the two retriever legs under the ensemble
#   python show_trace.py "<question>" --ids-only                # the strictest logging policy (no text)
# All data is SIMULATED; the LLM is the MOCK.
import argparse, json, os, warnings

os.environ.setdefault("HF_HUB_OFFLINE", "1")
warnings.filterwarnings("ignore")
import fw_common as F
import redact as RD
import trace_analysis as TA
import tracer as T
from run_traces import SPECS

SHOW = ("rag.status", "rag.reason", "deid.tokens", "output.value", "retrieval.n_documents", "guardrail.sentences_removed",
        "guardrail.chunks_changed", "guardrail.passed", "guardrail.reasons", "prompt.context_ids", "prompt.est_tokens",
        "llm.model_name", "llm.token_count.prompt", "llm.token_count.completion", "llm.cost.total", "llm.latency_ms.simulated",
        "mock.best_coverage", "mock.tau", "mock.fault", "reid.answer_text")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--pipeline", default="lc_bm25", choices=list(SPECS))
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--ids-only", action="store_true")
    ap.add_argument("--json", help="write the trace (span dicts) to this file")
    a = ap.parse_args(argv)
    base = F.load_base(a.fast)
    t = T.Tracer(redactor=RD.Redactor(), log_content=not a.ids_only)
    cls, kw = SPECS[a.pipeline]
    o = cls(base, t, label=a.pipeline, **kw).ask(a.question)
    spans = [s.to_dict() for s in t.finished[0]]
    print(f"pipeline {a.pipeline}; trace_id {spans[0]['trace_id']}; {len(spans)} spans; answer: {o.answer}"
          + (f"  ({o.reason})" if o.status != "answered" else ""))
    print(TA.waterfall(spans))
    print("\nattributes per span (strings cut at 120 characters here):")
    for d, s in T.tree(spans):
        kv = [(k, v) for k, v in s["attributes"].items() if k in SHOW or k.endswith(".document.id")]
        print("  " * d + f"- {s['name']} [{s['kind']}, {s['status']}]")
        for k, v in kv:
            v = json.dumps(v) if not isinstance(v, str) else v
            print("  " * d + f"    {k} = {v[:120]}" + ("..." if len(v) > 120 else ""))
    if a.json:
        json.dump(spans, open(a.json, "w"), indent=1, default=str)
        print(f"wrote {a.json}")


if __name__ == "__main__":
    main()
