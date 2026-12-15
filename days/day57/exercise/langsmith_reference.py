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
