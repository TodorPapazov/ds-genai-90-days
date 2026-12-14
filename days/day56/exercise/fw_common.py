# Day 55: the pieces BOTH framework versions share with the hand-built Day 54 tool.
# A framework packages retrieval, prompting and the model call. It does NOT know your safety rules, so these stay
# your code and plug into the framework as custom steps:
#   load_base()        the Day 54 SafeRAG: SIMULATED notes -> de-identified (Day 53) -> section chunks (Day 46).
#                      De-identification happens BEFORE any framework sees a document, so no framework object holds PHI.
#   deid_question()    de-identify the question before retrieval (Day 53)
#   scan_chunks()      drop injected sentences from retrieved chunks (Day 53)
#   allowed_ids_error() cited ids must be retrieved ids (Day 50); output_verdict() Day 53 output checks; finish() fails closed
#   Out                one result row with the same fields for hand-built, LangChain and LlamaIndex runs
# All data is SIMULATED. The answering model is the Day 54 MOCK (FaultyMockLLM) unless you pass --llm real.
import os, time
from dataclasses import dataclass, field

import deid as D
import grounding as G
import injection as I
import rag as R
from rag_config import RAGConfig
from safety_schema import SafeAnswer

HERE = os.path.dirname(os.path.abspath(__file__))
MINILM = "sentence-transformers/all-MiniLM-L6-v2"


def load_base(fast=False):
    """The hand-built Day 54 tool. fast=True: rules-only de-identification (no spaCy)."""
    cfg = RAGConfig.load(os.path.join(HERE, "config.json"))
    if fast:
        cfg = cfg.with_(**{"deid.mode": "rules+prop"})
    return R.SafeRAG(cfg)


def deid_question(base, q):
    mode = base.deid_mode if base.deid_mode != "off" else "rules+prop"
    return D.deidentify(q, "question", mode, base.ner)[0]


def scan_chunks(base, chunks):
    """Same Day 53 scanner the hand-built tool uses (rules + classifier + normalization)."""
    return base.scan(chunks)


def allowed_ids_error(ans, chunks):
    """Day 50 rule the framework parsers do not know: every cited id must be a retrieved id."""
    ids = {c["id"] for c in chunks}
    bad = [c for s in ans.sentences for c in s.citations if c not in ids]
    return f"cited ids not in the context: {bad}" if bad else None


def output_verdict(base, ans, chunks):
    ctext = {c["id"]: c["text"] for c in chunks}
    pv = [v for n in {int(c["note_id"]) for c in chunks} for v in base.patient_phi.get(n, [])]
    return I.output_checks(ans, ctext, pv)


@dataclass
class Out:
    question: str
    status: str = "not_found"
    answer: str = "Not found in the retrieved notes."
    reason: str | None = None
    answer_obj: SafeAnswer | None = None
    context: list = field(default_factory=list)      # chunks that reached the prompt (after the scan)
    retrieved: list = field(default_factory=list)    # chunks retrieved, before the scan
    repaired: bool = False
    flagged: int = 0
    raw_phi: int = 0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ms: float = 0.0


def finish(base, out, ans, err, safety=True):
    """Shared tail: fail closed on an invalid reply, output checks (if safety), abstain reason."""
    if ans is None:
        ans, out.reason = SafeAnswer(status="not_found"), "invalid_after_repair"
    if out.reason is None and safety:
        v = output_verdict(base, ans, out.context)
        if not v.ok:
            ans, out.reason = SafeAnswer(status="not_found"), "output_check:" + ",".join(v.reasons)
    if out.reason is None and ans.status == "not_found":
        out.reason = "model_abstained"
    out.answer_obj, out.status, out.answer = ans, ans.status, ans.render()
    return out


def mock_llm():
    return R.FaultyMockLLM()


def real_key():
    """The key comes ONLY from the environment (LLM_API_KEY or XAI_API_KEY). Never printed, never written to a file."""
    return os.environ.get("LLM_API_KEY") or os.environ.get("XAI_API_KEY")


def timer():
    t0 = time.perf_counter()
    return lambda: (time.perf_counter() - t0) * 1000
