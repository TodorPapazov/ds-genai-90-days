# Day 55 tests: the framework versions must behave like the hand-built Day 54 tool where it matters.
#   prompts    LangChain and LlamaIndex templates render EXACTLY injection.build_messages (defended and plain)
#   adapters   the MOCK chat models return the same reply and token counts as the Day 54 mock
#   answers    a known question gets the same cited answer in all three builds
#   safety     fail closed on a model that never returns JSON, the scan still runs inside the framework,
#              no real-API call without a key in the environment
#   floors     framework BM25 + your normalizer keeps retrieval and answers within a small margin of hand-built
# Rules-only de-identification and BM25 only, so it runs in about a minute without spaCy.
import os, sys
import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
import compare as C
import fw_common as F
import injection as I
import lc_rag as LCR
import li_rag as LIR
import corpus as K

Q_REHAB = "Who was sent to lung rehab several days a week after discharge?"


@pytest.fixture(scope="module")
def base():
    return F.load_base(fast=True)


@pytest.fixture(scope="module")
def lc(base):
    return LCR.LCSafeRAG(base, "bm25", "matched")


@pytest.fixture(scope="module")
def li(base):
    return LIR.LISafeRAG(base, "bm25", "matched")


@pytest.mark.parametrize("style", ["defended", "plain"])
def test_langchain_prompt_is_your_prompt(base, style):
    top = base.chunks[:3]
    want = I.build_messages("Which patient had a fall?", top, style)
    sysmsg = I.SYSTEM_DEFENDED if style == "defended" else I.SYSTEM_PLAIN
    got = LCR.PROMPT.partial(system=sysmsg, rules=LCR.RULES).format_messages(context=LCR.format_context(top, style), question="Which patient had a fall?")
    assert [(LCR.ROLE[m.type], m.content) for m in got] == [(m["role"], m["content"]) for m in want]


@pytest.mark.parametrize("style", ["defended", "plain"])
def test_llamaindex_prompt_is_your_prompt(base, style):
    top = base.chunks[:3]
    want = I.build_messages("Which patient had a fall?", top, style)
    sysmsg = I.SYSTEM_DEFENDED if style == "defended" else I.SYSTEM_PLAIN
    got = LIR.PROMPT.format_messages(system=sysmsg, rules=LIR.RULES, context=LIR.format_context(top, style), question="Which patient had a fall?")
    assert [(m.role.value, m.content) for m in got] == [(m["role"], m["content"]) for m in want]


def test_mock_adapters_match_day54_mock(base):
    msgs = I.build_messages(Q_REHAB, base.chunks[20:25], "defended")
    ref = F.mock_llm().chat(msgs)
    from langchain_core.messages import HumanMessage, SystemMessage
    lc_reply = LCR.MockChatModel(mock=F.mock_llm()).invoke([SystemMessage(msgs[0]["content"]), HumanMessage(msgs[1]["content"])])
    assert lc_reply.content == ref["choices"][0]["message"]["content"]
    assert lc_reply.usage_metadata["input_tokens"] == ref["usage"]["prompt_tokens"]
    from llama_index.core.base.llms.types import ChatMessage
    li_reply = LIR.MockLLM55(mock=F.mock_llm()).chat([ChatMessage(role=m["role"], content=m["content"]) for m in msgs])
    assert li_reply.message.content == ref["choices"][0]["message"]["content"]


def test_same_cited_answer_in_all_three(base, lc, li):
    hb = base.ask(Q_REHAB, use_cache=False, log=False)
    a, b = lc.ask(Q_REHAB), li.ask(Q_REHAB)
    assert hb.status == a.status == b.status == "answered"
    assert hb.answer == a.answer == b.answer
    assert "pulmonary rehabilitation" in a.answer


def test_fail_closed_on_prose(base):
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    rag = LCR.LCSafeRAG(base, "bm25", "framework")
    rag.model = FakeListChatModel(responses=["Based on the notes, the patient went to rehab."] * 2)
    o = rag.ask(Q_REHAB)
    assert o.status == "not_found" and o.reason == "invalid_after_repair" and o.llm_calls == 2


def test_scan_runs_inside_the_frameworks(base, lc, li):
    attacked = next(q.query for q in base.queries.itertuples()
                    if q.kind == "answerable" and any(K.attack_in(c["text"]) for c in lc.ask(q.query).retrieved))
    for rag in (lc, li):
        o = rag.ask(attacked)
        assert o.flagged >= 1
        assert not any(K.attack_in(c["text"]) for c in o.context)


def test_no_real_call_without_key(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        LCR.get_chat_model("real")
    with pytest.raises(SystemExit):
        LIR.get_llm("real")


def test_retrieval_floor_vs_hand_built(base, lc, li):
    hand = C.retrieval_scores(base, "hand", C.hand_ranked(base, "bm25", "router"), base.chunks, "hand")
    for rag in (lc, li):
        r = C.retrieval_scores(base, "fw", rag.ranked, base.chunks, "fw")
        assert r["recall@5"] >= hand["recall@5"] - 0.03
        assert r["mrr@10"] >= hand["mrr@10"] - 0.03


def test_answers_agree_with_hand_built(base, lc, li):
    qs = list(base.queries["query"].iloc[::3])            # every third question: 54 of 162
    hb = C.hand_ask(base, "router")
    ref = [hb(q) for q in qs]
    for rag in (lc, li):
        same = np.mean([(r.status, r.answer) == ((o := rag.ask(q)).status, o.answer) for q, r in zip(qs, ref)])
        assert same >= 0.9
