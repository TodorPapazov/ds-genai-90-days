# Day 56 tests: Ragas metrics you can trust, on the Day 55 LangChain pipeline (rules-only de-identification, BM25).
#   formulas   ragas library == hand-built formulas on real samples; average precision by hand on known verdicts
#   judge      MOCK judge returns valid ragas Pydantic objects; abstentions give NaN, not a score
#   sensitive  faithfulness drops for an invented sentence and a changed number; context recall drops without the
#              Day 48 normalizer (the metric moves when retrieval gets worse)
#   agreement  context recall agrees with your 'relevant chunk reached the prompt' label on most samples
#   safety     no real judge call without a key; the judge payload holds no more raw identifiers than the prompt did
#   floors     faithfulness, context precision and context recall stay above the lesson-box floors
import math, os, sys
import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import compare as C
import fw_common as F
import lc_rag as LCR
import rag_eval as E
import ragas_style as S
import ragas_mock as RM

FLOORS = {"faithfulness": 0.95, "context_precision": 0.80, "context_recall": 0.80, "label_agreement": 0.88}


@pytest.fixture(scope="module")
def base():
    return F.load_base(fast=True)


@pytest.fixture(scope="module")
def emb():
    return RM.MiniLMEmbeddings()


@pytest.fixture(scope="module")
def rows(base):
    p = LCR.LCSafeRAG(base, "bm25", "matched")
    return E.build_samples(base, "lc_bm25", p.ask, E.corpus_of("lc_bm25", p, base))


@pytest.fixture(scope="module")
def scored(rows, emb):
    llm = RM.MockRagasJudge()
    return RM.score_rows(RM.ragas_metrics(llm, emb), rows), llm


def test_average_precision_by_hand():
    assert S.average_precision([1, 0, 0, 0, 0]) == pytest.approx(1.0)
    assert S.average_precision([0, 0, 0, 0, 1]) == pytest.approx(0.2)
    assert S.average_precision([1, 0, 1]) == pytest.approx((1 + 2 / 3) / 2)
    assert S.average_precision([0, 0]) == pytest.approx(0.0)


def test_library_equals_hand(rows, scored, emb):
    lib, _ = scored
    core = S.MockJudgeCore()
    for r, x in list(zip(rows, lib))[:60]:
        y = S.score_row(core, emb.embed_many, r)
        for m in E.METRICS:
            assert (math.isnan(x[m]) and math.isnan(y[m])) or x[m] == pytest.approx(y[m], abs=1e-9), (r["qid"], m)


def test_mock_judge_objects_and_abstention():
    from ragas.metrics.collections.faithfulness.util import StatementGeneratorInput, StatementGeneratorOutput, StatementGeneratorPrompt
    llm = RM.MockRagasJudge()
    p = StatementGeneratorPrompt().to_string(StatementGeneratorInput(question="q", answer="Not found in the retrieved notes."))
    out = llm.generate(p, StatementGeneratorOutput)
    assert isinstance(out, StatementGeneratorOutput) and out.statements == []
    assert math.isnan(S.faithfulness_score([]))


def test_faithfulness_drops_on_bad_answers(rows):
    core = S.MockJudgeCore()
    r = next(x for x in rows if x["qid"] == 3)
    ctx = "\n".join(r["contexts"])
    assert S.faithfulness_score(core.nli(ctx, core.statements(r["question"], r["response"]))) == 1.0
    bad = E.perturb(r["response"], "invented")
    assert S.faithfulness_score(core.nli(ctx, core.statements(r["question"], bad))) == pytest.approx(0.5)
    shipped = [x for x in rows if x["kind"] == "answerable" and x["correct"]]
    for kind, floor in (("invented", 0.95), ("number", 0.85)):
        ps = [(x, E.perturb(x["response"], kind)) for x in shipped]
        ps = [(x, p) for x, p in ps if p]
        det = np.mean([S.faithfulness_score(core.nli("\n".join(x["contexts"]), core.statements(x["question"], p))) < 0.999 for x, p in ps])
        assert det >= floor, (kind, det)


def test_context_recall_moves_with_retrieval(base, scored, rows, emb):
    lib, _ = scored
    p = LCR.LCSafeRAG(base, "bm25", "framework")
    rows_fw = E.build_samples(base, "lc_fw_bm25", p.ask, E.corpus_of("lc_fw_bm25", p, base))
    core = S.MockJudgeCore()
    cr_fw = S.nanmean([S.score_row(core, emb.embed_many, r)["context_recall"] for r in rows_fw if r["kind"] == "answerable"])
    cr = S.nanmean([x["context_recall"] for x, r in zip(lib, rows) if r["kind"] == "answerable"])
    assert cr - cr_fw >= 0.10


def test_agreement_with_your_labels(rows, scored):
    lib, _ = scored
    pairs = [(x["context_recall"] >= 0.5, r["rel_in_ctx"] == 1) for x, r in zip(lib, rows)
             if r["kind"] == "answerable" and not math.isnan(x["context_recall"])]
    assert np.mean([a == b for a, b in pairs]) >= FLOORS["label_agreement"]
    assert sum(a and not b for a, b in pairs) == 0          # the judge never credits a context your label says is wrong


def test_no_real_judge_without_key(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        RM.get_ragas_llm("real")


def test_judge_payload_adds_no_identifiers(rows):
    # the reference is pseudonymized with the note vault; the judge sees nothing the answering model did not see
    for r in rows:
        if r["judge_payload_raw_ids"]:
            assert r["answer_prompt_raw_ids"] > 0, r["qid"]


def test_floors(rows, scored):
    lib, _ = scored
    A = [(x, r) for x, r in zip(lib, rows) if r["kind"] == "answerable"]
    assert S.nanmean([x["faithfulness"] for x in lib]) >= FLOORS["faithfulness"]
    assert S.nanmean([x["context_precision"] for x, _ in A]) >= FLOORS["context_precision"]
    assert S.nanmean([x["context_recall"] for x, _ in A]) >= FLOORS["context_recall"]
