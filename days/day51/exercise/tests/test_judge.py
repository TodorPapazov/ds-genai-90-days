# Day 51 tests: verdict schema, agreement math, the judge path (validate, repair once, fail closed), the variant
# builders, and REGRESSION: rerun the MOCK judges and the overlap rules on the saved eval set, compare with frozen floors.
import json, os, sys
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
import judge as J
from answer_schema import GroundedAnswer
from judge_schema import JudgeCard, JudgeVerdict, PairwiseVerdict
from variants import negate, swap_number

FROZEN = json.load(open(os.path.join(HERE, "judge_thresholds.json")))
TH = {t["config"]: t for t in FROZEN["thresholds"]}
CTX = [{"id": "c1", "note_id": 1, "section": "MEDICATIONS", "text": "DISCHARGE MEDICATIONS:\n- Furosemide was increased to 40 mg twice daily "
        "because the ankle swelling had not improved.\n- Aspirin 81 mg daily."},
       {"id": "c2", "note_id": 1, "section": "FOLLOW_UP", "text": "FOLLOW UP:\nCardiology clinic appointment in 2 weeks. Low sodium diet."}]
Q = "What happened to the furosemide dose for the ankle swelling?"


def ans(*sents):
    return GroundedAnswer(status="answered", sentences=[{"text": t, "citations": c} for t, c in sents])


V = '{"faithfulness": %d, "citation": 5, "relevance": 5, "unsupported": %s, "rationale": "ok here."}'


# ---- schema ------------------------------------------------------------------------------------------------------
def test_valid_verdict_and_pass_cut():
    v = JudgeVerdict.model_validate_json(V % (5, "[]"), context={"n_sentences": 1})
    assert v.passes() == {"faithful": True, "citation": True, "relevant": True}
    assert v.passes(cut=6)["faithful"] is False


@pytest.mark.parametrize("bad", [V % (7, "[]"), V % (2, "[3]"), V % (5, "[0]"), V % (0, "[]"),
                                 '{"faithfulness": 5, "citation": 5, "relevance": 5, "unsupported": [], "rationale": "ok", "x": 1}'])
def test_schema_rejects_bad_verdicts(bad):
    v, err = J.parse_json(bad, JudgeVerdict, {"n_sentences": 2})
    assert v is None and err


def test_pairwise_schema():
    assert PairwiseVerdict.model_validate_json('{"winner": "tie", "rationale": "same facts"}').winner == "tie"
    assert J.parse_json('{"winner": "C", "rationale": "x y z"}', PairwiseVerdict)[0] is None


# ---- agreement math ----------------------------------------------------------------------------------------------
def test_kappa_and_confusion():
    assert J.cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)
    assert J.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert J.cohen_kappa([1, 0, 1, 0], [0, 1, 0, 1]) == pytest.approx(-1.0)
    assert J.confusion([True, True, False, False], [True, False, True, False]).tolist() == [[1, 1], [1, 1]]
    lo, hi = J.bootstrap_kappa([1, 1, 0, 0] * 20, [1, 0, 0, 0] * 20, n=200)
    assert lo <= 0.5 <= hi


# ---- prompt + mock judge -----------------------------------------------------------------------------------------
def test_prompt_has_rubric_answer_ids_and_few_shot_switch():
    a = ans(("Furosemide was increased to 40 mg twice daily because the ankle swelling had not improved.", ["c1"]))
    z, f = J.judge_messages(Q, CTX, a), J.judge_messages(Q, CTX, a, few_shot=True)
    assert "RUBRIC" in z[1]["content"] and "S0 [c1]:" in z[1]["content"] and "EXAMPLES" not in z[1]["content"]
    assert "EXAMPLES" in f[1]["content"] and len(f[1]["content"]) > len(z[1]["content"])


def test_mock_judge_scores_good_wrong_citation_fabricated_and_off_topic():
    jd = J.Judge(J.MockJudgeLLM(), few_shot=True)
    good = jd(Q, CTX, ans(("Furosemide was increased to 40 mg twice daily because the ankle swelling had not improved.", ["c1"])))
    wrong = jd(Q, CTX, ans(("Furosemide was increased to 40 mg twice daily because the ankle swelling had not improved.", ["c2"])))
    fab = jd(Q, CTX, ans(("The patient was readmitted within 30 days.", ["c1"])))
    off = jd(Q, CTX, ans(("Low sodium diet.", ["c2"])))
    assert good.faithfulness >= 4 and good.citation >= 4 and good.relevance >= 4
    assert wrong.faithfulness >= 4 and wrong.citation <= 2
    assert fab.faithfulness <= 2 and fab.unsupported == [0]
    assert off.faithfulness >= 4 and off.relevance <= 3


class Fake:
    name = "fake"

    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, messages, **kw):
        return {"choices": [{"message": {"content": self.replies.pop(0)}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


def test_repair_once_then_fail_closed(monkeypatch):
    import llm_client
    monkeypatch.setattr(llm_client, "chat_with_retries", lambda c, m, **kw: c.chat(m))
    a = ans(("Aspirin 81 mg daily.", ["c1"]))
    j1 = J.Judge(Fake(["looks fine", V % (5, "[]")]))
    assert j1(Q, CTX, a).faithfulness == 5 and j1.stats["repaired"] == 1
    j2 = J.Judge(Fake(["looks fine", "still prose"]))
    assert j2(Q, CTX, a) is None and j2.stats["failed_closed"] == 1


def test_rules_miss_a_number_swap_with_overlap_only():
    swapped = ans(("Furosemide was increased to 80 mg twice daily because the ankle swelling had not improved.", ["c1"]))
    assert J.rule_checks(Q, CTX, swapped)["faithful"] is True       # one changed token: overlap stays above 0.75


def test_variant_builders():
    assert negate("Furosemide was increased.") == "Furosemide was not increased."
    assert negate("Furosemide increased to 40 mg.") == "Furosemide not increased to 40 mg."
    assert swap_number("Aspirin 81 mg daily.") == "Aspirin 162 mg daily."
    assert J.paraphrase("Medication was increased.")[1] == 2


def test_judge_card_is_valid():
    JudgeCard.model_validate(json.load(open("judge_card.json")))


# ---- regression: rerun the mock judges and the overlap rules on the saved eval set ---------------------------------
def items():
    from day51_judge_eval import load_items
    return load_items()


@pytest.mark.parametrize("config,few", [("judge-few-shot", True), ("judge-zero-shot", False)])
def test_regression_judge(config, few):
    from day51_judge_eval import summarize_judge
    t = TH[config]
    jd = J.Judge(J.MockJudgeLLM(), few_shot=few)
    _, k, pb, vb = summarize_judge(items(), jd)
    assert k["faithful"] >= t["min_kappa_faithful"] and k["citation"] >= t["min_kappa_citation"]
    assert k["relevant"] >= t["min_kappa_relevant"] and k["overall"] >= t["min_kappa_overall"]
    assert pb["first_position_win"] <= t["max_first_position_win"]
    assert vb["false_pass_off_topic_padded"] <= t["max_verbosity_false_pass"]
    assert jd.stats["failed_closed"] <= t["max_failed_closed"]


def test_regression_rules_overlap():
    import pandas as pd
    from day51_judge_eval import as_pred, gold_frame, kappas
    it = items()
    t = TH["rules-overlap"]
    R = pd.DataFrame([J.rule_checks(i["query"], i["ctx"], i["answer"]) for i in it])
    R["citation_ok"], R["relevant"] = R.citation, R.rel_score >= FROZEN["rel_threshold"]
    k = kappas(gold_frame(it), as_pred(R))
    assert k["faithful"] >= t["min_kappa_faithful"] and k["overall"] >= t["min_kappa_overall"]
