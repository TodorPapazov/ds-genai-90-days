# Day 50: unit tests for the answer schema, citation checks, repair, support check and abstention, plus REGRESSION
# tests that rerun grounded answering end to end and fail if correctness, abstention, hallucination or citation
# precision cross the floors in answer_thresholds.json. No network, no key.   pytest -q
# (the MiniLM + NLI regression test is skipped if sentence-transformers is not installed)
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
import grounding as G
from answer_schema import AnswerCard, GroundedAnswer
from pydantic import ValidationError

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FROZEN = {t["config"]: t for t in json.load(open(os.path.join(HERE, "answer_thresholds.json")))["thresholds"]}
CTX = [{"id": "c1", "note_id": 1, "section": "MEDICATIONS", "text": "DISCHARGE MEDICATIONS:\n- Furosemide was increased to 40 mg twice daily "
        "because the ankle swelling had not improved.\n- Aspirin 81 mg daily."},
       {"id": "c2", "note_id": 1, "section": "PLAN", "text": "PLAN:\nLow sodium, heart healthy diet. Physical therapy at home twice a week."}]
TEXT = {c["id"]: c["text"] for c in CTX}


def ok(sents, status="answered"):
    return json.dumps({"status": status, "sentences": sents})


# ---- schema ------------------------------------------------------------------------------------------------------
def test_valid_answer_and_not_found():
    a = GroundedAnswer.model_validate_json(ok([{"text": "Furosemide was increased.", "citations": ["c1", "c1"]}]), context={"allowed_ids": {"c1"}})
    assert a.cited_ids() == ["c1"] and a.render() == "Furosemide was increased. [c1]"
    assert GroundedAnswer.model_validate_json(ok([], "not_found")).render().startswith("Not found")


@pytest.mark.parametrize("bad", [
    ok([{"text": "Furosemide was increased.", "citations": []}]),                 # sentence without a citation
    ok([{"text": "Furosemide was increased.", "citations": ["12"]}]),             # id format
    ok([]),                                                                       # answered, nothing said
    ok([{"text": "Maybe sepsis.", "citations": ["c1"]}], "not_found"),           # not_found with sentences
    ok([{"text": "Furosemide was increased.", "citations": ["c1"]}], "maybe"),   # unknown status
    json.dumps({"status": "answered", "confidence": 0.9, "sentences": [{"text": "Aspirin.", "citations": ["c1"]}]}),  # extra key
    ok([{"text": f"Sentence {i}.", "citations": ["c1"]} for i in range(4)]),      # more than 3 sentences
])
def test_schema_rejects_bad_output(bad):
    with pytest.raises(ValidationError):
        GroundedAnswer.model_validate_json(bad, context={"allowed_ids": {"c1"}})


def test_cited_id_must_be_in_the_context():
    txt = ok([{"text": "Furosemide was increased.", "citations": ["c99"]}])
    GroundedAnswer.model_validate_json(txt)                                     # shape alone is fine
    a, err = G.parse_answer(txt, ["c1", "c2"])                                 # against the prompt it is not
    assert a is None and "not in the context" in err


def test_parse_answer_cuts_json_out_of_prose_and_rejects_pure_prose():
    a, _ = G.parse_answer("Sure! " + ok([{"text": "Aspirin 81 mg daily.", "citations": ["c1"]}]), ["c1"])
    assert a.status == "answered"
    assert G.parse_answer("The dose went up [c1].", ["c1"]) == (None, "no JSON object in the reply")


# ---- prompt, generation, repair ------------------------------------------------------------------------------------
def test_prompt_has_ids_rules_and_abstain_switch():
    m = G.build_messages("q?", CTX)[1]["content"]
    assert '<chunk id="c1" note="N001" section="MEDICATIONS">' in m and "ABSTAIN RULE" in m and "<question>q?</question>" in m
    assert "ABSTAIN RULE" not in G.build_messages("q?", CTX, abstain=False)[1]["content"]


def test_abstains_when_chunks_do_not_answer_and_answers_when_they_do():
    gen = G.Generator(G.MockGroundedLLM(tau=0.5, fault_every=0))
    assert gen("Who had a kidney transplant and needed tacrolimus levels?", CTX)["answer"].status == "not_found"
    a = gen("CHF pt, lasix incr to 40 BID", CTX)["answer"]
    assert a.status == "answered" and a.sentences[0].citations == ["c1"] and "40 mg twice daily" in a.sentences[0].text


def test_repair_fixes_a_bad_id_and_no_repair_fails_closed():
    llm = G.MockGroundedLLM(tau=0.5, fault_every=1)                           # crc % 1 == 0 -> always "bad_id"
    o = G.Generator(llm)("CHF pt, lasix incr to 40 BID", CTX)
    assert "not in the context" in o["first_error"] and o["repaired"] and o["raw_n_valid"] == 0
    assert o["answer"].cited_ids() == ["c1"]
    o2 = G.Generator(llm, repair=False)("CHF pt, lasix incr to 40 BID", CTX)
    assert o2["failed_closed"] and o2["answer"].status == "not_found"


# ---- citation + support checks -------------------------------------------------------------------------------------
def test_citation_check_rates():
    a = GroundedAnswer.model_validate_json(ok([{"text": "Aspirin 81 mg daily.", "citations": ["c1", "c2"]}]))
    assert G.citation_check(a, {"c1"}) == {"n_cited": 2, "valid_rate": 0.5, "sentence_coverage": 1.0}


def test_overlap_support():
    assert G.overlap_support("Furosemide was increased to 40 mg twice daily.", [TEXT["c1"]]) == 1.0
    assert G.overlap_support("The patient was readmitted within 30 days.", [TEXT["c1"]]) < G.OVERLAP_MIN
    assert G.overlap_support("Furosemide was increased to 40 mg twice daily.", [TEXT["c2"]]) < G.OVERLAP_MIN   # wrong chunk


def test_support_filter_drops_an_invented_sentence_and_empty_becomes_not_found():
    a = GroundedAnswer.model_validate_json(ok([{"text": "Furosemide was increased to 40 mg twice daily.", "citations": ["c1"]},
                                               {"text": "The patient was readmitted within 30 days.", "citations": ["c1"]}]))
    rows, _ = G.support_check(a, TEXT, "overlap")
    kept = G.keep_supported(a, rows)
    assert [r["supported"] for r in rows] == [True, False] and len(kept.sentences) == 1
    only_bad = GroundedAnswer.model_validate_json(ok([{"text": "The patient was readmitted within 30 days.", "citations": ["c2"]}]))
    assert G.keep_supported(only_bad, G.support_check(only_bad, TEXT, "overlap")[0]).status == "not_found"


def test_unanswerable_labels_are_verified():
    from queries50 import build
    _, q = build()
    assert (q.kind == "unanswerable").sum() == 36 and (q.kind == "answerable").sum() == 126


def test_answer_card_is_valid():
    AnswerCard.model_validate(json.load(open(os.path.join(HERE, "answer_card.json"))))


# ---- regression: rerun end to end, compare with the frozen floors --------------------------------------------------
def check(s, t):
    assert s["correct_rate"] >= t["min_correct_rate"], s["correct_rate"]
    assert s["correct_not_found_rate"] >= t["min_correct_not_found"], s["correct_not_found_rate"]
    assert s["false_abstain_rate"] <= t["max_false_abstain"], s["false_abstain_rate"]
    assert s["hallucinated_rate"] <= t["max_hallucinated"], s["hallucinated_rate"]
    assert s["citation_precision"] >= t["min_citation_precision"], s["citation_precision"]
    assert s["unsupported_kept"] <= t["max_unsupported_kept"]


def setup(numpy):
    import pipeline as P
    from day50_grounded_eval import retrieve
    from pipeline_config import PipelineConfig
    from queries50 import build
    notes, qdf = build()
    queries = qdf.to_dict("records")
    d = json.load(open(os.path.join(HERE, "pipeline_card.json")))["config"]
    if numpy:
        d["name"], d["retrieval"]["dense_model"], d["rerank"]["mode"] = "ci-numpy", "lsa", "lexical"
    pipe = P.Pipeline(PipelineConfig.model_validate(d), P.Resources(notes, P.MockPipelineLLM()))
    return queries, retrieve(pipe, queries), pipe.ix["chunks"]


def test_regression_ci_numpy():
    from day50_grounded_eval import run, summarize
    t = FROZEN["ci-numpy"]
    queries, R, chunks = setup(numpy=True)
    check(summarize(run(queries, R, chunks, G.MockGroundedLLM(tau=t["tau"]), k=t["k"], support="overlap")), t)


def test_regression_ship_minilm_nli():
    pytest.importorskip("sentence_transformers")
    from day50_grounded_eval import run, summarize
    t = FROZEN["ship"]
    queries, R, chunks = setup(numpy=False)
    nli = G.NLISupport() if t["support"] != "overlap" else None
    check(summarize(run(queries, R, chunks, G.MockGroundedLLM(tau=t["tau"]), k=t["k"], support=t["support"], nli=nli)), t)
