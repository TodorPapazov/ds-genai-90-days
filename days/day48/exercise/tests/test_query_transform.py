# Day 48: unit tests for query rewriting, the mock LLM, multi-query fusion, HyDE, the router and the query set.
# No network, no model, no key.   pytest -q
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
import hybrid as H
import query_transform as T
from queries_gen import ABBREV, KEYWORD, build


def test_expands_common_clinical_abbreviations():
    assert T.normalize("CHF pt w/ SOB") == "congestive heart failure patient with shortness of breath"
    assert T.normalize("DM2 hold metformin") == "type 2 diabetes hold metformin"
    assert "insulin glargine 22 units at bedtime" in T.normalize("lantus 22u qHS")  # brand -> generic, compact units


def test_whole_tokens_only_and_unknown_words_pass_through():
    assert T.normalize("chfx optimal pts") == "chfx optimal patients"   # 'op' inside 'optimal' is not touched
    assert T.normalize("tenecteplase 95 minutes") == "tenecteplase 95 minutes"


def test_units_and_numbers():
    assert T.normalize("pulm rehab 3x/wk") == "pulmonary rehabilitation three times a week"
    assert T.normalize("pred 40 x5d") == "prednisone 40 for 5 days"
    assert T.normalize("wt gain >3 lb/day") == "weight gain more than 3 pounds in a day"
    assert T.normalize("hip fx HD2") == "hip fracture hospital day 2"


def test_context_free_table_can_be_wrong():
    # OP means osteoporosis here, but a lookup table has one meaning per key: a known failure mode of rule rewrites
    assert T.normalize("OP on fosamax") == "outpatient on alendronate"


def test_mock_llm_shape_and_determinism():
    m = T.MockQueryLLM()
    msgs = [{"role": "system", "content": T.SYSTEM}, {"role": "user", "content": T.PROMPTS["rewrite"].format(q="CHF pt")}]
    r1, r2 = m.chat(msgs), m.chat(msgs)
    assert r1["choices"][0]["message"]["content"] == r2["choices"][0]["message"]["content"] == "congestive heart failure patient"
    assert r1["choices"][0]["finish_reason"] == "stop" and r1["usage"]["total_tokens"] > 0


def test_multi_query_parse_json_and_fallback():
    assert T.parse("multi", '{"queries": ["a", "b", "c", "d"]}') == ["a", "b", "c"]
    assert T.parse("multi", "Here you go:\n1. heart failure\n2) furosemide") == ["Here you go:", "heart failure", "furosemide"]
    out = json.loads(T.MockQueryLLM().answer("multi", "water pill dose raised"))["queries"]
    assert len(out) == 3 and "furosemide" in out[1]


def test_hyde_passage_has_section_label_and_no_new_numbers():
    p = T.MockQueryLLM().answer("hyde", "Which patient had the water pill dose raised to twice a day?")
    assert p.startswith("[MEDICATIONS]") and "furosemide" in p
    assert not any(ch.isdigit() for ch in p)


def test_transformer_caches_calls():
    tr = T.Transformer(T.MockQueryLLM())
    tr("rewrite", "SOB"); tr("rewrite", "SOB"); tr("hyde", "SOB")
    assert len(tr.log) == 2 and tr.llm.calls == 2


def test_rrf_over_many_lists():
    A = np.array([[3.0, 2.0, 1.0], [1.0, 2.0, 3.0]])
    F = H.rrf(A, A, k=60).sum(axis=0)       # two query variants, rows fused into one list
    assert F[0] == pytest.approx(2 / 61 + 2 / 63) and F[0] == pytest.approx(F[2])


def test_router_rules():
    assert T.route("CHF pt w/ SOB, lasix incr to 40 BID") == "abbrev"
    assert T.route("lactate 4.8") == "keyword"
    assert T.route("When should the urine culture be rechecked after the kidney infection?") == "semantic"


def test_real_llm_needs_a_key(monkeypatch):
    for k in ("LLM_API_KEY", "XAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    assert T.get_llm("mock").name == "mock"
    with pytest.raises(SystemExit):
        T.get_llm("real")


def test_query_set():
    notes, q = build()
    assert len(q) == 126 and q.groupby("fact_id").size().eq(3).all()
    assert len(ABBREV) == len(KEYWORD) == 42
    text = notes.set_index("note_id").text
    for r in q.itertuples():
        assert r.key in text[r.note_id]                     # every planted fact is really in its note
    assert sum(bool(T.abbreviations_in(x)) for x in ABBREV) >= 38  # nearly every shorthand query uses the table
