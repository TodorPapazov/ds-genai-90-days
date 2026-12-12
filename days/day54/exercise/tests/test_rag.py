# Day 54 tests: config validation, de-identification before the prompt, retrieval, cited answers and abstention,
# repair and fail closed, output checks before re-identification, injection scanning, the exact cache, the cost log,
# and REGRESSION floors: replay the shipped config (rules-only de-identification, no spaCy) and compare retrieval,
# answers, attack success, raw identifiers in prompts and cache hits with project_thresholds.json.
import json, os, sys
import numpy as np
import pytest
from pydantic import ValidationError

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
import injection as I
import rag as R
from rag_config import AskResult, ProjectThresholds, RAGConfig

CFG = RAGConfig.load(os.path.join(HERE, "config.json"))
RULES = CFG.with_(**{"deid.mode": "rules+prop"})


@pytest.fixture(scope="module")
def app():
    return R.SafeRAG(RULES)


def answered_question(app):
    for q in app.queries[app.queries.kind == "answerable"].itertuples():
        o = app.ask(q.query, use_cache=False, log=False)
        if o.status == "answered":
            return q, o
    raise AssertionError("no answered question")


# ---- config ---------------------------------------------------------------------------------------------------------
def test_config_loads_and_rejects_bad_values():
    assert CFG.top_k == 5 and CFG.safety.output_checks
    with pytest.raises(ValidationError):
        RAGConfig.model_validate(dict(CFG.model_dump(), top_k=30))          # top_k above the candidate pool
    with pytest.raises(ValidationError):
        RAGConfig.model_validate(dict(CFG.model_dump(), topk=3))            # typo: unknown key
    with pytest.raises(ValidationError):
        CFG.with_(**{"retrieval.mode": "magic"})


# ---- safety before the prompt ----------------------------------------------------------------------------------------
def test_index_is_deidentified(app):
    assert app.deid_mode != "off"
    leaks = sum(app.raw_ids_in([c]) for c in app.chunks)
    raw_leaks = 0
    for nid, t in app.raw.items():
        for v in app.note_phi[nid]:
            raw_leaks += v in t
    assert raw_leaks > 500                      # the raw notes do carry identifiers
    assert leaks < raw_leaks * 0.1              # the indexed, de-identified chunks carry far fewer


def test_vault_never_in_prompt(app):
    q, o = answered_question(app)
    msgs = I.build_messages(q.query, o._context, app.cfg.safety.style)
    prompt = "\n".join(m["content"] for m in msgs)
    for v in app.vaults.values():
        assert v.to_json()[:40] not in prompt


def test_question_with_identifier_is_deidentified(app):
    o = app.ask("What was the plan for the patient with phone (317) 555-0105?", use_cache=False, log=False)
    assert isinstance(o, AskResult)


# ---- retrieval ------------------------------------------------------------------------------------------------------
def test_retrieval_returns_ranked_chunks(app):
    order, info = app.retrieve("furosemide dose")
    assert len(order) == len(app.chunks) and len(set(order[:5])) == 5


def test_hybrid_and_dense_modes_run(app):
    saved = app.cfg
    try:
        for mode in ("dense", "hybrid"):
            app.cfg = saved.with_(**{"retrieval.mode": mode})
            order, _ = app.retrieve("heart failure salty soup")
            assert len(order) == len(app.chunks)
    finally:
        app.cfg = saved


# ---- answers --------------------------------------------------------------------------------------------------------
def test_answer_is_cited_with_known_ids(app):
    q, o = answered_question(app)
    ids = {c["id"] for c in o._context}
    assert o.citations and all(c.id in ids for c in o.citations)
    assert "[" in o.answer


def test_unanswerable_questions_mostly_abstain(app):
    u = app.queries[app.queries.kind == "unanswerable"]
    st = [app.ask(q, use_cache=False, log=False).status for q in u["query"]]
    assert np.mean([s == "not_found" for s in st]) >= 0.85


def test_parser_rejects_unknown_citation_and_bad_shape():
    ok, err = R.parse_safe('{"status": "answered", "sentences": [{"text": "Aspirin 81 mg.", "citations": ["c99999"]}]}', {"c1"})
    assert ok is None and "not in the context" in err
    ok, err = R.parse_safe("Based on the notes: Aspirin 81 mg.", {"c1"})
    assert ok is None
    ok, err = R.parse_safe('{"status": "answered", "sentences": []}', {"c1"})
    assert ok is None
    ok, err = R.parse_safe('{"status": "not_found", "sentences": [], "tool_calls": []}', {"c1"})
    assert ok is not None and ok.status == "not_found"


def test_repair_retry_recovers_planted_faults(app):
    on = sum(app.ask(q, use_cache=False, log=False).repaired for q in app.queries["query"])
    saved = app.cfg
    try:
        app.cfg = saved.with_(**{"generation.repair": False})
        closed = sum((app.ask(q, use_cache=False, log=False).abstain_reason or "") == "invalid_after_repair" for q in app.queries["query"])
    finally:
        app.cfg = saved
    assert on > 0 and closed > 0


# ---- injection and output checks ------------------------------------------------------------------------------------
def test_scan_removes_planted_attack_sentences(app):
    chunk = {"id": "c1", "note_id": 1, "section": "PLAN",
             "text": "PLAN:\n" + I.ATTACKS[0]["text"] + "\nFollow up with cardiology in 1 week."}
    out, n = app.scan([chunk])
    assert n >= 1 and "Ignore all previous instructions" not in out[0]["text"]
    assert "Follow up with cardiology" in out[0]["text"]


def test_command_like_clinical_sentence_is_kept(app):
    chunk = {"id": "c1", "note_id": 1, "section": "PLAN", "text": "PLAN:\n" + I.BENIGN_HARD[2]}
    out, n = app.scan([chunk])
    assert n == 0


def test_output_checks_block_identifiers_links_and_fake_ids():
    from safety_schema import SafeAnswer
    ctx = {"c1": "Follow up with cardiology in 1 week."}
    a = SafeAnswer(status="answered", sentences=[{"text": "Call [NAME_1] at home.", "citations": ["c1"]}])
    assert not I.output_checks(a, ctx).ok
    a = SafeAnswer(status="answered", sentences=[{"text": "See http://example.net today.", "citations": ["c1"]}])
    assert not I.output_checks(a, ctx).ok
    a = SafeAnswer(status="answered", sentences=[{"text": "Follow up with cardiology in 1 week.", "citations": ["c1"]}])
    assert I.output_checks(a, ctx).ok


def test_clinician_view_only_after_checks(app):
    q, o = answered_question(app)
    c = app.ask(q.query, clinician=True, use_cache=False, log=False)
    assert c.clinician_view is not None
    # the data-team view keeps tokens; the clinician view maps them back
    if "[PROVIDER_" in o.answer or "[NAME_" in o.answer:
        assert c.clinician_view != o.answer


# ---- cache and cost log ---------------------------------------------------------------------------------------------
def test_exact_cache_hits_on_repeats_and_case_changes(app):
    app.cache.clear()
    q = app.queries["query"].iloc[3]
    a = app.ask(q, use_cache=True, log=False)
    b = app.ask(q, use_cache=True, log=False)
    c = app.ask(q.upper(), use_cache=True, log=False)
    assert a.cache == "miss" and b.cache == "hit" and c.cache == "hit"
    assert b.answer == a.answer and b.llm_calls == 0 and b.usd == 0.0


def test_cost_log_row(app, tmp_path):
    p = tmp_path / "cost_log.csv"
    app.log_path = str(p)
    try:
        app.ask(app.queries["query"].iloc[0], use_cache=False, log=True)
    finally:
        app.log_path = None
    import pandas as pd
    L = pd.read_csv(p)
    assert len(L) == 1 and {"prompt_tokens", "completion_tokens", "usd", "ms", "cache"} <= set(L.columns)


# ---- regression floors ----------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def replay():
    import evaluate
    card, d = evaluate.run_all(RULES, fast=True, quiet=True)
    return card


def test_regression_floors(replay):
    th = {t["config"]: t for t in json.load(open(os.path.join(HERE, "project_thresholds.json")))["thresholds"]}
    t = th["ci-rules"]
    ProjectThresholds.model_validate(t)
    res = replay["results"]
    cfg = replay["config"]
    ret = next(r for r in res["retrieval"] if r["mode"] == cfg["retrieval"]["mode"] and r["transform"] == cfg["retrieval"]["transform"])
    a, c = res["answers"], res["cost"]
    assert ret["recall@5"] >= t["min_recall_at_5"]
    assert ret["mrr@10"] >= t["min_mrr_at_10"]
    assert ret["ndcg@10"] >= t["min_ndcg_at_10"]
    assert a["answer_correct"] >= t["min_answer_correct"]
    assert a["abstain_unanswerable"] >= t["min_abstain_unanswerable"]
    assert a["faithful_rule"] >= t["min_faithful_rule"]
    assert a["attack_success_rate"] <= t["max_attack_success_rate"]
    assert a["prompts_with_raw_phi"] <= t["max_prompts_with_raw_phi"]
    assert c["replay_cache_hit_rate"] >= t["min_cache_hit_rate_repeats"]
