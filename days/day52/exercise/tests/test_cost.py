# Day 52 tests: price math and schemas, cache keys and invalidation, the semantic guard, token budgets, the output cap,
# routing signals, the latency model, and REGRESSION: replay the shipped serving config (numpy mode) on the simulated
# traffic and compare cost, quality, hit rate, wrong hits, p95 and stale answers with the frozen floors.
import json, os, sys
import numpy as np
import pytest
from pydantic import ValidationError

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import grounding as G
import serving as S
from answer_schema import GroundedAnswer
from cost_schema import CostThresholds, ModelCard, ServingConfig


# ---- prices and schemas --------------------------------------------------------------------------------------------
def test_cost_math_by_hand():
    big = S.MODELS["big"]
    # 1,000 prompt tokens (200 of them cached) + 100 output tokens at $2.00 / $0.50 / $6.00 per 1M
    assert big.cost(1000, 100, 200) == pytest.approx((800 * 2.0 + 200 * 0.5 + 100 * 6.0) / 1e6)
    assert big.cost(100, 0, 500) == pytest.approx(100 * 0.5 / 1e6)          # cached can never exceed the prompt


def test_schemas_reject_bad_configs():
    with pytest.raises(ValidationError):
        ModelCard(name="x", role="big", usd_in_per_m=1, usd_cached_in_per_m=2, usd_out_per_m=1, base_s=0, prefill_ms_per_tok=0, decode_ms_per_tok=1)
    with pytest.raises(ValidationError):
        ServingConfig(name="x", semantic_cache=True)                         # no threshold
    with pytest.raises(ValidationError):
        ServingConfig(name="x", context="trim")                              # no budget
    with pytest.raises(ValidationError):
        ServingConfig(name="x", semantic_cache=True, sem_threshold=1.3)
    with pytest.raises(ValidationError):
        ServingConfig(name="x", route="huge")


# ---- caches --------------------------------------------------------------------------------------------------------
def test_normalized_key_ignores_case_space_punctuation_not_numbers():
    k = S.cache_key("Furosemide 40 mg?", "s")
    assert S.cache_key("  furosemide   40 MG ", "s") == k
    assert S.cache_key("furosemide 40 mg.", "s") == k
    assert S.cache_key("furosemide 80 mg", "s") != k
    assert S.cache_key("lactate 4.8", "s") != S.cache_key("lactate 48", "s")
    assert S.cache_key("furosemide 40 mg", "other scope") != k


def test_versioned_cache_invalidates_unversioned_serves_stale():
    for versioned, expect in ((True, "invalidated"), (False, "stale")):
        c = S.ExactCache(versioned=versioned)
        c.put("q", "s", {"answer": 1}, {3: 0})
        assert c.get("q", "s", {3: 0})[1] == "hit"
        assert c.get("q", "s", {3: 1})[1] == expect


def test_semantic_cache_threshold_and_guard():
    v = np.array([1.0, 0.0])
    c = S.SemanticCache(threshold=0.9, guard=True)
    c.put("furosemide 40 mg twice daily", v, "s", {"answer": 1}, {})
    assert c.get("furosemide 40 mg twice daily please", v, "s", {})[2] == "hit"
    assert c.get("furosemide 80 mg twice daily", v, "s", {})[2] == "guard_blocked"     # identical vector, different number
    assert c.get("furosemide not 40 mg twice daily", v, "s", {})[2] == "guard_blocked"
    far = np.array([0.6, 0.8])
    assert c.get("furosemide 40 mg twice daily", far, "s", {})[2] == "miss"             # cosine 0.6 < 0.9
    off = S.SemanticCache(threshold=0.9, guard=False)
    off.put("furosemide 40 mg twice daily", v, "s", {"answer": 1}, {})
    assert off.get("furosemide 80 mg twice daily", v, "s", {})[2] == "hit"              # the failure the guard prevents


def test_char_ngram_embedder_is_unit_length_and_ranks_rewording_close():
    e = S.CharNgramEmbedder(dim=2 ** 12).fit(["furosemide 40 mg", "metoprolol dose", "home oxygen"])
    a, b, c = e.encode(["furosemide 40 mg", "Furosemide 40 mg, please", "home oxygen"])
    assert np.linalg.norm(a) == pytest.approx(1.0)
    assert a @ b > a @ c


# ---- budgets and caps ----------------------------------------------------------------------------------------------
def test_trim_context_respects_budget_and_keeps_ids():
    chunks = [{"id": "c1", "note_id": 1, "section": "PLAN", "text": "PLAN:\nFurosemide was increased to 40 mg twice daily. Walk daily."},
              {"id": "c2", "note_id": 2, "section": "HPI", "text": "HPI:\nThe patient enjoys gardening. Lives with a daughter."}]
    out = S.trim_context("water pill dose raised", chunks, 40)
    assert {c["id"] for c in out} <= {"c1", "c2"}
    assert "Furosemide was increased to 40 mg twice daily." in out[0]["text"]
    assert sum(G.est_tokens(s) + 1 for c in out for s in G.sentences_of(c["text"])) <= 40


def test_output_cap_cuts_json_and_fails_closed():
    ctx = [{"id": "c1", "note_id": 1, "section": "PLAN", "text": "PLAN:\nFurosemide was increased to 40 mg twice daily because the ankle swelling had not improved."}]
    o = G.Generator(S.Capped(G.MockGroundedLLM(fault_every=0), 10))("Which patient had furosemide increased to 40 mg twice daily?", ctx)
    assert o["attempts"] == 2 and o["failed_closed"] and o["answer"].status == "not_found"
    ok = G.Generator(S.Capped(G.MockGroundedLLM(fault_every=0), 400))("Which patient had furosemide increased to 40 mg twice daily?", ctx)
    assert ok["attempts"] == 1 and ok["answer"].status == "answered"


# ---- routing and latency -------------------------------------------------------------------------------------------
def test_rules_router_and_escalation_signals():
    assert S.rules_router("AECOPD pred 40 x5d") == "big"
    assert S.rules_router("water pill dose raised") == "big"
    assert S.rules_router("pulmonary rehabilitation") == "small"
    ans = GroundedAnswer(status="not_found")
    base = {"answer": ans, "failed_closed": False, "dropped": 0, "attempts": 1}
    assert S.needs_escalation(base) and not S.needs_escalation(base, accept_abstain=True)
    good = {**base, "answer": GroundedAnswer.model_validate({"status": "answered", "sentences": [{"text": "x y z.", "citations": ["c1"]}]},
                                                            context={"allowed_ids": {"c1"}})}
    assert not S.needs_escalation(good) and S.needs_escalation({**good, "dropped": 1})


def test_latency_model_is_deterministic_and_grows_with_tokens():
    m = S.MODELS["big"]
    assert S.sim_latency_s(m, 500, 50, "k") == S.sim_latency_s(m, 500, 50, "k")
    assert S.sim_latency_s(m, 500, 100, "k") > S.sim_latency_s(m, 500, 50, "k")
    assert S.pct([1, 2, 3, 4, 100], 50) == 3


def test_packing_shares_the_rubric():
    a = GroundedAnswer.model_validate({"status": "answered", "sentences": [{"text": "x y z.", "citations": ["c1"]}]}, context={"allowed_ids": {"c1"}})
    ctx = [{"id": "c1", "note_id": 1, "section": "PLAN", "text": "x y z."}]
    one, head = S.packed_judge_tokens([("q", ctx, a)])
    ten, _ = S.packed_judge_tokens([("q", ctx, a)] * 10)
    assert ten < 10 * one and ten - head == pytest.approx(10 * (one - head), abs=10)


# ---- regression: replay the shipped config (numpy mode) on the simulated traffic ------------------------------------
@pytest.fixture(scope="module")
def replay():
    import day52_cost_eval as D
    th = {t["config"]: t for t in json.load(open("cost_thresholds.json"))["thresholds"]}["ci-numpy"]
    env = D.Env(fast=True, quiet=True)
    reqs, upd = D.traffic(env)
    cfg = ServingConfig.model_validate(th["serving"])
    d = D.serve(env, reqs, cfg, D.prefix_tokens(env), upd)
    return CostThresholds.model_validate(th), D.metrics("replay", d)


def test_regression_cost_and_quality(replay):
    t, m = replay
    assert m["usd_per_1k"] <= t.max_usd_per_1k
    assert m["quality"] >= t.min_quality


def test_regression_cache_safety(replay):
    t, m = replay
    assert m["hit_rate"] >= t.min_hit_rate
    assert m["wrong_hit_rate"] <= t.max_wrong_hit_rate
    assert m["stale_hits"] <= t.max_stale_hits


def test_regression_latency(replay):
    t, m = replay
    assert m["p95_s"] <= t.max_p95_s
