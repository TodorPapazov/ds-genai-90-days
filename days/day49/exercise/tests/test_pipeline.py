# Day 49: unit tests for the config schema, the structured filter, the metrics, plus REGRESSION tests that rerun the
# frozen configs and fail if recall@5, MRR, nDCG, LLM calls or p95 latency cross the floors in regression_thresholds.json.
# No network, no key.   pytest -q   (the MiniLM regression test is skipped if sentence-transformers is not installed)
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
from pydantic import ValidationError
import pipeline as P
from eval_harness import evaluate, failure_reason, ndcg_at_k, summarize
from pipeline_config import PipelineCard, PipelineConfig, QueryFilter, Thresholds
from queries_gen import build

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FROZEN = json.load(open(os.path.join(HERE, "regression_thresholds.json")))


# ---- config schema ---------------------------------------------------------------------------------------------
def test_config_defaults_and_llm_tasks():
    c = PipelineConfig(name="x", filter={"enabled": True}, transform={"mode": "multi"})
    assert c.chunking.strategy == "section" and c.retrieval.rrf_k == 60 and c.top_k == 10
    assert c.llm_tasks() == ["filter", "multi"]


@pytest.mark.parametrize("bad", [
    {"name": "x", "rerank": {"mode": "lexical", "candiates": 20}},          # typo -> extra key forbidden
    {"name": "x", "rerank": {"mode": "lexical", "candidates": 5}},          # pool smaller than top_k
    {"name": "x", "retrieval": {"bm25": False, "dense": False}},           # no retrieval leg
    {"name": "x", "transform": {"mode": "hyde2"}},                          # unknown option
    {"name": "Full Pipeline"},                                              # name pattern
    {"name": "x", "chunking": {"strategy": "fixed", "max_chars": 300, "overlap": 300}},
])
def test_bad_configs_fail_loudly(bad):
    with pytest.raises(ValidationError):
        PipelineConfig.model_validate(bad)


# ---- structured filter -----------------------------------------------------------------------------------------
def test_query_filter_tidies_and_fails_open():
    assert P.parse_filter('{"dx": "Heart Failure", "section": "follow up"}')[0] == QueryFilter(dx="heart_failure", section="FOLLOW_UP")
    assert P.parse_filter('{"dx": "cardiac"}') == (QueryFilter(), False)          # not an allowed value -> no filter
    assert P.parse_filter("Sure! It is a stroke.") == (QueryFilter(), False)       # no JSON at all -> no filter
    assert P.parse_filter('{"dx": null, "extra": 1}') == (QueryFilter(), True)     # null is a valid "do not filter"


def test_mock_filter_earliest_diagnosis_wins():
    m = P.MockPipelineLLM()
    assert json.loads(m.answer("filter", "CVA 30d event monitor r/o AF"))["dx"] == "stroke"
    assert json.loads(m.answer("filter", "lactate 4.8"))["dx"] is None
    assert json.loads(m.answer("filter", "PNA f/u CXR 6 wk")) == {"dx": "pneumonia", "section": "FOLLOW_UP"}


# ---- metrics ---------------------------------------------------------------------------------------------------
def test_ndcg():
    assert ndcg_at_k([1, 0, 0], 1) == pytest.approx(1.0)
    assert ndcg_at_k([0, 1, 0], 1) == pytest.approx(1 / np.log2(3))
    assert ndcg_at_k([0, 1, 1], 2) == pytest.approx((1 / np.log2(3) + 1 / np.log2(4)) / (1 + 1 / np.log2(3)))
    assert ndcg_at_k([0, 0], 0) == 0.0                                            # fact split by chunking: nothing to find


def test_failure_buckets():
    base = {"n_relevant": 1, "filter_dx": None, "true_dx": "copd", "pre_rerank_rank": 0, "rank": 0, "top1_note": 3, "note_id": 3}
    assert failure_reason({**base, "n_relevant": 0}, True).startswith("no chunk")
    assert failure_reason({**base, "filter_dx": "afib"}, True).startswith("filter picked afib")
    assert failure_reason({**base, "pre_rerank_rank": 2}, True) == "reranker pushed it down"
    assert failure_reason(base, True) == "right note, wrong chunk ranked first"
    assert failure_reason({**base, "top1_note": 9}, True) == "other patients' chunks ranked higher"


def test_pipeline_card_on_disk_is_valid():
    card = PipelineCard.model_validate_json(open(os.path.join(HERE, "pipeline_card.json")).read())
    assert card.data["simulated"] is True and card.thresholds.config == card.config.name


# ---- regression: rerun the frozen configs, compare with the floors ---------------------------------------------
@pytest.fixture(scope="module")
def data():
    notes, q = build()
    return notes, q.to_dict("records")


def run_frozen(name, data, **override):
    notes, queries = data
    d = json.loads(json.dumps(FROZEN["configs"][name]))
    for k, v in override.items():
        d[k].update(v)
    cfg = PipelineConfig.model_validate(d)
    res = P.Resources(notes, P.MockPipelineLLM())
    return summarize(evaluate(cfg, res, queries))


def check(s, th):
    assert s["recall@5"] >= th.min_recall_at_5, f"recall@5 {s['recall@5']:.3f} < {th.min_recall_at_5}"
    assert s["mrr@10"] >= th.min_mrr_at_10, f"MRR {s['mrr@10']:.3f} < {th.min_mrr_at_10}"
    assert s["ndcg@10"] >= th.min_ndcg_at_10, f"nDCG@10 {s['ndcg@10']:.3f} < {th.min_ndcg_at_10}"
    assert s["llm_calls"] <= th.max_llm_calls_per_query, f"LLM calls {s['llm_calls']:.2f} > {th.max_llm_calls_per_query}"
    assert s["p95_ms"] <= th.max_p95_ms, f"p95 {s['p95_ms']:.0f} ms > {th.max_p95_ms}"


THS = {t["config"]: Thresholds.model_validate(t) for t in FROZEN["thresholds"]}
CI = "ci-numpy"
SHIP = next(n for n in FROZEN["configs"] if n != CI)


def test_regression_ci_numpy(data):
    check(run_frozen(CI, data), THS[CI])


def test_guard_catches_a_drop(data):
    """Turn BM25 off in the CI config: the floors must FAIL. A guard that never fails guards nothing."""
    s = run_frozen(CI, data, retrieval={"bm25": False})
    with pytest.raises(AssertionError):
        check(s, THS[CI])


def test_regression_shipped_config(data):
    pytest.importorskip("sentence_transformers")
    check(run_frozen(SHIP, data), THS[SHIP])
