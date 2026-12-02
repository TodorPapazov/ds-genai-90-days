# Day 47: unit tests for BM25, score normalization, blending, RRF, reranking and the query set. No network, no model.
#   pytest -q
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
import hybrid as H
from queries_gen import KEYWORD, build

DOCS = ["furosemide 40 mg twice daily for leg swelling",
        "lactate peaked at 4.8 then cleared",
        "the patient walked in the hallway with nursing and the patient ate lunch",
        "furosemide furosemide furosemide furosemide furosemide"]


def test_tokens_keep_decimals_and_drop_stopwords():
    assert H.bm25_tokens("Lactate peaked at 4.8 in the ICU") == ["lactate", "peaked", "4.8", "icu"]
    assert H.bm25_tokens("units") == ["unit"] and H.bm25_tokens("glass") == ["glass"]


def test_idf_formula_and_rare_terms_weigh_more():
    bm = H.BM25().fit(DOCS)
    N, n = 4, 2  # 'furosemide' is in 2 of 4 docs
    assert bm.idf["furosemide"] == pytest.approx(math.log(1 + (N - n + 0.5) / (n + 0.5)))
    assert bm.idf["lactate"] > bm.idf["furosemide"] > 0


def test_bm25_finds_exact_term_and_unknown_words_score_zero():
    bm = H.BM25().fit(DOCS)
    assert int(np.argmax(bm.score("lactate 4.8"))) == 1
    assert np.all(bm.score("tenecteplase") == 0)


def test_term_frequency_saturates():
    bm = H.BM25(k1=1.2, b=0.0).fit(DOCS)
    s = bm.score("furosemide")
    one = bm.idf["furosemide"] * 1 * 2.2 / (1 + 1.2)
    assert s[0] == pytest.approx(one)
    assert one < s[3] < bm.idf["furosemide"] * 2.2  # 5 copies score more than 1, but never more than idf * (k1 + 1)


def test_length_normalization_b():
    docs = ["aphasia", "aphasia " + "filler " * 30]
    s_b = H.BM25(b=0.75).fit(docs).score("aphasia")
    s_0 = H.BM25(b=0.0).fit(docs).score("aphasia")
    assert s_b[0] > s_b[1] and s_0[0] == pytest.approx(s_0[1])


def test_minmax_and_zscore():
    S = np.array([[2.0, 4.0, 6.0], [5.0, 5.0, 5.0]])
    assert np.allclose(H.minmax(S), [[0, .5, 1], [0, 0, 0]])
    Z = H.zscore(S)
    assert np.allclose(Z[0].mean(), 0) and np.allclose(Z[0].std(), 1) and np.all(Z[1] == 0)


def test_blend_endpoints_match_single_lists():
    rng = np.random.default_rng(0)
    D, K = rng.normal(size=(3, 9)), rng.exponential(size=(3, 9)) * 10
    assert np.array_equal(np.argsort(-H.blend(D, K, 1.0), 1), np.argsort(-D, 1))
    assert np.array_equal(np.argsort(-H.blend(D, K, 0.0), 1), np.argsort(-K, 1))


def test_ranks_of():
    assert H.ranks_of(np.array([0.1, 0.9, 0.5])).tolist() == [[3, 1, 2]]


def test_rrf_by_hand():
    A = np.array([[3.0, 2.0, 1.0]])   # ranks 1, 2, 3
    B = np.array([[1.0, 3.0, 2.0]])   # ranks 3, 1, 2
    F = H.rrf(A, B, k=60)
    assert F[0, 0] == pytest.approx(1 / 61 + 1 / 63)
    assert F[0, 1] == pytest.approx(1 / 62 + 1 / 61)
    assert int(np.argmax(F)) == 1     # second in one list and first in the other beats first and last
    assert H.rrf(A, B, k=60, top=1)[0, 2] == 0


def test_rrf_ignores_score_scale():
    rng = np.random.default_rng(1)
    A, B = rng.normal(size=(2, 7)), rng.normal(size=(2, 7))
    assert np.allclose(H.rrf(A, B), H.rrf(A * 1000, B + 50))


def test_lexical_rerank_and_rerank_order():
    s = H.lexical_rerank("hold metformin contrast", ["metformin was held after CT contrast", "lunch was served",
                                                     "hold metformin for contrast"])
    assert s[2] > s[0] > s[1] == 0
    assert H.rerank([7, 8, 9], [0.1, 0.9, 0.5]).tolist() == [8, 9, 7]


def test_query_set():
    notes, q = build()
    assert len(q) == 84 and (q.qtype == "keyword").sum() == 42 == len(KEYWORD)
    assert q.groupby("fact_id").size().eq(2).all()
    text = notes.set_index("note_id").text
    for r in q.itertuples():
        assert r.key in text[r.note_id]          # every planted fact is really in its note
    for r in q[q.qtype == "keyword"].itertuples():
        assert set(H.bm25_tokens(r.query)) & set(H.bm25_tokens(r.key))  # keyword queries share a term with the fact
