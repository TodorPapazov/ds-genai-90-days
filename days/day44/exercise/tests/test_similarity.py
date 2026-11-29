# Day 44: unit tests for the similarity math and the offline embedders. No API calls, no network.
#   pytest -q
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import embedders as E
from similarity import (cosine_scores, dot_scores, euclidean_dist, l2_normalize, precision_at_k,
                        recall_at_k, top_k)


def test_cosine_ignores_length():
    a, b = np.array([[1.0, 2, 0]]), np.array([[2.0, 4, 0]])
    assert np.isclose(cosine_scores(a, b)[0, 0], 1.0)
    assert dot_scores(a, b)[0, 0] == 10.0  # dot grows with length


def test_normalized_dot_equals_cosine_and_euclid_identity():
    rng = np.random.default_rng(44)
    X = l2_normalize(rng.normal(size=(6, 16)))
    assert np.allclose(X @ X.T, cosine_scores(X, X))
    assert np.allclose(euclidean_dist(X, X) ** 2, 2 - 2 * (X @ X.T), atol=1e-9)


def test_same_ranking_after_normalizing():
    rng = np.random.default_rng(7)
    Q, D = l2_normalize(rng.normal(size=(4, 8))), l2_normalize(rng.normal(size=(30, 8)))
    a, _ = top_k(Q, D, 5, "cosine"); b, _ = top_k(Q, D, 5, "dot"); c, _ = top_k(Q, D, 5, "euclidean")
    assert (a == b).all() and (a == c).all()


def test_top_k_sorted_and_excludes_self():
    X = l2_normalize(np.eye(3) + 0.1)
    idx, sc = top_k(X, X, 2, exclude_self=True)
    assert all(i not in row for i, row in enumerate(idx))
    assert (np.diff(sc, axis=1) <= 0).all()


def test_precision_recall_hand_example():
    got, rel = [3, 9, 1, 7, 5], {1, 2, 3, 4, 5}
    assert precision_at_k(got, rel, 1) == 1.0
    assert precision_at_k(got, rel, 5) == 0.6
    assert recall_at_k(got, rel, 3) == 0.4


def test_hash_embedder_is_deterministic_and_unit_length():
    e = E.HashEmbedder()
    a, b = e.embed(["CHF exacerbation"]), e.embed(["CHF exacerbation"])
    assert np.array_equal(a, b) and np.isclose(np.linalg.norm(a), 1.0)


def test_tfidf_drops_unknown_words():
    e = E.TfidfEmbedder().fit(["heart failure diuretics", "hip replacement walker"])
    v = e.embed(["zebra"])
    assert v.shape == (1, len(e.vocab)) and not v.any()  # a word it never saw gives an all-zero vector
