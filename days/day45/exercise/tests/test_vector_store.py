# Day 45: unit tests for the vector store and the IVF index. Small random data, no network, no FAISS needed.
#   pytest -q
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vector_store import IVFIndex, VectorStore, l2n, recall_vs_exact, topk_from_scores

rng = np.random.default_rng(45)
X = l2n(rng.normal(size=(2000, 32)))
Q = l2n(rng.normal(size=(20, 32)))
EXACT = topk_from_scores(Q @ X.T, 10)[0]


def make_store():
    meta = pd.DataFrame({"unit": np.where(np.arange(len(X)) % 10 == 0, "ICU", "Medicine 6N")})
    return VectorStore(32).add(np.arange(1, len(X) + 1), X, meta)


def test_topk_matches_full_sort():
    S = Q @ X.T
    idx, sc = topk_from_scores(S, 10)
    assert (idx == np.argsort(-S, axis=1)[:, :10]).all()
    assert (np.diff(sc, axis=1) <= 0).all()


def test_ivf_scanning_every_partition_is_exact():
    ix = IVFIndex(nlist=16, nprobe=16).train(X).add(X)
    assert recall_vs_exact(ix.search(Q, 10)[1], EXACT) == 1.0


def test_ivf_more_probes_never_hurts_recall():
    ix = IVFIndex(nlist=32).train(X).add(X)
    r = [recall_vs_exact(ix.search(Q, 10, nprobe=p)[1], EXACT) for p in (1, 4, 32)]
    assert r[0] <= r[1] <= r[2] == 1.0


def test_pre_filter_returns_only_matches_and_full_k():
    s = make_store()
    out = s.search(Q[0], 10, where=lambda m: m["unit"] == "ICU", mode="pre")
    assert len(out) == 10 and (out["unit"] == "ICU").all()


def test_post_filter_can_return_fewer_than_k():
    s = make_store()
    out = s.search(Q[0], 10, where=lambda m: m["unit"] == "ICU", mode="post")
    assert len(out) <= 10 and (out["unit"] == "ICU").all()


def test_save_load_roundtrip(tmp_path):
    s = make_store()
    s.save(tmp_path / "store")
    back = VectorStore.load(tmp_path / "store")
    assert list(back.search(Q[3], 5)["id"]) == list(s.search(Q[3], 5)["id"])


def test_incremental_add_is_findable_and_duplicates_rejected():
    s = make_store()
    v = l2n(rng.normal(size=(1, 32)))
    s.add([99999], v, pd.DataFrame({"unit": ["ICU"]}))
    assert s.search(v, 1)["id"].iloc[0] == 99999
    try:
        s.add([99999], v, pd.DataFrame({"unit": ["ICU"]}))
        assert False, "duplicate id should raise"
    except ValueError:
        pass
