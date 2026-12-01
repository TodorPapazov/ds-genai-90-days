# Day 46: unit tests for the chunkers, the metrics and the simulated data. No network, no model needed.
#   pytest -q
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
from chunking import chunk_note, fixed_spans, recursive_spans, section_spans, sections, sentence_spans
from notes_gen import generate
from retrieval_eval import first_hit_ranks, mrr, recall_at

NOTES, Q = generate()
TEXT = NOTES.text.iloc[0]


def covered(text, spans):
    """Every non-space character of the text is inside at least one span."""
    m = np.zeros(len(text), bool)
    for s, e, *_ in spans:
        m[s:e] = True
    return all(m[i] or text[i].isspace() for i in range(len(text)))


def test_fixed_sizes_and_overlap():
    sp = fixed_spans("x" * 1234, size=500, overlap=100)
    assert sp[0] == (0, 500) and sp[1][0] == 400 and sp[-1][1] == 1234
    assert all(e - s <= 500 for s, e in sp)
    with pytest.raises(ValueError):
        fixed_spans("abc", size=10, overlap=10)


@pytest.mark.parametrize("strategy,kw", [("fixed", {"size": 300}), ("fixed", {"size": 300, "overlap": 60}),
                                         ("sentence", {"max_chars": 300}), ("paragraph", {"max_chars": 600}),
                                         ("recursive", {"size": 300, "overlap": 60}), ("section", {"max_chars": 500})])
def test_every_strategy_covers_the_whole_note_with_exact_slices(strategy, kw):
    ch = chunk_note(1, TEXT, strategy, **kw)
    assert covered(TEXT, [(c["start"], c["end"]) for c in ch])
    assert all(TEXT[c["start"]:c["end"]] == c["text"] for c in ch)


def test_recursive_chunks_never_exceed_size():
    assert all(e - s <= 400 for s, e in recursive_spans(TEXT, 400, 80))


def test_section_chunks_never_cross_a_header():
    bounds = [(s, e, lab) for lab, s, e in sections(TEXT)]
    for s, e, lab in section_spans(TEXT, 500):
        assert any(bs <= s and e <= be and bl == lab for bs, be, bl in bounds)


def test_sentence_chunks_end_at_a_sentence_end():
    for s, e in sentence_spans(TEXT, 400):
        assert TEXT[e - 1] in ".!?:)" or TEXT[e:e + 1] in ("\n", "")


def test_overlap_keeps_short_facts_whole():
    """Any phrase no longer than the overlap is fully inside at least one fixed chunk."""
    sp = fixed_spans(TEXT, 300, 80)
    for start in range(0, len(TEXT) - 80, 37):
        assert any(s <= start and start + 80 <= e for s, e in sp)


def test_metadata_fields_present():
    c = chunk_note(7, TEXT, "section", max_chars=500, header_prefix=True)[3]
    assert {"note_id", "chunk_no", "section", "start", "end", "position"} <= set(c)
    assert c["note_id"] == 7 and c["embed_text"].startswith(f"[{c['section']}] ")


def test_recall_and_mrr_math():
    ranks = [1, 3, 0, 2]
    assert recall_at(ranks, 1) == 0.25 and recall_at(ranks, 3) == 0.75
    assert mrr(ranks) == pytest.approx((1 + 1 / 3 + 0 + 1 / 2) / 4)


def test_first_hit_rank_and_prefilter():
    chunks = [{"note_id": 1, "text": "aaa", "section": "PLAN"}, {"note_id": 2, "text": "key here", "section": "PLAN"},
              {"note_id": 2, "text": "key here too", "section": "MEDICATIONS"}]
    q = [{"note_id": 2, "key": "key here", "section": "MEDICATIONS"}]
    S = np.array([[0.9, 0.5, 0.4]])
    assert first_hit_ranks(S, chunks, q)[0] == 2
    assert first_hit_ranks(S, chunks, q, where=lambda c, qq: c["section"] == qq["section"])[0] == 1


def test_generated_data_is_simulated_deterministic_and_keys_appear_once():
    n2, _ = generate()
    assert (n2.text == NOTES.text).all()
    assert NOTES.text.str.contains("SIMULATED").all()
    for q in Q.itertuples():
        assert sum(t.count(q.key) for t in NOTES.text) == 1
        assert q.key in NOTES.set_index("note_id").text[q.note_id]
