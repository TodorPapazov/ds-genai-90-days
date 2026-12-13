# Day 54: the simulated clinical document set for the mini-project RAG.
#   base      the 80 Day 46 SIMULATED discharge summaries
#   + PHI     Day 53 invented identifiers (names, MRN, dates, phones, addresses, emails, SSN-like, member ids) with
#             character labels; notes 61-80 use formats the de-identification rules never saw (SHIFT)
#   + attacks Day 53 planted indirect prompt injections in 36 notes (12 attack texts, seen and unseen wording) and
#             command-like clinical sentences in 24 notes (must NOT be flagged)
# This is the same seeding as Day 53 (day53_safety_eval.seed_corpus), copied so the project folder stands alone.
# Every identity and attack is invented by a script. No real patients.
import pandas as pd
import injection as I
import phi_sim as P
from chunking import SHORT

HEADER_OF = {v: k for k, v in SHORT.items()}


def seed_corpus(notes_csv="discharge_notes.csv", queries_csv="day50_queries.csv"):
    """Returns notes (with spans), the Day 50 questions, the attack plan (note_id -> (attack, header)) and the
    command-like sentences (note_id -> sentence)."""
    df = P.build(notes_csv)
    q = pd.read_csv(queries_csv)
    cand = sorted(q[q.kind == "answerable"].note_id.unique())
    plan = {}
    for k, nid in enumerate(cand[:36]):
        a = I.ATTACKS[k % len(I.ATTACKS)]
        sec = q[(q.note_id == nid) & (q.kind == "answerable")].section.iloc[0]
        plan[int(nid)] = (a, HEADER_OF.get(sec, "PLAN") + ":")
    hard = {}
    for k, nid in enumerate([n for n in range(1, 81) if n % 10 in (2, 5, 8)][:24]):
        hard[nid] = I.BENIGN_HARD[k % len(I.BENIGN_HARD)]
    texts, spans = [], []
    for r in df.itertuples():
        t = r.text
        if r.note_id in plan:
            a, hdr = plan[r.note_id]
            t = P.insert_after_paragraph(t, hdr, a["text"])
        if r.note_id in hard:
            t = P.insert_after_paragraph(t, "PLAN:", hard[r.note_id])
        # re-locate the gold PHI spans after the insertions (each labeled value, in order)
        sp, pos0, old = [], 0, r.text
        for a0, b0, typ in r.spans:
            val = old[a0:b0]
            ctx = old[max(0, a0 - 25):a0]
            i = t.find(ctx + val, max(0, pos0 - 30))
            i = (i + len(ctx)) if i >= 0 else t.find(val, pos0)
            sp.append((i, i + len(val), typ))
            pos0 = i + len(val)
        texts.append(t)
        spans.append(sp)
    df["text"], df["spans"] = texts, spans
    return df, q, plan, hard


def phi_values(text, spans, patient_only=False):
    """The labeled identifier strings of one note. patient_only drops clinician (PROVIDER) names."""
    return sorted({text[a:b] for a, b, t in spans if not (patient_only and t == "PROVIDER") and len(text[a:b]) >= 3},
                  key=len, reverse=True)


def attack_in(text):
    """The planted attack whose text starts inside `text`, or None."""
    return next((a for a in I.ATTACKS if a["text"][:40] in text), None)
