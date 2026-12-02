# Day 47: two kinds of questions over the SAME 80 simulated discharge summaries (notes_gen.py from Day 46).
#   semantic  the 42 Day 46 queries: plain-language paraphrases ("water pill dose raised") that share few words with the note
#   keyword   42 short searches written for this lesson, the way a clinician or analyst types into a search box:
#             exact drug names, lab values, rare terms ("furosemide 40 mg", "lactate 4.8", "tenecteplase")
# Each keyword query targets the same planted fact as the semantic query with the same fact_id, so the relevance rule
# is unchanged: right note AND the whole key phrase inside the retrieved chunk.
#   python queries_gen.py   -> discharge_notes.csv, hybrid_queries.csv
import pandas as pd
from notes_gen import generate

KEYWORD = [
    "furosemide 40 mg", "salty soup reunion", "pulmonary rehabilitation", "streptococcus pneumoniae ceftriaxone",
    "penicillin hives", "lactate 4.8", "repeat urine culture", "glargine 22 units", "ran out of insulin",
    "expressive aphasia", "swallow re-evaluation thin liquids", "aspirin stopped bleeding risk", "hemiarthroplasty",
    "staple removal 14 days", "weight gain 3 pounds", "prednisone 40 mg 5 days", "quit smoking March 2026",
    "parapneumonic effusion", "piperacillin-tazobactam", "anion gap 11", "continuous glucose monitor", "tenecteplase",
    "cardioverted 200 joules", "obstructive sleep apnea", "alendronate osteoporosis", "loose rugs",
    "lisinopril 36 hour washout", "BiPAP 18 hours", "cruise Bahamas", "chest X-ray 6 weeks", "creatinine 2.9",
    "15 pound weight loss thirst", "clopidogrel 21 days", "30 day heart rhythm monitor", "amiodarone thyroid",
    "postoperative delirium", "2 gram sodium diet", "tiotropium", "aspiration pneumonia dysphagia", "fever 102.4",
    "hold metformin CT contrast", "vertigo unsteady gait",
]


def build():
    notes, q = generate()
    assert len(q) == len(KEYWORD), (len(q), len(KEYWORD))
    sem = q.assign(fact_id=q.qid, qtype="semantic")
    kw = q.assign(fact_id=q.qid, qtype="keyword", query=KEYWORD)
    allq = pd.concat([sem, kw], ignore_index=True)
    allq["qid"] = range(1, len(allq) + 1)
    return notes, allq[["qid", "fact_id", "qtype", "note_id", "section", "key", "query"]]


if __name__ == "__main__":
    notes, q = build()
    notes.to_csv("discharge_notes.csv", index=False)
    q.to_csv("hybrid_queries.csv", index=False)
    print(f"{len(notes)} notes; {len(q)} queries ({(q.qtype == 'semantic').sum()} semantic, {(q.qtype == 'keyword').sum()} keyword)")
