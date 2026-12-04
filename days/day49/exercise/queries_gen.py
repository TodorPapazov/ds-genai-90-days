# Day 48 (reused on Day 49 unchanged except the CSV name): three kinds of questions over the SAME 80 simulated discharge summaries (notes_gen.py from Day 46).
#   semantic  the 42 Day 46 queries: plain-language paraphrases ("water pill dose raised") that share few words with the note
#   keyword   the 42 Day 47 searches: exact drug names, lab values, rare terms ("furosemide 40 mg", "lactate 4.8")
#   abbrev    42 NEW clinician shorthand searches for the same facts ("CHF pt w/ SOB, lasix incr to 40 BID"):
#             abbreviations, brand names and compact units, the way notes are often searched by clinicians and coders
# Each query targets one planted fact (fact_id), so the relevance rule is unchanged from Day 46: right note AND the
# whole key phrase inside the retrieved chunk.
#   python queries_gen.py   -> discharge_notes.csv, day49_queries.csv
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

ABBREV = [
    "CHF pt w/ SOB, lasix incr to 40 BID", "CHF exac after high Na meal", "COPD pt referred to pulm rehab 3x/wk",
    "CAP sputum cx strep pneumo sens to CTX", "PCN allergy, hives", "septic shock peak lactate",
    "pyelo, repeat UCx 1 wk", "DKA pt lantus 22u qHS", "DM1 ran out of insulin PTA", "L MCA CVA w/ expressive aphasia",
    "CVA SLP swallow re-eval before thin liq", "AFib pt ASA d/c'd, bleeding risk on DOAC", "hip fx s/p hemiarthroplasty HD2",
    "staples out ortho clinic 14d", "HF call clinic if wt gain >3 lb/day", "AECOPD pred 40 x5d", "COPD hx tob, quit date",
    "PNA w/ small parapneumonic eff", "sepsis pip-tazo narrowed to CTX after BCx", "DKA AG closed", "CGM training f/u",
    "CVA TNK in ED, time from sx onset", "AF DCCV 200J", "r/o OSA, needs PSG", "OP on fosamax since 2021",
    "fall risk, home safety: rugs", "HFrEF ACEi to ARNI 36h washout", "AECOPD hypercapnia BiPAP hrs",
    "PNA hx cruise travel", "PNA f/u CXR 6 wk", "AKI Cr peak 2.9, baseline 1.0", "new DM wt loss, polydipsia",
    "minor CVA DAPT plavix 21d", "CVA 30d event monitor r/o AF", "amio thyroid tox", "post-op delirium s/p hip fx",
    "CHF 2g Na diet", "COPD started LAMA spiriva", "aspiration PNA w/ dysphagia", "NH resident AMS, fever",
    "DM2 hold metformin 48h post CT contrast", "CVA w/ vertigo, unsteady gait",
]


def build():
    notes, q = generate()
    assert len(q) == len(KEYWORD) == len(ABBREV), (len(q), len(KEYWORD), len(ABBREV))
    sem = q.assign(fact_id=q.qid, qtype="semantic")
    kw = q.assign(fact_id=q.qid, qtype="keyword", query=KEYWORD)
    ab = q.assign(fact_id=q.qid, qtype="abbrev", query=ABBREV)
    allq = pd.concat([sem, kw, ab], ignore_index=True)
    allq["qid"] = range(1, len(allq) + 1)
    return notes, allq[["qid", "fact_id", "qtype", "note_id", "section", "key", "query"]]


if __name__ == "__main__":
    notes, q = build()
    notes.to_csv("discharge_notes.csv", index=False)
    q.to_csv("day49_queries.csv", index=False)
    print(f"{len(notes)} notes; {len(q)} queries " + ", ".join(f"{(q.qtype == t).sum()} {t}" for t in ["semantic", "keyword", "abbrev"]))
