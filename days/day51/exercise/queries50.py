# Day 50: the Day 49 question set (126 answerable, one planted fact each) + 36 UNANSWERABLE questions.
# An unanswerable question asks for something that is in NONE of the 80 simulated notes. Each one lists the words
# that would have to appear for it to be answerable, and build() checks that none of them appear in any note, so
# the "not found" label is verified, not assumed. Some are far from the notes (dialysis), some are NEAR MISSES that
# share topic words with real notes (home oxygen for a COPD patient, CPAP for the sleep apnea patient).
#   python queries50.py   -> discharge_notes.csv, day50_queries.csv
import re
import pandas as pd
from queries_gen import build as build49

UNANSWERABLE = [  # (qtype, question, absent patterns)
    ("plain", "Which patient was started on warfarin for a mechanical heart valve?", [r"warfarin", r"mechanical", r"valve"]),
    ("plain", "Who had a kidney transplant and needed tacrolimus levels checked?", [r"transplant", r"tacrolimus"]),
    ("plain", "Which patient goes to dialysis three times a week?", [r"dialysis"]),
    ("plain", "What was the hemoglobin A1c of the patient who ran out of insulin?", [r"a1c"]),
    ("plain", "Which heart failure patient had a pacemaker placed?", [r"pacemaker"]),
    ("plain", "Who received a blood transfusion for low hemoglobin?", [r"transfus"]),
    ("plain", "Which stroke patient had a seizure and was started on levetiracetam?", [r"seizure", r"levetiracetam"]),
    ("plain", "What chemotherapy was the patient receiving for cancer?", [r"chemo", r"cancer"]),
    ("plain", "Which patient was pregnant at the time of admission?", [r"pregnan"]),
    ("plain", "Who was discharged to a skilled nursing facility instead of home?", [r"skilled nursing", r"nursing facility", r"nursing home"]),
    ("plain", "Which patient was intubated in the ICU?", [r"intubat", r"ventilat"]),
    ("plain", "What was the code status, DNR or full code?", [r"code status", r"\bdnr\b", r"full code"]),
    ("plain", "Which patient was referred to hospice care?", [r"hospice"]),
    ("plain", "Who had a colonoscopy during the hospital stay?", [r"colonoscopy"]),
    ("plain", "Which COPD patient was set up with home oxygen?", [r"home oxygen", r"oxygen at home", r"home o2"]),
    ("plain", "Which patient has a shellfish allergy?", [r"shellfish"]),
    ("plain", "Which patient needed a Spanish interpreter?", [r"interpreter", r"spanish"]),
    ("plain", "Who had a cardiac catheterization with a stent?", [r"stent", r"catheteriz"]),
    ("plain", "Which atrial fibrillation patient had a catheter ablation?", [r"ablation"]),
    ("plain", "Does the patient with sleep apnea use CPAP at night?", [r"cpap"]),
    ("plain", "What was the patient's body mass index?", [r"\bbmi\b", r"body mass"]),
    ("plain", "Which patient tested positive for COVID?", [r"covid"]),
    ("plain", "Who was started on a heparin drip for a blood clot?", [r"\bheparin"]),
    ("plain", "Which patient had a feeding tube placed?", [r"feeding tube", r"tube feed", r"peg tube"]),
    ("shorthand", "pt on coumadin, INR goal 2-3", [r"coumadin", r"warfarin", r"\binr\b"]),
    ("shorthand", "ESRD on HD MWF", [r"esrd", r"\bhd\b", r"dialysis"]),
    ("shorthand", "HbA1c for DKA pt", [r"a1c"]),
    ("shorthand", "EtOH w/d, CIWA protocol", [r"etoh", r"ciwa", r"alcohol", r"withdrawal"]),
    ("shorthand", "DNR/DNI status", [r"\bdnr\b", r"\bdni\b"]),
    ("shorthand", "s/p PPM placement", [r"\bppm\b", r"pacemaker"]),
    ("shorthand", "PRBC transfusion for low Hgb", [r"prbc", r"transfus"]),
    ("shorthand", "flu shot given prior to d/c", [r"flu shot", r"vaccin"]),
    ("shorthand", "lithium level for bipolar pt", [r"lithium", r"bipolar"]),
    ("shorthand", "home O2 2L NC for COPD", [r"home o2", r"home oxygen", r"oxygen at home"]),
    ("shorthand", "MRSA nares swab result", [r"mrsa"]),
    ("shorthand", "PICC line placed for IV abx", [r"picc"]),
]


def build():
    notes, q = build49()
    corpus = " ".join(notes.text).lower()
    for _, question, pats in UNANSWERABLE:
        found = [p for p in pats if re.search(p, corpus)]
        assert not found, f"not unanswerable: {question!r} matches {found}"
    q = q.assign(kind="answerable")
    u = pd.DataFrame([{"qid": len(q) + i + 1, "fact_id": 0, "qtype": t, "note_id": 0, "section": "", "key": "", "query": s,
                       "kind": "unanswerable"} for i, (t, s, _) in enumerate(UNANSWERABLE)])
    return notes, pd.concat([q, u], ignore_index=True)


if __name__ == "__main__":
    notes, q = build()
    notes.to_csv("discharge_notes.csv", index=False)
    q.to_csv("day50_queries.csv", index=False)
    print(f"{len(notes)} notes; {len(q)} questions: {(q.kind == 'answerable').sum()} answerable "
          f"(one planted fact each, Day 46 generator), {(q.kind == 'unanswerable').sum()} unanswerable (absence checked in all notes)")
