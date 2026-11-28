# Day 43: build the GOLDEN test set for structured extraction and regression tests.
# Input: the 36 SIMULATED Day 42 notes (prompt_test_set.csv + test_labels.csv) and the Day 41 AGE column.
# Adds 2 new fields to the answer key (age, medications) and 4 new hand-written edge cases (37-40).
# Output: golden_set.jsonl, one line per note: {"note_id", "case_type", "note_text", "expected": {...}}.
# All text is made up. No real patients.
import csv, json, re

STD = "Vitals stable at discharge."
ED = "Return to the ED for chest pain, trouble breathing or fever."
# Answer key for the medication phrases used in the simulated notes: generic drug names, lower case.
MEDS = {"apixaban and diltiazem": ["apixaban", "diltiazem"],
        "furosemide and metoprolol": ["furosemide", "metoprolol"],
        "an albuterol inhaler and a prednisone taper": ["albuterol", "prednisone"],
        "apixaban and acetaminophen": ["apixaban", "acetaminophen"],
        "amoxicillin-clavulanate": ["amoxicillin-clavulanate"],
        "cephalexin": ["cephalexin"],
        "insulin glargine": ["insulin glargine"]}
NEW = [  # note_id, case_type, text, expected
    (37, "three_meds", "66-year-old male admitted for heart failure, length of stay 8 days. Lives alone. "
     "Discharged home on furosemide, metoprolol and lisinopril. " + STD + " Follow up with cardiology in 1 week. " + ED,
     dict(primary_diagnosis="Heart failure", age=66, length_of_stay_days=8, lives_alone=True,
          medications=["furosemide", "metoprolol", "lisinopril"], followup_booked=True, followup_days=7, followup_with="cardiology")),
    (38, "no_meds", "54-year-old female admitted for cellulitis, length of stay 2 days. Lives with spouse. "
     "No new medications at discharge. " + STD + " Follow up with primary care in 4 days. " + ED,
     dict(primary_diagnosis="Cellulitis", age=54, length_of_stay_days=2, lives_alone=False, medications=[],
          followup_booked=True, followup_days=4, followup_with="primary care")),
    (39, "months", "81-year-old female admitted for atrial fibrillation, length of stay 6 days. Lives by herself. "
     "Discharged home on apixaban and diltiazem. " + STD + " Cardiology appointment in 2 months. " + ED,
     dict(primary_diagnosis="Atrial fibrillation", age=81, length_of_stay_days=6, lives_alone=True,
          medications=["apixaban", "diltiazem"], followup_booked=True, followup_days=60, followup_with="cardiology")),
    (40, "missing_age", "Patient admitted for pneumonia, length of stay 3 days. Lives with family. "
     "Discharged home on amoxicillin-clavulanate. " + STD + " Follow up with primary care in 7 days. " + ED,
     dict(primary_diagnosis="Pneumonia", age=None, length_of_stay_days=3, lives_alone=False,
          medications=["amoxicillin-clavulanate"], followup_booked=True, followup_days=7, followup_with="primary care")),
]

ages = {r["NOTE_ID"]: int(r["AGE"]) for r in csv.DictReader(open("discharge_notes.csv"))}
key = {r["NOTE_ID"]: r for r in csv.DictReader(open("test_labels.csv"))}
rows = []
for r in csv.DictReader(open("prompt_test_set.csv")):
    t, k = r["NOTE_TEXT"], key[r["NOTE_ID"]]
    m = re.search(r"Discharged home on (.*?)\. ", t)
    age = ages.get(r["NOTE_ID"]) or int(re.match(r"(\d+)-year-old", t).group(1))  # edge cases 31-36 state the age
    exp = {"primary_diagnosis": k["TRUE_DIAGNOSIS"], "age": age,
           "length_of_stay_days": int(k["TRUE_LOS_DAYS"]) if k["TRUE_LOS_DAYS"] else None,
           "lives_alone": k["TRUE_LIVES_ALONE"] == "1", "medications": MEDS[m.group(1)],
           "followup_booked": k["TRUE_FOLLOWUP_BOOKED"] == "1",
           "followup_days": int(k["TRUE_FOLLOWUP_DAYS"]) if k["TRUE_FOLLOWUP_DAYS"] else None,
           "followup_with": k["TRUE_FOLLOWUP_WITH"] or None}
    rows.append({"note_id": int(r["NOTE_ID"]), "case_type": r["CASE_TYPE"], "note_text": t, "expected": exp})
for nid, ct, t, exp in NEW:
    rows.append({"note_id": nid, "case_type": ct, "note_text": t, "expected": exp})
with open("golden_set.jsonl", "w") as f:
    for row in rows:
        f.write(json.dumps(row) + "\n")
print(f"wrote golden_set.jsonl: {len(rows) - len(NEW)} notes from Day 42 + {len(NEW)} new edge cases = {len(rows)} notes, 8 graded fields")
