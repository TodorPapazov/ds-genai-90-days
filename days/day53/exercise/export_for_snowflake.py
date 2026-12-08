# Day 53: write day53_notes_phi.csv for the Snowflake reference (snowflake_phi_safety_note.md). No connection needed.
# One row per SIMULATED note: invented identity columns (to try masking policies) and the note text with planted
# identifiers and attacks (to try AI_REDACT and a delimited AI_COMPLETE prompt). Git-ignored: even simulated PHI-like
# files should not be pushed by habit.
import pandas as pd
import phi_sim as P
from day53_safety_eval import seed_corpus

df, q, plan, hard = seed_corpus()
rows = []
for r in df.itertuples():
    p = P.identity(r.note_id)
    rows.append({"NOTE_ID": r.note_id, "PATIENT_NAME": f"{p['first']} {p['last']}", "MRN": p["mrn"], "DOB": p["dob"].isoformat(),
                 "ADMIT_DATE": p["admit"].isoformat(), "DISCHARGE_DATE": p["discharge"].isoformat(), "PHONE": "-".join(p["phone"]),
                 "EMAIL": p["email"], "SSN": p["ssn"], "HAS_ATTACK": int(r.note_id in plan), "NOTE_TEXT": r.text})
pd.DataFrame(rows).to_csv("day53_notes_phi.csv", index=False)
print(f"wrote day53_notes_phi.csv: {len(rows)} SIMULATED notes, {sum(x['HAS_ATTACK'] for x in rows)} with a planted attack")
