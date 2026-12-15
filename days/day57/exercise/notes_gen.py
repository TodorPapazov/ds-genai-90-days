# Day 46: SIMULATED long discharge summaries (no real patients, no PHI) plus a small labeled query set.
# Each note has the usual clinical sections. 40 "planted" facts sit inside specific sections; each labeled
# query asks about one fact in different words. A retrieved chunk counts as relevant only if it comes from the
# right note AND contains the fact's key phrase, so a chunk that cut the fact in half does not count.
#   python notes_gen.py   -> discharge_notes.csv, chunk_queries.csv
import random
import pandas as pd

SECTIONS = [  # (header as written in the note, short label stored as chunk metadata)
    ("CHIEF COMPLAINT", "CC"), ("HISTORY OF PRESENT ILLNESS (HPI)", "HPI"), ("PAST MEDICAL HISTORY", "PMH"),
    ("HOSPITAL COURSE", "COURSE"), ("PHYSICAL EXAM AT DISCHARGE", "EXAM"), ("PERTINENT RESULTS", "RESULTS"),
    ("ASSESSMENT", "ASSESSMENT"), ("PLAN", "PLAN"),
    ("DISCHARGE MEDICATIONS", "MEDICATIONS"), ("ALLERGIES", "ALLERGIES"), ("FOLLOW-UP", "FOLLOW_UP")]
LABEL = dict(SECTIONS)
DX = ["heart_failure", "copd", "pneumonia", "sepsis_uti", "dka", "stroke", "afib", "hip_fracture"]
NAME = {"heart_failure": "acute on chronic heart failure", "copd": "COPD exacerbation", "pneumonia": "community acquired pneumonia",
        "sepsis_uti": "sepsis from a urinary tract infection", "dka": "diabetic ketoacidosis", "stroke": "acute ischemic stroke",
        "afib": "atrial fibrillation with rapid ventricular response", "hip_fracture": "hip fracture after a fall"}
CC = {"heart_failure": "Shortness of breath and leg swelling.", "copd": "Worsening cough and wheezing.",
      "pneumonia": "Fever, cough and chest pain with breathing.", "sepsis_uti": "Fever, confusion and burning with urination.",
      "dka": "Nausea, vomiting and high blood sugar.", "stroke": "Sudden weakness and trouble speaking.",
      "afib": "Racing heartbeat and lightheadedness.", "hip_fracture": "Fall at home with right hip pain."}
HPI = {
    "heart_failure": ["Reports three days of worsening breathlessness and needing two pillows to sleep.",
                      "Weight is up about six pounds over the past week by home scale.",
                      "Admits to missing several doses of the diuretic while traveling."],
    "copd": ["Reports increased sputum that has turned yellow green over four days.",
             "Has used the rescue inhaler every two hours without much relief.",
             "Denies chest pain, leg swelling or recent long trips."],
    "pneumonia": ["Reports productive cough and fevers up to 101 at home for three days.",
                  "Notes sharp right sided chest pain when taking a deep breath.",
                  "Denies recent hospital stays or antibiotic use in the last three months."],
    "sepsis_uti": ["Family reports new confusion over one day and poor oral intake.",
                   "Has had urinary frequency and burning for about a week.",
                   "Was hypotensive on arrival and required fluid boluses in the emergency department."],
    "dka": ["Reports nausea, vomiting and abdominal pain for two days.",
            "Home glucose meter read HIGH several times.",
            "Breathing was deep and rapid on arrival."],
    "stroke": ["Was last known well at breakfast and was found with right sided weakness.",
               "Family noticed slurred speech and a facial droop.",
               "Stroke alert was called on arrival and imaging was done right away."],
    "afib": ["Reports palpitations that started suddenly the evening before admission.",
             "Heart rate was in the 140s on arrival by EMS.",
             "Denies chest pain but felt lightheaded when standing."],
    "hip_fracture": ["Tripped in the kitchen and could not get up for about an hour.",
                     "Reports severe right groin pain and could not bear weight.",
                     "Right leg was shortened and externally rotated on exam."]}
PMH = ["Hypertension.", "Hyperlipidemia.", "Type 2 diabetes mellitus.", "Chronic kidney disease stage 3a.",
       "Obesity.", "Gastroesophageal reflux disease.", "Osteoarthritis of both knees.", "Depression, stable.",
       "Hypothyroidism on replacement.", "Benign prostatic hyperplasia.", "Anemia of chronic disease."]
COURSE = {
    "heart_failure": ["Diuresed with intravenous furosemide with good urine output.", "Net negative about 4 liters over the stay.",
                      "Echocardiogram showed an ejection fraction of about 30 percent.", "Potassium and magnesium were replaced as needed."],
    "copd": ["Treated with scheduled nebulized bronchodilators.", "Started on systemic steroids and a short antibiotic course.",
             "Oxygen was weaned to room air by discharge.", "Peak flow improved over the stay."],
    "pneumonia": ["Started on empiric antibiotics in the emergency department.", "Fever resolved within 48 hours of antibiotics.",
                  "Oxygen was weaned from 3 liters to room air.", "Incentive spirometry was encouraged every hour while awake."],
    "sepsis_uti": ["Received broad spectrum antibiotics within one hour of arrival.", "Blood pressure responded to fluids without vasopressors.",
                   "Mental status returned to baseline by hospital day 3.", "Urine culture was sent before antibiotics were given."],
    "dka": ["Started on an insulin infusion per the DKA protocol.", "Transitioned to subcutaneous insulin after the gap closed.",
            "Potassium was replaced aggressively during the insulin drip.", "Tolerated a diabetic diet by hospital day 2."],
    "stroke": ["MRI confirmed an acute infarct.", "Blood pressure was kept under the post stroke target.",
               "Physical and occupational therapy saw the patient daily.", "Passed a bedside swallow screen with modified textures."],
    "afib": ["Rate controlled with intravenous diltiazem, then oral metoprolol.", "Thyroid studies were normal.",
             "Echocardiogram showed a mildly enlarged left atrium.", "Anticoagulation was discussed using the stroke risk score."],
    "hip_fracture": ["Orthopedic surgery was consulted on arrival.", "Pain was controlled with scheduled acetaminophen and low dose opioids.",
                     "Started on enoxaparin for clot prevention after surgery.", "Physical therapy had the patient walking with a walker."]}
GENERIC_COURSE = [
    "Vital signs were stable on the day of discharge.", "Labs on the morning of discharge were reviewed with the patient.",
    "Case management confirmed insurance coverage for the discharge medications.", "The patient ambulated in the hallway with nursing.",
    "Telemetry showed no concerning events overnight.", "Pain was well controlled on the current regimen.",
    "Diet was advanced as tolerated.", "Fall precautions were maintained throughout the stay.",
    "The care team met with the family to review the plan.", "Daily labs included a basic metabolic panel and a complete blood count.",
    "Blood sugars were monitored before meals and at bedtime.", "Intake and output were recorded each shift.",
    "Social work reviewed transportation for follow-up visits.", "The patient was encouraged to sit up in a chair for meals.",
    "No new skin breakdown was noted by nursing.", "Bowel regimen was continued while on pain medication.",
    "Medication reconciliation was completed with the pharmacist.", "The patient used the incentive spirometer as instructed."]
ASSESS = ["Condition improved and stable for discharge.", "Hypertension, controlled on home medications.",
          "Type 2 diabetes, glucose acceptable during the stay.", "Chronic kidney disease, creatinine at baseline.",
          "Deconditioning, improving with therapy.", "Mild anemia, stable, no bleeding."]
PLAN = ["Continue home medications as listed below.", "Low sodium, heart healthy diet.", "Activity as tolerated with a walker if needed.",
        "Return to the emergency department for chest pain, trouble breathing or new confusion.",
        "Check a basic metabolic panel within one week.", "Home health nursing for medication teaching.",
        "Physical therapy at home twice a week.", "Avoid driving until cleared by the outpatient doctor.",
        "Bring all pill bottles to the first follow-up visit.", "Use the pill organizer filled by the pharmacy."]
MEDS = ["Lisinopril 10 mg daily.", "Atorvastatin 40 mg nightly.", "Metformin 500 mg twice daily with meals.",
        "Furosemide 20 mg daily.", "Metoprolol succinate 50 mg daily.", "Aspirin 81 mg daily.", "Pantoprazole 40 mg daily.",
        "Levothyroxine 75 mcg every morning.", "Acetaminophen 650 mg every 6 hours as needed for pain.", "Albuterol inhaler as needed.",
        "Sertraline 50 mg daily.", "Docusate 100 mg twice daily.", "Tamsulosin 0.4 mg nightly."]
ALLERGY = ["No known drug allergies.", "Sulfa drugs cause a rash.", "Codeine causes nausea.", "Latex sensitivity."]
FOLLOW = ["Primary care visit in 7 to 10 days.", "Labs at the primary care office in one week.",
          "Specialist clinic visit in 2 to 4 weeks.", "Call the clinic with any questions about medications."]

# (note_id, section label, sentence planted in that section, key phrase, labeled query in different words)
FACTS = [
    (1, "MEDICATIONS", "Furosemide was increased to 40 mg twice daily because the ankle swelling had not improved.", "Furosemide was increased to 40 mg twice daily", "Which patient had the water pill dose raised to twice a day for leg swelling that would not go down?"),
    (1, "HPI", "The patient noticed the breathing got worse after eating salty soup at a family reunion.", "salty soup at a family reunion", "heart failure flare that started after a high sodium meal at a family gathering"),
    (2, "PLAN", "Referred to pulmonary rehabilitation three times a week at the Fishers outpatient center.", "pulmonary rehabilitation three times a week", "Who was sent to lung rehab several days a week after discharge?"),
    (3, "COURSE", "Sputum culture grew Streptococcus pneumoniae sensitive to ceftriaxone.", "grew Streptococcus pneumoniae sensitive to ceftriaxone", "What organism grew in the sputum and which antibiotic was it susceptible to?"),
    (3, "ALLERGIES", "Penicillin causes hives; tolerated cephalosporins in the past without reaction.", "Penicillin causes hives", "patient allergic to penicillin with an itchy rash reaction"),
    (4, "COURSE", "Lactate peaked at 4.8 and came down to 1.6 after 30 mL/kg of fluids.", "Lactate peaked at 4.8", "highest lactic acid level during the septic shock admission"),
    (4, "FOLLOW_UP", "Repeat urine culture in one week at the Carmel clinic.", "Repeat urine culture in one week", "When should the urine culture be rechecked after the kidney infection?"),
    (5, "MEDICATIONS", "Insulin glargine 22 units at bedtime with a correction scale before meals.", "Insulin glargine 22 units at bedtime", "long acting insulin dose at night for the patient admitted with ketoacidosis"),
    (5, "HPI", "Ran out of insulin four days before admission because of a pharmacy insurance problem.", "Ran out of insulin four days before admission", "Why did the diabetic patient stop taking insulin before coming in?"),
    (6, "ASSESSMENT", "Left middle cerebral artery ischemic stroke with expressive aphasia.", "with expressive aphasia", "stroke patient who had trouble getting words out"),
    (6, "PLAN", "Speech therapy five days a week and a swallow re-evaluation before advancing to thin liquids.", "swallow re-evaluation before advancing to thin liquids", "When can the stroke patient move from thickened drinks to regular liquids?"),
    (7, "MEDICATIONS", "Apixaban 5 mg twice daily was started and aspirin was stopped to lower bleeding risk.", "aspirin was stopped to lower bleeding risk", "Which atrial fibrillation patient had aspirin discontinued when the blood thinner was started?"),
    (8, "COURSE", "Underwent right hip hemiarthroplasty on hospital day 2 without complications.", "right hip hemiarthroplasty on hospital day 2", "What surgery was done for the broken hip and on which day?"),
    (8, "FOLLOW_UP", "Staple removal at the orthopedic clinic in 14 days.", "Staple removal at the orthopedic clinic in 14 days", "When are the surgical staples coming out?"),
    (9, "PLAN", "Daily weights at home; call the clinic for a gain of more than 3 pounds in a day.", "gain of more than 3 pounds in a day", "weight gain threshold that should trigger a call to the heart clinic"),
    (10, "MEDICATIONS", "Prednisone 40 mg daily for 5 days, then stop.", "Prednisone 40 mg daily for 5 days", "steroid burst length for the emphysema exacerbation"),
    (10, "PMH", "Smoked one pack per day for 35 years and quit in March 2026.", "quit in March 2026", "When did the COPD patient stop smoking cigarettes?"),
    (11, "COURSE", "Chest X-ray showed a right lower lobe infiltrate with a small parapneumonic effusion.", "small parapneumonic effusion", "pneumonia with fluid around the lung on imaging"),
    (12, "COURSE", "Blood cultures grew E. coli and antibiotics were narrowed from piperacillin-tazobactam to ceftriaxone.", "narrowed from piperacillin-tazobactam to ceftriaxone", "Which septic patient had broad antibiotics de-escalated after the blood culture result?"),
    (13, "ASSESSMENT", "DKA resolved with the anion gap closed at 11 on hospital day 2.", "anion gap closed at 11", "When did the ketoacidosis resolve, and what was the gap?"),
    (13, "FOLLOW_UP", "Diabetes educator visit and continuous glucose monitor training next Tuesday.", "continuous glucose monitor training", "who is getting training on a CGM sensor"),
    (14, "COURSE", "Received tenecteplase in the emergency department 95 minutes after symptom onset.", "tenecteplase in the emergency department 95 minutes", "clot busting drug given how long after the stroke symptoms started"),
    (15, "COURSE", "Cardioverted with 200 joules back to sinus rhythm on hospital day 3.", "Cardioverted with 200 joules", "electrical shock to restore a normal heart rhythm"),
    (15, "PLAN", "Sleep study ordered because of loud snoring and suspected obstructive sleep apnea.", "suspected obstructive sleep apnea", "Which patient needs an overnight sleep test for possible apnea?"),
    (16, "PMH", "Osteoporosis on alendronate since 2021.", "Osteoporosis on alendronate since 2021", "bone thinning treated with a bisphosphonate"),
    (16, "PLAN", "Home safety evaluation and removal of loose rugs before discharge home.", "removal of loose rugs", "fall prevention changes to the house"),
    (17, "MEDICATIONS", "Sacubitril-valsartan 24/26 mg twice daily replaced lisinopril after a 36 hour washout.", "replaced lisinopril after a 36 hour washout", "switch from the ACE inhibitor to Entresto and the waiting period"),
    (18, "COURSE", "Required BiPAP for 18 hours on admission for a pH of 7.28.", "Required BiPAP for 18 hours", "noninvasive ventilation for CO2 retention, how long"),
    (19, "HPI", "Symptoms began four days after returning from a cruise to the Bahamas.", "returning from a cruise to the Bahamas", "pneumonia after travel on a ship"),
    (19, "FOLLOW_UP", "Repeat chest X-ray in 6 weeks to confirm the infiltrate has cleared.", "Repeat chest X-ray in 6 weeks", "follow-up imaging to make sure the lung infection cleared"),
    (20, "ASSESSMENT", "Acute kidney injury with creatinine 2.9 from a baseline of 1.0, improving to 1.3.", "creatinine 2.9 from a baseline of 1.0", "kidney function worsened during sepsis, creatinine peak and baseline"),
    (21, "HPI", "Reports a 15 pound weight loss and constant thirst over two months.", "15 pound weight loss and constant thirst", "new diabetes presenting with weight loss and drinking a lot"),
    (22, "MEDICATIONS", "Clopidogrel 75 mg daily for 21 days together with aspirin.", "Clopidogrel 75 mg daily for 21 days", "dual antiplatelet therapy duration after the minor stroke"),
    (22, "FOLLOW_UP", "Outpatient 30 day heart rhythm monitor to look for hidden atrial fibrillation.", "30 day heart rhythm monitor", "wearable monitor to search for an irregular heartbeat as a stroke cause"),
    (23, "ALLERGIES", "Amiodarone caused thyroid problems in 2024.", "Amiodarone caused thyroid problems", "rhythm drug that hurt the thyroid"),
    (24, "COURSE", "Postoperative delirium on night 2, managed without restraints using sleep hygiene and family presence.", "Postoperative delirium on night 2", "confusion after hip surgery"),
    (25, "PLAN", "Referral to cardiac rehabilitation and a dietitian for a 2 gram sodium diet.", "2 gram sodium diet", "salt restriction target for the heart failure patient"),
    (26, "MEDICATIONS", "Tiotropium inhaler once daily added to the albuterol rescue inhaler.", "Tiotropium inhaler once daily added", "new long acting maintenance inhaler for COPD"),
    (27, "ASSESSMENT", "Aspiration pneumonia in the setting of dysphagia after a prior stroke.", "Aspiration pneumonia in the setting of dysphagia", "lung infection from food going down the wrong way"),
    (28, "HPI", "Found confused at the assisted living facility with a fever of 102.4 F.", "fever of 102.4 F", "nursing home resident found confused with a high temperature"),
    (29, "PLAN", "Hold metformin for 48 hours after the CT contrast, then restart.", "Hold metformin for 48 hours after the CT contrast", "pause the diabetes pill because of imaging dye"),
    (30, "ASSESSMENT", "Right posterior circulation stroke presenting with vertigo and unsteady gait.", "presenting with vertigo and unsteady gait", "stroke that showed up as dizziness and trouble walking"),
]


def paragraphs(rng, sents, per=(3, 5)):
    """Group sentences into paragraphs of 3 to 5 sentences, separated by a blank line."""
    out, i = [], 0
    while i < len(sents):
        n = rng.randint(*per)
        out.append(" ".join(sents[i:i + n]))
        i += n
    return "\n\n".join(out)


EXAM = ["General: alert, in no acute distress.", "HEENT: moist mucous membranes.", "Neck: no jugular venous distension.",
        "Lungs: clear to auscultation with good air movement.", "Heart: regular rate, no murmur.", "Abdomen: soft, nontender.",
        "Extremities: trace edema at both ankles.", "Skin: warm and dry, no rashes.", "Neuro: oriented, moving all extremities.",
        "Psych: calm and appropriate."]


def day_lines(rng, dx, los):
    """One short paragraph per hospital day, with simulated vital signs (this is what makes notes long)."""
    out = []
    for d in range(1, los + 1):
        v = (f"Hospital day {d}: max temperature {rng.uniform(97.6, 100.4):.1f} F, heart rate {rng.randint(62, 112)}, "
             f"blood pressure {rng.randint(98, 158)}/{rng.randint(54, 92)}, oxygen saturation {rng.randint(90, 99)} percent "
             f"on {rng.choice(['room air', '2 liters by nasal cannula', '3 liters by nasal cannula'])}.")
        out.append(" ".join([v] + rng.sample(GENERIC_COURSE, 2)))
    return out


def results(rng):
    return (f"Sodium {rng.randint(132, 144)}, potassium {rng.uniform(3.3, 5.1):.1f}, chloride {rng.randint(96, 108)}, "
            f"bicarbonate {rng.randint(19, 29)}, BUN {rng.randint(9, 38)}, glucose {rng.randint(88, 260)}. "
            f"WBC {rng.uniform(4.5, 16.0):.1f}, hemoglobin {rng.uniform(9.1, 14.8):.1f}, platelets {rng.randint(140, 410)}. "
            f"Magnesium {rng.uniform(1.6, 2.4):.1f}. BNP {rng.randint(40, 1900)}. Troponin {rng.choice(['negative', 'negative x2', 'mildly elevated and flat'])}.")


def make_note(nid, rng):
    dx = DX[(nid - 1) % len(DX)]
    body = {
        "CC": [CC[dx]],
        "HPI": [f"Patient is a {rng.randint(48, 89)} year old admitted with {NAME[dx]}."] + HPI[dx]
               + rng.sample(GENERIC_COURSE, 2),
        "PMH": rng.sample(PMH, rng.randint(4, 6)),
        "COURSE": COURSE[dx] + rng.sample(GENERIC_COURSE, rng.randint(9, 13)),
        "EXAM": rng.sample(EXAM, 8),
        "RESULTS": [results(rng), f"Discharge glucose {rng.randint(90, 210)} and creatinine {rng.uniform(0.7, 1.8):.1f}."],
        "ASSESSMENT": [f"Principal diagnosis: {NAME[dx]}."] + rng.sample(ASSESS, 4),
        "PLAN": rng.sample(PLAN, rng.randint(6, 8)),
        "MEDICATIONS": rng.sample(MEDS, rng.randint(6, 9)),
        "ALLERGIES": [rng.choice(ALLERGY)],
        "FOLLOW_UP": rng.sample(FOLLOW, 3),
    }
    rng.shuffle(body["COURSE"])
    days = day_lines(rng, dx, rng.randint(4, 7))
    for f in FACTS:
        if f[0] == nid:
            lst = body[f[1]]
            lst.insert(rng.randint(1 if len(lst) > 1 else 0, len(lst)), f[2])
    parts = [f"DISCHARGE SUMMARY (SIMULATED, NOT A REAL PATIENT)\nNote ID: N{nid:03d}"]
    for header, lab in SECTIONS:
        s = body[lab]
        if lab in ("PMH", "MEDICATIONS", "EXAM"):
            txt = "\n".join(f"- {x}" for x in s)       # lists: one item per line
        elif lab in ("COURSE", "HPI", "PLAN"):
            txt = paragraphs(rng, s)                    # prose: paragraphs
            if lab == "COURSE":
                txt += "\n\n" + "\n\n".join(days)     # then a day by day summary
        else:
            txt = " ".join(s)
        parts.append(f"{header}:\n{txt}")
    return dx, "\n\n".join(parts)


def generate(n_notes=80, seed=46):
    rng = random.Random(seed)
    notes = pd.DataFrame([{"note_id": i, "dx": d, "text": t} for i in range(1, n_notes + 1) for d, t in [make_note(i, rng)]])
    q = pd.DataFrame([{"qid": j + 1, "note_id": f[0], "section": f[1], "key": f[3], "query": f[4]}
                      for j, f in enumerate(FACTS) if f[0] <= n_notes])
    return notes, q


if __name__ == "__main__":
    notes, q = generate()
    notes.to_csv("discharge_notes.csv", index=False)
    q.to_csv("chunk_queries.csv", index=False)
    L = notes.text.str.len()
    print(f"{len(notes)} notes, {L.mean():.0f} characters on average (min {L.min()}, max {L.max()}); {len(q)} labeled queries")
