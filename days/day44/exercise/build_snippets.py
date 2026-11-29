# Day 44: build the SIMULATED clinical snippets and the labeled "find similar notes" queries.
# Everything here is made up for practice. No real patients, no real notes.
#   python build_snippets.py   writes clinical_snippets.csv (40 rows) and similarity_queries.csv (8 rows)
import csv

# 8 topics x 5 short discharge-note snippets. Wording varies on purpose: full terms, abbreviations
# (CHF, AFib, THA, UTI), lay words and shared boilerplate ("discharged home", "follow up"), so a
# word-matching method and a meaning-matching method can disagree.
SNIPPETS = {
    "heart_failure": [
        "Admitted for acute on chronic heart failure with leg swelling. Diuresed with IV furosemide, weight down 3 kg. Discharged home on oral furosemide and metoprolol.",
        "CHF exacerbation, volume overloaded on arrival. Responded to diuretics. Daily weights at home, low salt diet, cardiology visit in 7 days.",
        "Shortness of breath and ankle edema from reduced ejection fraction. Started on sacubitril valsartan. Discharged home with a scale.",
        "Fluid overload with orthopnea, needed three pillows to sleep. BNP elevated. Water pill dose increased before discharge.",
        "Decompensated HFrEF. Echo shows EF 30 percent. Lasix switched to torsemide. Follow up with heart clinic next week.",
    ],
    "copd": [
        "COPD exacerbation with wheezing and productive cough. Treated with nebulizers, prednisone and azithromycin. Discharged home on an albuterol inhaler.",
        "Chronic obstructive lung disease flare after a cold. Needed BiPAP for one night. Steroid taper and inhaler teaching done.",
        "Emphysema patient, 40 pack-year smoker, short of breath walking to the mailbox. Home oxygen 2 liters arranged.",
        "AECOPD. Peak flow improved after duonebs. Pulmonology follow up in 2 weeks, smoking cessation counseling given.",
        "Worsening breathlessness and sputum change in a patient with chronic bronchitis. Tiotropium continued, prednisone burst for 5 days.",
    ],
    "pneumonia": [
        "Community acquired pneumonia, right lower lobe infiltrate on chest x-ray. Treated with ceftriaxone and azithromycin, switched to oral antibiotics.",
        "Fever, cough and crackles at the left base. CXR consolidation. Discharged on amoxicillin clavulanate to finish 7 days.",
        "CAP in an older adult, oxygen weaned to room air. Blood cultures negative. Primary care follow up in one week.",
        "Lung infection with high fever and chills. Sputum grew strep pneumoniae. Doxycycline at discharge.",
        "Aspiration pneumonia after a choking episode. Speech therapy swallow study done, diet changed to soft foods.",
    ],
    "diabetes": [
        "Type 2 diabetes with hyperglycemia, glucose over 400 on arrival. Insulin glargine started, metformin continued.",
        "Uncontrolled sugars, A1c 11.2 percent. Diabetes educator taught insulin pen use and glucose checks before meals.",
        "High blood sugar with dehydration in a patient who stopped her diabetes pills. Restarted on metformin and a basal insulin.",
        "DKA resolved after an insulin drip. Transitioned to subcutaneous insulin. Endocrinology follow up in 2 weeks.",
        "Hyperglycemic episode, HbA1c 9.8. Started on a GLP-1 agonist, given a glucometer and a log sheet.",
    ],
    "hip_replacement": [
        "Elective total hip replacement on the right. Physical therapy started day one, walking with a walker. Enoxaparin for clot prevention.",
        "Status post left THA. Pain controlled with oral medications. Hip precautions reviewed, discharged to home with home health PT.",
        "Hip arthroplasty for severe osteoarthritis. Incision clean and dry. Orthopedics staple removal in 14 days.",
        "Fractured hip after a fall, treated with hemiarthroplasty. Discharged to a rehab facility for strengthening.",
        "Joint replacement of the hip, cleared by PT for stairs. Aspirin twice daily for 4 weeks. Surgeon follow up in 2 weeks.",
    ],
    "sepsis_uti": [
        "Sepsis from a urinary source with fever and low blood pressure. Urine culture grew E. coli. IV fluids and ceftriaxone given.",
        "Urosepsis in an older woman, confused on arrival. Lactate cleared after fluids. Oral cephalexin to complete the course.",
        "Kidney infection with flank pain and rigors, pyelonephritis on CT. Blood cultures positive, switched to ciprofloxacin.",
        "UTI that progressed to sepsis. Foley catheter removed. Discharged on antibiotics with a repeat urine test in a week.",
        "Septic shock from a bladder infection, briefly in the ICU on pressors. Now stable on oral antibiotics.",
    ],
    "afib": [
        "Atrial fibrillation with rapid ventricular response, heart rate 140. Rate controlled with diltiazem. Started apixaban.",
        "New onset AFib found on ECG after palpitations. CHA2DS2-VASc score 3, anticoagulation started. Cardiology in 3 days.",
        "Irregular heartbeat and fluttering in the chest. Converted to sinus rhythm after cardioversion. Metoprolol continued.",
        "A-fib with RVR in the setting of infection. Rhythm controlled, blood thinner warfarin with INR checks at the clinic.",
        "Paroxysmal atrial fibrillation, racing heart at night. Heart monitor for 2 weeks, apixaban twice daily.",
    ],
    "cellulitis": [
        "Cellulitis of the left lower leg with redness and warmth. IV cefazolin, then oral cephalexin. Borders marked and improving.",
        "Skin infection of the forearm spreading from a scratch. No abscess on ultrasound. Discharged on clindamycin.",
        "Red, swollen, painful shin, soft tissue infection. Leg elevated, antibiotics for 10 days. Wound clinic follow up.",
        "Abscess on the thigh drained at the bedside, surrounding cellulitis. Sulfamethoxazole trimethoprim for MRSA coverage.",
        "Lower extremity cellulitis in a diabetic patient. Foot checked, no ulcer. Antibiotics switched to oral before discharge.",
    ],
}

# One query per topic, written the way a care manager might search. Wording is NOT copied from the notes.
QUERIES = [
    ("heart_failure", "patient going home on diuretics after fluid buildup from a weak heart"),
    ("copd", "smoker with a lung disease flare who needed breathing treatments and steroids"),
    ("pneumonia", "chest infection seen on x-ray treated with antibiotics"),
    ("diabetes", "very high glucose, new insulin teaching before discharge"),
    ("hip_replacement", "after hip surgery, needs walker and physical therapy at home"),
    ("sepsis_uti", "bloodstream infection that started in the urine"),
    ("afib", "irregular fast heart rhythm, started on a blood thinner"),
    ("cellulitis", "red hot swollen leg skin infection on antibiotics"),
]


def main():
    rows, nid = [], 0
    for topic, texts in SNIPPETS.items():
        for t in texts:
            nid += 1
            rows.append({"note_id": nid, "patient_id": f"SIM44{nid:03d}", "topic": topic, "note_text": t})
    with open("clinical_snippets.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    with open("similarity_queries.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "topic", "query_text", "relevant_note_ids"])
        for i, (topic, q) in enumerate(QUERIES, 1):
            rel = " ".join(str(r["note_id"]) for r in rows if r["topic"] == topic)
            w.writerow([i, topic, q, rel])
    print(f"wrote clinical_snippets.csv ({len(rows)} simulated snippets, {len(SNIPPETS)} topics) "
          f"and similarity_queries.csv ({len(QUERIES)} labeled queries, 5 relevant notes each)")


if __name__ == "__main__":
    main()
