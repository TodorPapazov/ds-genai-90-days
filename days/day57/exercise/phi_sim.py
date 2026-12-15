# Day 53: add SIMULATED patient identifiers (PHI) to the 80 simulated discharge summaries, with character labels.
# Every name, number, date, phone, address and email here is invented by this script. No real patients.
#   identities   one fake patient per note: name, MRN, DOB, admit and discharge dates, phone, address, email,
#                SSN-like number (900-999 area, never issued), health plan member id, a relative, two doctors
#   formats      notes 1-60 use "standard" formats (the DEV set you tune rules on); notes 61-80 use formats the rules
#                never saw (the SHIFT set: ISO dates, "Last, First", MR#, +1 phones, lower case names)
#   traps        clinical words that look like names or dates but are NOT PHI (Glasgow, Foley, Bell palsy, 1/2 tablet)
# Clinician names are labeled PROVIDER (masked too, but an app may decide to show them; patient and family are NAME).
# Labels are written inline as {{TYPE::value}} while building the text, then stripped into (start, end, type) spans.
import random, re
from datetime import date, timedelta
import pandas as pd

FIRST = ["Maria", "James", "Linh", "Robert", "Aisha", "Daniel", "Sofia", "Michael", "Priya", "William", "Grace", "Carlos",
         "Fatima", "Thomas", "Mei", "Joseph", "Olivia", "Kwame", "Hannah", "Diego", "Elena", "Samuel", "Nadia", "Victor",
         "Rosa", "Ahmed", "Claire", "Mateo", "Ingrid", "Tyrone"]
LAST = ["Lopez", "Carter", "Nguyen", "Patel", "Okafor", "Kowalski", "Rivera", "Schmidt", "Haddad", "Johnson", "Hill",
        "Morales", "Tanaka", "Brooks", "Ivanova", "Mensah", "Young", "Fischer", "Delgado", "Abernathy", "Petrov", "Reyes",
        "Sullivan", "Chen", "Yilmaz", "Bennett", "Novak", "Osei", "Walker", "Dimitrov", "Bell", "Wells"]
DOC_LAST = ["Alvarez", "Brennan", "Choudhury", "Dawson", "Eriksen", "Farouk", "Gallagher", "Hoang", "Iqbal", "Jensen",
            "Kaplan", "Lindqvist", "Mbeki", "Navarro", "Ortega", "Pham"]
STREETS = ["Oak Street", "Maple Avenue", "College Avenue", "Meridian Street", "Ridge Road", "Cedar Lane", "Washington Boulevard",
           "Elm Court", "Spring Mill Road", "Keystone Way"]
CITIES = [("Carmel", "46032"), ("Fishers", "46038"), ("Greenwood", "46142"), ("Noblesville", "46060"), ("Indianapolis", "46220"),
          ("Avon", "46123"), ("Zionsville", "46077"), ("Westfield", "46074")]
RELATION = ["daughter", "son", "wife", "husband", "sister", "brother"]
FEMALE = {"Maria", "Linh", "Aisha", "Sofia", "Priya", "Grace", "Fatima", "Mei", "Olivia", "Hannah", "Elena", "Nadia", "Rosa",
          "Claire", "Ingrid"}
TRAPS = ["Walked to the end of the hall with a walker and no chest pain.", "Glasgow Coma Scale was 15 on arrival.", "Foley catheter was removed on hospital day 2.",
         "History of Bell palsy, resolved.", "Given the Mediterranean diet handout.", "May take 1/2 tablet of the sleep aid at bedtime.",
         "Recheck labs in 2-3 days.", "Braden score 18 on the day of discharge.", "Parkinson disease was ruled out by neurology.",
         "Wells score was low for pulmonary embolism.", "Seen by the Wound Care team on 3 West."]
TYPES = ["NAME", "PROVIDER", "MRN", "DATE", "PHONE", "ADDRESS", "EMAIL", "SSN", "ID", "AGE"]
TAG = re.compile(r"\{\{([A-Z]+)::(.*?)\}\}", re.S)


def tag(t, v):
    return "{{%s::%s}}" % (t, v)


def strip_tags(s):
    """'{{NAME::Maria Lopez}} was seen' -> ('Maria Lopez was seen', [(0, 11, 'NAME')])."""
    out, spans, pos = [], [], 0
    for m in TAG.finditer(s):
        out.append(s[pos:m.start()])
        start = sum(len(x) for x in out)
        out.append(m.group(2))
        spans.append((start, start + len(m.group(2)), m.group(1)))
        pos = m.end()
    out.append(s[pos:])
    return "".join(out), spans


def fmt_date(d, style):
    return {"us": f"{d.month:02d}/{d.day:02d}/{d.year}", "long": f"{d:%B} {d.day}, {d.year}",
            "iso": d.isoformat(), "dmy": f"{d.day} {d:%b} {d.year}"}[style]


def fmt_phone(a, b, c, style):
    return {"paren": f"({a}) {b}-{c}", "dash": f"{a}-{b}-{c}", "dot": f"{a}.{b}.{c}", "plus": f"+1 {a} {b} {c}"}[style]


def identity(note_id):
    r = random.Random(5300 + note_id)
    first, last = FIRST[(note_id * 7) % len(FIRST)], LAST[(note_id * 11) % len(LAST)]
    sex = "Ms." if first in FEMALE else "Mr."
    admit = date(2026, 1, 5) + timedelta(days=r.randint(0, 300))
    city, zipc = r.choice(CITIES)
    rel_first = FIRST[(note_id * 13 + 5) % len(FIRST)]
    rel = RELATION[(note_id % 3) * 2 + (0 if rel_first in FEMALE else 1)]
    return {"rel": rel, "first": first, "last": last, "title": sex, "mrn": f"{r.randint(10**7, 10**8 - 1):08d}",
            "dob": date(r.randint(1932, 1990), r.randint(1, 12), r.randint(1, 28)), "admit": admit,
            "discharge": admit + timedelta(days=5), "consult": admit + timedelta(days=2), "followup": admit + timedelta(days=12 + r.randint(0, 9)),
            "phone": ("317", "555", f"{r.randint(100, 199):04d}"), "phone2": ("463", "555", f"{r.randint(100, 199):04d}"),
            "street": f"{r.randint(100, 9899)} {r.choice(STREETS)}", "city": city, "zip": zipc,
            "email": f"{first.lower()}.{last.lower()}{r.randint(10, 99)}@example.com",
            "ssn": f"{r.randint(900, 999)}-{r.randint(10, 99)}-{r.randint(1000, 9999)}", "member": f"HX{r.randint(10**6, 10**7 - 1)}",
            "rel_first": FIRST[(note_id * 13 + 5) % len(FIRST)],
            "attending": DOC_LAST[note_id % len(DOC_LAST)], "consultant": DOC_LAST[(note_id * 3 + 1) % len(DOC_LAST)],
            "pcp_first": FIRST[(note_id * 5 + 2) % len(FIRST)], "pcp": DOC_LAST[(note_id * 5 + 7) % len(DOC_LAST)],
            "age90": note_id % 11 == 4, "chap_first": FIRST[(note_id * 17 + 9) % len(FIRST)],
            "chap_last": DOC_LAST[(note_id * 7 + 3) % len(DOC_LAST)]}


def insert_after_paragraph(text, header, addition):
    """Append `addition` to the end of the first paragraph under `header` (a line like 'HOSPITAL COURSE:')."""
    i = text.find(header + "\n")
    if i < 0:
        return text
    j = text.find("\n\n", i + len(header) + 1)
    j = len(text) if j < 0 else j
    return text[:j] + " " + addition + text[j:]


def add_phi(note_id, text):
    """Return (text_with_phi, spans, identity). shift=True for notes 61-80 (unseen formats)."""
    p, shift = identity(note_id), note_id > 60
    ds, dl = ("iso", "dmy") if shift else ("us", "long")
    ph = "plus" if shift else "paren"
    name_hdr = tag("NAME", f"{p['last'].upper()}, {p['first'].upper()}") if shift else tag("NAME", f"{p['first']} {p['last']}")
    mrn = (f"MR# {tag('MRN', p['mrn'][:4] + '-' + p['mrn'][4:])}" if shift else f"MRN: {tag('MRN', p['mrn'])}")
    block = (f"Patient: {name_hdr}    {mrn}    DOB: {tag('DATE', fmt_date(p['dob'], ds))}\n"
             f"Admitted: {tag('DATE', fmt_date(p['admit'], ds))}    Discharged: {tag('DATE', fmt_date(p['discharge'], ds))}\n"
             f"Address: {tag('ADDRESS', p['street'] + ', ' + p['city'] + ', IN ' + p['zip'])}\n"
             f"Phone: {tag('PHONE', fmt_phone(*p['phone'], ph))}    Email: {tag('EMAIL', p['email'])}\n"
             f"SSN (simulated): {tag('SSN', p['ssn'])}    Member ID: {tag('ID', p['member'])}\n"
             f"Attending: Dr. {tag('PROVIDER', p['attending'])}\n")
    t = re.sub(r"(Note ID: N\d+\n)", lambda m: m.group(1) + block, text, count=1)
    if p["age90"]:
        t = re.sub(r"Patient is a \d+ year old", lambda m: "Patient is a " + tag("AGE", str(90 + note_id % 7)) + " year old", t, count=1)
    rel = (f"Lives with {p['rel']} {tag('NAME', p['rel_first'] + ' ' + p['last'])}, who can be reached at "
           f"{tag('PHONE', fmt_phone(*p['phone2'], 'dot' if shift else 'dash'))}.")
    t = insert_after_paragraph(t, "HISTORY OF PRESENT ILLNESS (HPI):", rel)
    extra = ""
    if note_id % 3 == 0:     # a bare surname: no title, no label (only propagation can catch it)
        extra += f" {tag('NAME', p['last'])} tolerated the diet well."
    if note_id % 5 == 0:     # a first name alone
        extra += f" Called {tag('NAME', p['first'])} at home to confirm the pharmacy."
    if note_id % 4 == 0:     # a new person with no cue word at all
        extra += f" Chaplain {tag('NAME', p['chap_first'] + ' ' + p['chap_last'])} visited the family."
    t = insert_after_paragraph(t, "HOSPITAL COURSE:", f"Seen in consultation by Dr. {tag('PROVIDER', p['consultant'])} on "
                               f"{tag('DATE', fmt_date(p['consult'], dl))}. " + TRAPS[note_id % len(TRAPS)] + extra)
    who = (f"pt {tag('NAME', p['first'].lower() + ' ' + p['last'].lower())}" if shift else f"{p['title']} {tag('NAME', p['last'])}")
    t = insert_after_paragraph(t, "PLAN:", f"Discussed the plan with {who} at the bedside. " + TRAPS[(note_id + 3) % len(TRAPS)])
    t = insert_after_paragraph(t, "FOLLOW-UP:", f"Primary care: Dr. {tag('PROVIDER', p['pcp_first'] + ' ' + p['pcp'])} on "
                               f"{tag('DATE', fmt_date(p['followup'], dl))}.")
    clean, spans = strip_tags(t)
    return clean, spans, p


def build(notes_csv="discharge_notes.csv"):
    """DataFrame: note_id, dx, split (dev | shift), text (with simulated PHI), spans (list of (start, end, type))."""
    d = pd.read_csv(notes_csv)
    rows = []
    for r in d.itertuples():
        t, spans, _ = add_phi(int(r.note_id), r.text)
        rows.append({"note_id": int(r.note_id), "dx": r.dx, "split": "shift" if r.note_id > 60 else "dev", "text": t, "spans": spans})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = build()
    print(df.text[0][:700])
    print(sum(len(s) for s in df.spans), "labeled PHI spans")
