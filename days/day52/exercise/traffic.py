# Day 52: a SIMULATED request log for the discharge-note Q&A app. Real traffic repeats itself: a few questions are
# asked again and again (Zipf popularity), sometimes word for word, sometimes with different casing or punctuation,
# sometimes reworded, and sometimes a question that LOOKS the same but asks something different (a near miss).
#   form        share  what it is                                         should a cache serve it?
#   verbatim    35%    the same text as the base question                 yes (exact cache)
#   surface     15%    case, spacing, punctuation changed                 yes (exact cache after normalizing)
#   reworded    30%    a prefix/suffix or a synonym, same meaning          yes, if the semantic cache finds it
#   near_miss   20%    one number, negation or opposite word changed      NO: a different question (own intent id)
# At request 600 a few popular notes are UPDATED (an addendum), so answers cached from them are stale.
import re
import numpy as np
import pandas as pd

FORMS = {"verbatim": 0.35, "surface": 0.15, "reworded": 0.30, "near_miss": 0.20}
PREFIX = ["quick question: ", "can you check ", "looking for: ", "in the discharge notes, ", "please find ", ""]
SUFFIX = ["", " please", " in the notes", " (simulated chart)", "?"]
SWAPS = [(r"\bwhich patient\b", "which pt"), (r"\bwho\b", "which patient"), (r"\bpatient\b", "person"),
         (r"\bwhat was\b", "tell me"), (r"\bhad\b", "got")]
OPP = {"increased": "decreased", "decreased": "increased", "raised": "lowered", "lowered": "raised", "started": "stopped",
       "stopped": "started", "before": "after", "after": "before", "left": "right", "right": "left", "daily": "weekly",
       "high": "low", "low": "high", "first": "second", "morning": "evening"}
UPDATE_AT, N_UPDATED = 600, 5


def surface(q, r):
    f = [str.upper, str.lower, lambda s: s[:1].upper() + s[1:], lambda s: "  " + s.replace(" ", "  ") + " ",
         lambda s: s.rstrip("?.") + "?", lambda s: s.rstrip("?.") + "."]
    return f[r % len(f)](q)


def reworded(q, r):
    s = q
    swaps = [(p, rep) for p, rep in SWAPS if re.search(p, s, re.I)]
    if swaps and r % 2 == 0:
        p, rep = swaps[(r // 2) % len(swaps)]
        s = re.sub(p, rep, s, count=1, flags=re.I)
    pre, suf = PREFIX[(r // 3) % len(PREFIX)], SUFFIX[(r // 7) % len(SUFFIX)]
    if s == q and not pre and not suf:
        pre = PREFIX[0]
    return pre + s.rstrip("?") + suf


def near_miss(q):
    """One meaningful change: a number (+1, or 2x for doses), an opposite word, or a negation. Returns (text, kind)."""
    m = re.search(r"\d+(?:\.\d+)?", q)
    if m:
        x = m.group(0)
        y = str(int(x) * 2) if x.isdigit() and int(x) >= 10 else (str(round(float(x) + 1, 1)) if "." in x else str(int(x) + 1))
        return q[:m.start()] + y + q[m.end():], "number"
    for w, o in OPP.items():
        if re.search(rf"\b{w}\b", q, re.I):
            return re.sub(rf"\b{w}\b", o, q, count=1, flags=re.I), "opposite"
    if re.match(r"(?i)(which|who|what)\b", q) and re.search(r"\b(had|has|was|were|is)\b", q):
        return re.sub(r"\b(had|has|was|were|is)\b", lambda m: {"had": "did not have", "has": "does not have"}.get(m.group(1), m.group(1) + " not"), q, count=1), "negation"
    return "no " + q, "negation"


def build_traffic(queries, n=1000, seed=52, zipf=1.0):
    """queries: the Day 50 question records. Returns the request log as a DataFrame (one row per request)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(queries))
    p = 1.0 / np.arange(1, len(queries) + 1) ** zipf
    p /= p.sum()
    forms = list(FORMS)
    rows = []
    for i in range(n):
        q = queries[order[rng.choice(len(queries), p=p)]]
        form = forms[rng.choice(len(forms), p=list(FORMS.values()))]
        r = int(rng.integers(0, 12))
        text, intent, nm = q["query"], str(q["qid"]), ""
        if form == "surface":
            text = surface(text, r)
        elif form == "reworded":
            text = reworded(text, r)
        elif form == "near_miss":
            text, nm = near_miss(text)
            intent = f"{q['qid']}~{nm}"
        rows.append({"rid": i, "qid": int(q["qid"]), "intent": intent, "form": form, "near_miss": nm, "kind": q["kind"],
                     "qtype": q["qtype"], "text": text, "fold": "A" if q["qid"] % 2 == 0 else "B"})
    df = pd.DataFrame(rows)
    pop = df[df.kind == "answerable"].qid.value_counts()
    note_of = {q["qid"]: int(q["note_id"]) for q in queries}
    updated = sorted({note_of[qid] for qid in pop.index[:N_UPDATED]})
    df.attrs["updated_notes"], df.attrs["update_at"] = updated, UPDATE_AT
    return df
