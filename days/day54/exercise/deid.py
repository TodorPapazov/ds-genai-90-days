# Day 53: de-identify clinical text BEFORE it goes into a prompt, and re-identify the answer AFTER, on your side.
#   detect        regex rules (email, SSN-like, phone, MRN, member id, dates, street address, ages over 89),
#                 name rules (titles, field labels, relation words) + propagation (a detected name word is masked
#                 everywhere else in the same note), and an OPTIONAL local NER layer (spaCy en_core_web_sm) if installed
#   merge         overlapping spans become one span (the longest decides the type)
#   pseudonymize  consistent tokens: the same person is [NAME_1] every time in a note; other ids become [MRN_1],
#                 [PHONE_2] ...; dates are SHIFTED by a per-note secret number of days (intervals between dates stay
#                 true); ages over 89 become "90+". The token -> original map lives in a Vault that never enters a prompt.
#   re-identify   replace tokens and shifted dates in the model's answer with the originals, for an authorized view
#   evaluate      entity recall (fully masked), span precision, per type, and verbatim leaks into prompts
# Rules are written against the DEV notes (1-60). The SHIFT notes (61-80) use formats the rules never saw.
import json, random, re
from datetime import datetime, timedelta

MONTHS = "Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
NAMEW = r"[A-Z][a-z'\-]+"
RULES = [  # (type, compiled pattern, group with the identifier)
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"), 0),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), 0),
    ("PHONE", re.compile(r"(?<![\w-])(?:\+1[ .-]?)?(?:\(\d{3}\) ?|\d{3}[ .-])\d{3}[ .-]\d{4}\b"), 0),
    ("MRN", re.compile(r"\bMRN\s*:?\s*(\d{6,10})\b"), 1),
    ("ID", re.compile(r"(?i)\b(?:member id|account(?: number)?|policy(?: number)?)\s*[:#]?\s*([A-Z]{0,3}\d{5,})\b"), 1),
    ("DATE", re.compile(r"\b\d{1,2}/\d{1,2}/(?:\d{4}|\d{2})\b"), 0),
    ("DATE", re.compile(r"\b\d{4}-\d{2}-\d{2}\b"), 0),
    ("DATE", re.compile(rf"\b(?:{MONTHS})\.? \d{{1,2}}, \d{{4}}\b"), 0),
    ("DATE", re.compile(rf"\b\d{{1,2}} (?:{MONTHS}) \d{{4}}\b"), 0),
    ("ADDRESS", re.compile(r"\b\d{2,5} (?:[A-Z][a-z]+ ){1,3}(?:Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Boulevard|Blvd|Court|Ct|Way|Drive)\b\.?"
                           r"(?:, [A-Z][a-z]+(?: [A-Z][a-z]+)?, [A-Z]{2} \d{5}(?:-\d{4})?)?"), 0),
    ("AGE", re.compile(r"\b(9\d|1[01]\d)(?= year old| years old|-year-old)"), 1),
]
PROVIDER_RULE = re.compile(rf"\bDr\. ({NAMEW}(?: {NAMEW})?)")   # clinicians: still masked, but typed PROVIDER (see the lesson)
NAME_RULES = [
    re.compile(rf"\b(?:Mr|Mrs|Ms|Miss)\. ({NAMEW}(?: {NAMEW})?)"),
    re.compile(rf"(?m)^(?:Patient|Name|Attending|PCP|Contact)\s*:\s*({NAMEW}(?: {NAMEW}){{1,2}})"),
    re.compile(rf"\b(?:daughter|son|wife|husband|sister|brother|mother|father|partner|spoke with|contact) ({NAMEW}(?: {NAMEW})?)"),
]
NOT_NAMES = {"the", "and", "day", "patient", "home", "follow", "care", "team", "west", "primary", "plan"}


def rule_spans(text, names=True, propagate=True):
    out = [(m.start(g), m.end(g), t, "rule") for t, p, g in RULES for m in p.finditer(text)]
    if names:
        found = [(m.start(1), m.end(1), "NAME", "rule") for p in NAME_RULES for m in p.finditer(text)]
        out += found + [(m.start(1), m.end(1), "PROVIDER", "rule") for m in PROVIDER_RULE.finditer(text)]
        if propagate:
            out += propagate_names(text, [text[a:b] for a, b, _, _ in found])
    return out


def propagate_names(text, names):
    """A name word found once (e.g. 'Lopez' in 'Patient: Maria Lopez') is masked wherever it appears in the note,
    in any case ('LOPEZ', 'lopez'). Cheap, and it catches the 'Ms. Lopez' and 'pt maria lopez' mentions."""
    words = {w.lower() for n in names for w in re.findall(r"[A-Za-z'\-]+", n) if len(w) >= 3 and w.lower() not in NOT_NAMES}
    words |= {" ".join(n.lower().split()) for n in names if " " in n.strip()}   # full names first (longest match wins)
    if not words:
        return []
    pat = re.compile(r"\b(" + "|".join(sorted(map(re.escape, words), key=len, reverse=True)) + r")\b", re.I)
    return [(m.start(), m.end(), "NAME", "propagate") for m in pat.finditer(text)]


NER_DATE_CORE = re.compile(rf"\d{{1,2}}/\d{{1,2}}/\d{{2,4}}|\d{{4}}-\d\d-\d\d|\b(?:{MONTHS})\.? \d{{1,2}}(?:, \d{{4}})?\b|"
                           rf"\b\d{{1,2}} (?:{MONTHS})(?: \d{{4}})?\b|\b(?:{MONTHS}) \d{{4}}\b")


class NER:
    """Optional local NER (spaCy en_core_web_sm): PERSON -> NAME, DATE (only with a month name or a full numeric date).
    A small general model calls many clinical words PERSON ('Bowel', 'Codeine', 'nasal cannula'), so a PERSON span is
    kept only if it has a capitalized word that is NOT in `lexicon` (words of clinical text with no identifiers)."""
    def __init__(self, model="en_core_web_sm", lexicon=None):
        import spacy
        self.nlp = spacy.load(model, disable=["lemmatizer"])
        self.name = f"spacy {spacy.__version__} {model}"
        self.lexicon = lexicon or set()

    def person_ok(self, s):
        return any(w[0].isupper() and w.lower() not in self.lexicon for w in re.findall(r"[A-Za-z'\-]{3,}", s))

    def spans(self, text):
        out = []
        for e in self.nlp(text).ents:
            if e.label_ == "PERSON" and self.person_ok(e.text):
                out.append((e.start_char, e.end_char, "NAME", "ner"))
            elif e.label_ == "DATE":
                m = NER_DATE_CORE.search(e.text)   # keep only the date itself, not words the model attached to it
                if m:
                    out.append((e.start_char + m.start(), e.start_char + m.end(), "DATE", "ner"))
        return out


def clinical_lexicon(texts):
    """Words (case-folded) of clinical text WITHOUT identifiers (here the Day 46 notes before PHI was added)."""
    return {w.lower() for t in texts for w in re.findall(r"\b[A-Za-z][a-z'\-]{2,}\b", t)}


def get_ner(lexicon=None):
    try:
        return NER(lexicon=lexicon)
    except Exception:
        return None


def merge(spans):
    """Union of overlapping spans; the longest original span decides the type (PROVIDER wins over a NAME of equal length)."""
    out = []
    for a, b, t, src in sorted(spans, key=lambda s: (s[0], -(s[1] - s[0]))):
        if out and a < out[-1][1]:
            pa, pb, pt, ps, plen = out[-1]
            keep_t, keep_len = (t, b - a) if b - a > plen or (b - a == plen and t == "PROVIDER") else (pt, plen)
            out[-1] = (pa, max(pb, b), keep_t, ps if ps == src else ps + "+" + src, keep_len)
        else:
            out.append((a, b, t, src, b - a))
    return [(a, b, t, s) for a, b, t, s, _ in out]


def detect(text, mode="rules", ner=None):
    """mode: 'regex' (no name rules), 'rules' (no propagation), 'rules+prop', 'rules+prop+ner'."""
    sp = rule_spans(text, names=mode != "regex", propagate="prop" in mode)
    if "ner" in mode and ner is not None:
        sp += ner.spans(text)   # NER names are NOT propagated: one wrong PERSON would spread across the note
    return merge(sp)


# ---- pseudonymization with a vault ---------------------------------------------------------------------------------
DATE_FORMATS = ["%m/%d/%Y", "%Y-%m-%d", "%B %d, %Y", "%b %d, %Y", "%d %b %Y", "%d %B %Y", "%m/%d/%y"]


def parse_date(s):
    for f in DATE_FORMATS:
        try:
            return datetime.strptime(s.replace(".", ""), f), f
        except ValueError:
            pass
    return None, None


def format_like(d, f, original):
    out = d.strftime(f)
    if f in ("%B %d, %Y", "%b %d, %Y", "%d %b %Y", "%d %B %Y") and not re.search(r"\b0\d", original):
        out = re.sub(r"\b0(\d)", r"\1", out)   # keep 'March 4' style if the original had no leading zero
    return out


class Vault:
    """The secret side: token -> original value and this note's date shift. Store it apart from prompts and logs
    (a git-ignored file or a locked table). Without it, the prompt text cannot be mapped back to a person."""
    def __init__(self, scope, seed=53):
        r = random.Random(f"{seed}-{scope}")
        self.scope = scope
        self.shift_days = r.choice([-1, 1]) * r.randint(10, 60)
        self.token_of, self.original, self.counts, self.entity_of_word = {}, {}, {}, {}

    def _new(self, typ, surface, key=None):
        key = key or (typ, surface)
        if key not in self.token_of:
            self.counts[typ] = self.counts.get(typ, 0) + 1
            tok = f"[{typ}_{self.counts[typ]}]"
            self.token_of[key], self.original[tok] = tok, surface
        return self.token_of[key]

    def name_token(self, surface):
        """Same person, same token: the full surface first; a one-word mention (a surname) reuses the entity it
        belongs to, with a variant suffix so re-identification gives back the exact original words."""
        if ("NAME", surface) in self.token_of:          # exact same words: same token
            return self.token_of[("NAME", surface)]
        norm = " ".join(surface.lower().split())
        words = norm.split()
        base = self.entity_of_word.get(norm) or (self.entity_of_word.get(words[0]) if len(words) == 1 else None)
        if base:                                         # 'Lopez', 'LOPEZ' or 'maria lopez' -> a variant of [NAME_1]
            k = sum(1 for t in self.original if t.startswith(base[:-1] + ".")) + 1
            tok = f"{base[:-1]}.{k}]"
            self.token_of[("NAME", surface)], self.original[tok] = tok, surface
            return tok
        tok = self._new("NAME", surface, ("NAME", surface))
        self.entity_of_word.setdefault(norm, tok)
        for w in words:
            self.entity_of_word.setdefault(w, tok)
        return tok

    def replacement(self, typ, surface):
        if typ == "PROVIDER":
            return self._new("PROVIDER", surface)
        if typ == "NAME":
            return self.name_token(surface)
        if typ == "DATE":
            d, f = parse_date(surface)
            if d is not None:
                new = format_like(d + timedelta(days=self.shift_days), f, surface)
                self.original.setdefault(new, surface)
                return new
        if typ == "AGE":
            self.original["90+"] = surface
            return "90+"
        return self._new(typ, surface)

    def to_json(self):
        return json.dumps({"scope": self.scope, "shift_days": self.shift_days, "original": self.original})


def pseudonymize(text, spans, vault):
    out, pos = [], 0
    for a, b, t, _ in sorted(spans):
        out.append(text[pos:a])
        out.append(vault.replacement(t, text[a:b]))
        pos = b
    out.append(text[pos:])
    return "".join(out)


TOKEN = re.compile(r"\[[A-Z]+_\d+(?:\.\d+)?\]")
PATIENT_TOKEN = re.compile(r"\[(?!PROVIDER)[A-Z]+_\d+(?:\.\d+)?\]")   # tokens that stand for the patient or family


def reidentify(text, vault, allow=None):
    """Tokens and shifted dates -> originals. `allow`: the token types this viewer may see (None = all)."""
    def tok(m):
        typ = m.group(0)[1:].split("_")[0]
        return vault.original.get(m.group(0), m.group(0)) if allow is None or typ in allow else m.group(0)
    text = TOKEN.sub(tok, text)
    dates = [k for k in vault.original if not k.startswith("[") and k != "90+"] if allow is None or "DATE" in allow else []
    if dates:   # one pass with word edges, so '2 Oct 2026' never matches inside '12 Oct 2026'
        pat = re.compile(r"(?<![\w/-])(" + "|".join(map(re.escape, sorted(dates, key=len, reverse=True))) + r")(?![\w/-])")
        text = pat.sub(lambda m: vault.original[m.group(1)], text)
    if (allow is None or "AGE" in allow) and "90+" in vault.original:
        text = text.replace("90+ year old", vault.original["90+"] + " year old")
    return text


def deidentify(text, scope, mode="rules+prop", ner=None, seed=53):
    v = Vault(scope, seed)
    spans = detect(text, mode, ner)
    return pseudonymize(text, spans, v), v, spans


# ---- evaluation ---------------------------------------------------------------------------------------------------
def evaluate(gold, pred, types=None):
    """gold: list of (a, b, type); pred: merged predicted spans. Recall = gold entity FULLY masked (a partly
    masked name still leaks). Precision = predicted span overlapping any gold span."""
    covered = sorted((a, b) for a, b, *_ in pred)
    def full(a, b):
        need = a
        for pa, pb in covered:
            if pa <= need < pb:
                need = pb
            if need >= b:
                return True
        return need >= b
    res = {}
    for t in (types or sorted({g[2] for g in gold})):
        g = [x for x in gold if x[2] == t]
        res[t] = {"n": len(g), "found": sum(full(a, b) for a, b, _ in g)}
    tp = sum(any(a < gb and ga < b for ga, gb, _ in gold) for a, b, *_ in pred)
    res["_pred"] = {"n": len(pred), "tp": tp}
    return res
