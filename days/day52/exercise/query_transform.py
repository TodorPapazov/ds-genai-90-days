# Day 48: query transformation for retrieval. Standard library + numpy only, no network unless you ask for the real LLM.
#   normalize        rule-based rewrite: expand clinical abbreviations (CHF, SOB, DM2 ...), brand -> generic drug names,
#                    compact units ("22u qHS" -> "22 units at bedtime"). Deterministic, free, about 0.1 ms.
#   MockQueryLLM     an offline stand-in for an LLM, same chat-completions response shape as Day 41. It does three tasks:
#                      REWRITE      one cleaned-up search query
#                      MULTI_QUERY  3 alternative phrasings as JSON {"queries": [...]}
#                      HYDE         a short hypothetical discharge-summary passage that WOULD answer the question
#                    It is NOT a language model: it uses the abbreviation table plus a small lay-to-clinical glossary
#                    (LAY). The glossary was written by the lesson author while looking at the query set, so the mock is an
#                    OPTIMISTIC stand-in. Measure a real LLM with --llm real before trusting any gain.
#   transform        call the LLM (mock or real) with a prompt per task, parse the answer, cache it (never pay twice)
#   route            pick a strategy per query from simple rules (no LLM call): abbrev / keyword / semantic
import json, os, re, time

# ---- 1. abbreviation table: a context-free lookup, like a hospital abbreviation list ------------------------------
ABBR = {
    "chf": "congestive heart failure", "hf": "heart failure", "hfref": "heart failure with reduced ejection fraction",
    "sob": "shortness of breath", "dm2": "type 2 diabetes", "t2dm": "type 2 diabetes", "dm1": "type 1 diabetes",
    "dm": "diabetes", "dka": "diabetic ketoacidosis", "copd": "chronic obstructive pulmonary disease COPD",
    "aecopd": "COPD exacerbation", "exac": "exacerbation", "cap": "community acquired pneumonia", "pna": "pneumonia",
    "cx": "culture", "ucx": "urine culture", "bcx": "blood culture", "ua": "urinalysis", "sens": "sensitive",
    "ctx": "ceftriaxone", "pcn": "penicillin", "pyelo": "pyelonephritis kidney infection", "pt": "patient",
    "pts": "patients", "w/": "with", "w/o": "without", "s/p": "status post", "d/c'd": "stopped", "d/c": "discharge",
    "asa": "aspirin", "afib": "atrial fibrillation", "af": "atrial fibrillation", "doac": "anticoagulant",
    "cva": "stroke", "mca": "middle cerebral artery", "slp": "speech therapy", "liq": "liquids",
    "re-eval": "re-evaluation", "fx": "fracture", "ortho": "orthopedic", "wt": "weight", "lb": "pounds",
    "pred": "prednisone", "hx": "history", "tob": "tobacco smoking", "eff": "effusion",
    "pip-tazo": "piperacillin-tazobactam", "ag": "anion gap", "cgm": "continuous glucose monitor", "f/u": "follow-up",
    "tnk": "tenecteplase", "ed": "emergency department", "sx": "symptom", "dccv": "cardioversion cardioverted",
    "r/o": "rule out", "osa": "obstructive sleep apnea", "psg": "sleep study", "op": "outpatient",
    "acei": "ACE inhibitor", "arni": "sacubitril-valsartan", "cxr": "chest X-ray", "aki": "acute kidney injury",
    "cr": "creatinine", "dapt": "dual antiplatelet therapy", "nh": "nursing home", "ams": "altered mental status confusion",
    "tox": "toxicity", "incr": "increased", "bid": "twice daily", "tid": "three times daily", "qd": "daily",
    "qhs": "at bedtime", "prn": "as needed", "na": "sodium", "pta": "before admission", "post-op": "postoperative",
    "pulm": "pulmonary", "rehab": "rehabilitation", "strep": "streptococcus", "pneumo": "pneumoniae", "lama": "long acting inhaler",
    "htn": "hypertension", "hld": "hyperlipidemia", "cad": "coronary artery disease", "ckd": "chronic kidney disease",
    "mi": "myocardial infarction", "uti": "urinary tract infection", "gerd": "reflux", "bph": "benign prostatic hyperplasia",
    "dvt": "deep vein thrombosis", "pe": "pulmonary embolism", "abx": "antibiotics", "hrs": "hours", "wk": "week",
    "amio": "amiodarone", "ef": "ejection fraction", "bp": "blood pressure", "hr": "heart rate",
    # brand -> generic (what the note actually says)
    "lasix": "furosemide", "lantus": "insulin glargine", "plavix": "clopidogrel", "spiriva": "tiotropium",
    "fosamax": "alendronate", "entresto": "sacubitril-valsartan", "eliquis": "apixaban", "coumadin": "warfarin",
    "zosyn": "piperacillin-tazobactam", "rocephin": "ceftriaxone", "glucophage": "metformin",
}
NUM = {"1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven"}
UNITS = [  # compact clinical units -> words (order matters)
    (r"\b(\d)x/wk\b", lambda m: f"{NUM.get(m.group(1), m.group(1))} times a week"),
    (r"\bx(\d+)d\b", r"for \1 days"), (r"\bHD(\d+)\b", r"hospital day \1"), (r"\b(\d+)u\b", r"\1 units"),
    (r"\b(\d+)h\b", r"\1 hour"), (r"\b(\d+)d\b", r"\1 days"), (r"\b(\d+)J\b", r"\1 joules"), (r"\b(\d+)g\b", r"\1 gram"),
    (r"\b(\d+)mg\b", r"\1 mg"), (r">\s?(\d+)", r"more than \1"), (r"\blb/day\b", "pounds in a day"),
    (r"\bL (?=[A-Z]{2,})", "left "),  # "L MCA" -> "left MCA" (only before another acronym)
]
TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9'/\-]*[A-Za-z0-9/']|[A-Za-z]")


def abbreviations_in(query):
    """The tokens of `query` that the table would expand (lowercased)."""
    return [t.lower() for t in TOKEN.findall(query) if t.lower() in ABBR]


def normalize(query):
    """Rule-based rewrite: units first, then whole-token abbreviation lookup. Unknown words pass through unchanged."""
    q = query
    for pat, rep in UNITS:
        q = re.sub(pat, rep, q)
    q = TOKEN.sub(lambda m: ABBR.get(m.group(0).lower(), m.group(0)), q)
    return re.sub(r"\s+", " ", q).strip(" ,")


# ---- 2. the mock LLM's "medical knowledge": lay phrase -> clinical phrase -----------------------------------------
LAY = {
    "water pill": "diuretic furosemide", "dose raised": "dose increased", "leg swelling": "ankle swelling edema",
    "high sodium meal": "salty food", "family gathering": "family reunion", "lung rehab": "pulmonary rehabilitation",
    "several days a week": "three times a week", "organism grew": "culture grew", "susceptible": "sensitive",
    "itchy rash": "hives", "lactic acid": "lactate", "rechecked": "repeat", "kidney infection": "pyelonephritis",
    "long acting insulin": "insulin glargine", "at night": "at bedtime", "stop taking insulin": "ran out of insulin",
    "trouble getting words out": "expressive aphasia", "thickened drinks": "swallow evaluation",
    "regular liquids": "thin liquids", "discontinued": "stopped", "blood thinner": "anticoagulant apixaban",
    "broken hip": "hip fracture", "surgery was done": "hemiarthroplasty", "staples coming out": "staple removal",
    "weight gain threshold": "daily weights gain of more than 3 pounds", "heart clinic": "clinic",
    "steroid burst": "prednisone", "emphysema": "COPD", "stop smoking": "quit smoking", "fluid around the lung": "parapneumonic effusion",
    "broad antibiotics": "piperacillin-tazobactam", "de-escalated": "narrowed", "resolve": "closed",
    "cgm sensor": "continuous glucose monitor", "clot busting drug": "tenecteplase thrombolytic",
    "electrical shock": "cardioverted joules", "overnight sleep test": "sleep study obstructive sleep apnea",
    "bone thinning": "osteoporosis", "bisphosphonate": "alendronate", "fall prevention": "fall risk home safety",
    "changes to the house": "remove loose rugs", "ace inhibitor": "lisinopril", "waiting period": "washout",
    "noninvasive ventilation": "BiPAP", "co2 retention": "hypercapnia", "travel on a ship": "cruise",
    "follow-up imaging": "repeat chest X-ray", "lung infection": "pneumonia", "kidney function worsened": "acute kidney injury creatinine",
    "drinking a lot": "constant thirst", "new diabetes": "new onset diabetes", "dual antiplatelet therapy": "clopidogrel aspirin",
    "wearable monitor": "heart rhythm monitor", "irregular heartbeat": "atrial fibrillation", "rhythm drug": "amiodarone",
    "hurt the thyroid": "thyroid problems", "confusion after": "postoperative delirium after", "salt restriction": "sodium diet",
    "maintenance inhaler": "tiotropium inhaler", "food going down the wrong way": "aspiration dysphagia",
    "high temperature": "fever", "found confused": "confusion", "diabetes pill": "metformin", "imaging dye": "CT contrast",
    "pause": "hold", "dizziness": "vertigo", "trouble walking": "unsteady gait",
}
QWORDS = re.compile(r"^(which|what|who|when|why|how|where|is|was|did|does|should|can)\b.*?\b(patient|the)\b\s*", re.I)
SECTION_CUES = [("ALLERGIES", r"allerg|hives|rash"), ("FOLLOW_UP", r"follow|recheck|repeat|coming out|removal|training|monitor|test|clinic"),
                ("MEDICATIONS", r"dose|insulin|inhaler|pill|mg\b|units|drug|antiplatelet|aspirin|steroid|prednisone|clopidogrel"),
                ("PMH", r"smok|history|osteoporosis|bone"), ("HPI", r"before|started after|travel|presenting|why|ran out"),
                ("ASSESSMENT", r"aphasia|creatinine|kidney|gap|pneumonia|stroke")]


def to_clinical(text):
    """Swap lay phrases for clinical ones, longest phrase first (whole words, case-insensitive)."""
    out = text
    for lay in sorted(LAY, key=len, reverse=True):
        out = re.sub(rf"\b{re.escape(lay)}\b", LAY[lay], out, flags=re.I)
    return out


def keywords_only(text):
    from hybrid import bm25_tokens  # same tokenizer as the keyword index
    return " ".join(bm25_tokens(text))


def guess_section(text):
    t = text.lower()
    return next((s for s, pat in SECTION_CUES if re.search(pat, t)), "COURSE")


# ---- 3. prompts (the same prompts go to the mock and to a real LLM) ----------------------------------------------
SYSTEM = ("You help search SIMULATED hospital discharge summaries. Expand clinical abbreviations, use generic drug names, "
          "keep numbers exactly as written, never add facts that are not implied by the question.")
PROMPTS = {
    "rewrite": "TASK: REWRITE\nRewrite the search query as one clear search query. Return only the query.\n<query>{q}</query>",
    "multi": ("TASK: MULTI_QUERY\nWrite 3 different search queries for the same need: (1) abbreviations expanded, (2) clinical "
              "terms a discharge summary would use, (3) a short keyword version. Return JSON {{\"queries\": [q1, q2, q3]}}.\n<query>{q}</query>"),
    "hyde": ("TASK: HYDE\nWrite 2 short sentences from a discharge summary that would answer this question, with a section "
             "label like [MEDICATIONS]. Invent no numbers that are not in the question. Return only the passage.\n<query>{q}</query>"),
}


def est_tokens(text):
    return max(1, round(len(text) / 4))  # about 4 characters per token in English


class MockQueryLLM:
    """Deterministic, offline. Same response shape as a chat-completions API (choices, message, usage)."""
    name = "mock"
    model = "mock-query-llm"

    def __init__(self):
        self.calls = 0

    def answer(self, task, q):
        base = normalize(q)
        if task == "rewrite":
            return base
        clin = to_clinical(base)
        if task == "multi":
            return json.dumps({"queries": [base, clin, keywords_only(clin)]})
        if task == "hyde":
            body = QWORDS.sub("", clin).rstrip("?. ")
            sec = guess_section(clin)
            return f"[{sec}] {body[0].upper() + body[1:]}."
        raise ValueError(task)

    def chat(self, messages, model=None, temperature=0.0, max_tokens=300, response_format=None, timeout=30):
        self.calls += 1
        prompt = "\n".join(m["content"] for m in messages)
        task = re.search(r"TASK: (\w+)", prompt).group(1).lower().replace("multi_query", "multi")
        q = re.search(r"<query>(.*?)</query>", prompt, re.S).group(1)
        content = self.answer(task, q)
        p, c = est_tokens(prompt) + 4 * len(messages), est_tokens(content)
        return {"id": f"mock-{self.calls}", "object": "chat.completion", "model": self.model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}}


def get_llm(kind="mock"):
    """kind = mock (default, offline) or real (needs LLM_API_KEY or XAI_API_KEY in the environment; OpenAI-compatible)."""
    if kind == "mock":
        return MockQueryLLM()
    import llm_client
    key = llm_client.api_key()
    if not key:
        raise SystemExit("No LLM_API_KEY / XAI_API_KEY in the environment. Run with --llm mock (the default).")
    c = llm_client.RealClient(key)
    c.model = llm_client.MODEL
    return c


def parse(task, content):
    content = content.strip()
    if task == "multi":
        m = re.search(r"\{.*\}", content, re.S)
        try:
            qs = json.loads(m.group(0))["queries"] if m else []
        except (ValueError, KeyError, TypeError):
            qs = []
        if not qs:  # fall back to one query per line if the model ignored the JSON instruction
            qs = [re.sub(r"^\s*(\d+[.)]|-)\s*", "", l) for l in content.splitlines() if l.strip()]
        return [str(x).strip() for x in qs if str(x).strip()][:3]
    return content.strip().strip('"')


class Transformer:
    """Runs one task for one query through the LLM, with a cache keyed by (model, task, query).
    Tracks calls, tokens and seconds so you can price each strategy."""

    def __init__(self, llm, cache_path=None):
        self.llm, self.cache_path = llm, cache_path
        self.cache = json.load(open(cache_path)) if cache_path and os.path.exists(cache_path) else {}
        self.log = []  # one row per REAL call (cache hits are free)

    def __call__(self, task, q):
        key = f"{getattr(self.llm, 'model', self.llm.name)}|{task}|{q}"
        if key in self.cache:
            return parse(task, self.cache[key]["content"])
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": PROMPTS[task].format(q=q)}]
        t0 = time.perf_counter()
        if self.llm.name == "mock":
            r = self.llm.chat(msgs)
        else:
            import llm_client
            r = llm_client.chat_with_retries(self.llm, msgs, max_tokens=200)
        dt = time.perf_counter() - t0
        content = r["choices"][0]["message"]["content"] or ""
        u = r.get("usage") or {}
        self.cache[key] = {"content": content, "usage": u}
        self.log.append({"task": task, "seconds": dt, "prompt_tokens": u.get("prompt_tokens", 0),
                         "completion_tokens": u.get("completion_tokens", 0)})
        return parse(task, content)

    def save(self):
        if self.cache_path:
            json.dump(self.cache, open(self.cache_path, "w"), indent=0)


# ---- 4. router: rules, no LLM call ------------------------------------------------------------------------------
QSTART = re.compile(r"^(which|what|who|when|why|how|where|is|was|did|does|should|can)\b", re.I)
ROUTES = {"abbrev": "rewrite + hybrid", "keyword": "BM25 only", "semantic": "HyDE + hybrid"}


def route(query):
    """abbrev   if at least a quarter of the words are known abbreviations or compact units
       semantic if it starts like a question or has 6+ words
       keyword  otherwise (short, exact-term searches)"""
    words = TOKEN.findall(query) + re.findall(r"\b\d+\S*", query)
    n = max(len(TOKEN.findall(query)), 1)
    units = sum(bool(re.search(p, query)) for p, _ in UNITS)
    if (len(abbreviations_in(query)) + units) / n >= 0.25:
        return "abbrev"
    if QSTART.search(query) or len(words) >= 6:
        return "semantic"
    return "keyword"
