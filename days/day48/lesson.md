# Day 48: Query transformation for retrieval: abbreviation rewriting, multi-query expansion with Reciprocal Rank Fusion, HyDE and a query router, recall@k and MRR by query type on simulated discharge summaries, Snowflake Cortex COMPLETE reference

## Concept
Days 46 and 47 improved the index (chunks, BM25, vectors, fusion). Today you change the question. A clinician types 'CHF pt w/ SOB, lasix incr to 40 BID'; the note says 'Furosemide was increased to 40 mg twice daily'. BM25 needs shared words and a small embedding model does not know shorthand. Query rewriting (normalization) expands abbreviations (CHF, SOB, DM2), swaps brand for generic names (lasix to furosemide) and spells out compact units (22u qHS to 22 units at bedtime). A lookup table is free but has one meaning per key ('OP' became outpatient; it meant osteoporosis), so an LLM that sees context is the usual upgrade. Multi-query asks the LLM for 3 phrasings, searches each with BM25 and dense, and fuses all 8 lists with Reciprocal Rank Fusion. HyDE (hypothetical document embeddings) asks the LLM to write a short fake answer passage and embeds that, because answers look like notes and questions do not; keep BM25 on the original words in case the LLM invents details. A router picks a strategy per query type with cheap rules: shorthand to rewrite, exact keywords to BM25 (no LLM call), plain-language questions to HyDE. Every transform costs an LLM call, tokens and a network round trip, so measure the gain per query type. Lesson-box run (80 simulated notes, 1144 chunks, 126 labeled queries: 42 paraphrases, 42 keyword searches, 42 new shorthand searches; local MiniLM; a deterministic MOCK LLM, offline): recall@5 / MRR@10 for the Day 47 hybrid 0.67/0.62, rewrite 0.72/0.69, multi-query 0.83/0.78, HyDE 0.80/0.72, router 0.78/0.74 with 0.64 LLM calls per query. On shorthand, recall@5 went from 0.57 to 0.69 (rewrite) and 0.81 (multi-query). Caveat: the mock's lay-to-clinical glossary was written while looking at these queries, so its gains are optimistic; the optional --llm real path (key in an env var) measures a real model. No real LLM and no Snowflake query was run (no key, no connection on the lesson box); the reference SQL shows SNOWFLAKE.CORTEX.COMPLETE rewriting a query before Cortex Search. Next: Day 49, the Week 7 recap (Days 43-49).

## Four ways to transform a query
| | Rewrite / normalize | Multi-query + RRF | HyDE | Router |
| --- | --- | --- | --- | --- |
| What it does | expands abbreviations, brand to generic, units to words | 3 phrasings, each searched by BM25 and dense, fused with RRF | embeds a short hypothetical answer passage instead of the question | picks a strategy per query from cheap rules |
| Helps most | shorthand and jargon (CHF, SOB, DM2, lasix) | paraphrases and shorthand: more chances to match | plain-language questions on the dense side | mixed traffic: spends LLM calls only where they pay |
| LLM calls per query | 0 (table) or 1 | 1 (all variants in one JSON answer) | 1 | 0 to 1 |
| Risk | one meaning per key ('OP'); common words can pull in other notes | duplicate or drifting variants; more searches and embeddings | invented details (a dose, a date) point to the wrong patient | misrouting; rules need upkeep |
| Habit | keep the original query in the mix | dedupe variants, cap at 3, cache | keep BM25 on the original words, forbid new numbers | log the route; check results per type |

## Key numbers
- **Data:** 80 SIMULATED discharge summaries (Day 46 generator), 1144 section-aware chunks; 126 labeled queries for 42 facts: 42 paraphrases (Day 46), 42 keyword searches (Day 47), 42 new clinician shorthand searches
- **Baseline check:** Day 47 hybrid (BM25 + MiniLM, RRF k=60, raw query) on the 84 Day 47 queries: recall@5 0.71, MRR 0.67, the same as Day 47
- **recall@5 / MRR@10, all queries:** BM25 0.72/0.71, MiniLM 0.52/0.49, Day 47 hybrid 0.67/0.62, rewrite 0.72/0.69, multi-query 0.83/0.78, HyDE 0.80/0.72, multi-query + HyDE 0.82/0.77, router 0.78/0.74
- **recall@5 by query type:** Day 47 hybrid: semantic 0.50, keyword 0.93, shorthand 0.57; rewrite: semantic 0.55, keyword 0.93, shorthand 0.69; multi-query: semantic 0.76, keyword 0.93, shorthand 0.81; HyDE: semantic 0.64, keyword 0.93, shorthand 0.83; router: semantic 0.62, keyword 1.00, shorthand 0.71
- **Rewrite:** abbreviation table of 109 entries; 40 of 42 shorthand queries use it; 'OP' read as outpatient (meant osteoporosis); 'hip fx s/p hemiarthroplasty HD2' fell from rank 1 to 5 after the rewrite
- **Multi-query variants:** 0 / 1 / 2 / 3 variants: MRR 0.62 / 0.72 / 0.75 / 0.78 (2 / 4 / 6 / 8 fused lists)
- **HyDE:** paraphrase queries, dense recall@5: question 0.40, HyDE passage 0.64; hybrid with HyDE dense + BM25 on the question: all queries 0.80
- **Router:** rules, no LLM call: accuracy 0.98 (3 of 126 misrouted), 0.64 LLM calls per query, recall@5 0.78
- **Cost and latency:** estimated LLM cost per 1,000 queries (grok-4.3 list price): rewrite $0.14, HyDE $0.19, multi-query $0.25, multi-query + HyDE $0.44, router $0.11; local retrieval about 2 ms per query for the hybrid and 5 ms for multi-query; real LLM latency not measured (mock only)
- **Snowflake estimate (not run):** rewriting all 126 queries with COMPLETE('llama3.1-8b'): about 13,039 tokens, about 0.0017 AI credits (0.132 per 1M tokens), plus X-Small warehouse time

## Why it matters for healthcare data science jobs
Clinical text is full of shorthand, brand names and plain-language questions from people who do not write notes. Search and RAG systems in healthcare often rewrite queries before retrieval, and interviewers ask how you would handle abbreviations and paraphrases. Today you built each technique by hand (a rule rewrite, LLM multi-query with Reciprocal Rank Fusion, HyDE and a router) with a mock LLM that has the same interface as a real API, and you measured each one with recall@k and MRR by query type, plus calls, tokens and latency. After you run it, you can honestly say you built and evaluated query transformation for retrieval on clinical-style practice data and wrote the matching Snowflake Cortex code. It is a learning project on simulated data with a mock LLM, not production experience.

## Docs checked (Dec 3, 2026)
- Snowflake: COMPLETE (SNOWFLAKE.CORTEX), legacy, AI_COMPLETE is the new name: https://docs.snowflake.com/en/sql-reference/functions/complete-snowflake-cortex
- Snowflake: SEARCH_PREVIEW (SNOWFLAKE.CORTEX), constant arguments only: https://docs.snowflake.com/en/sql-reference/functions/search_preview-snowflake-cortex
- Snowflake Service Consumption Table, effective Nov 20, 2026 (AI_COMPLETE llama3.1-8b 0.132 AI credits per 1M input and output tokens): https://www.snowflake.com/legal-files/CreditConsumptionTable.pdf
- HyDE: Gao, Ma, Lin and Callan, Precise Zero-Shot Dense Retrieval without Relevance Labels, 2022 (arXiv 2212.10496).
- Reciprocal Rank Fusion: Cormack, Clarke and Buettcher, SIGIR 2009 (k = 60).
- xAI price in llm_client.py (grok-4.3, $1.25 / $2.50 per 1M tokens) was checked Nov 24, 2026 on Day 41; override with LLM_PRICE_IN_PER_M / LLM_PRICE_OUT_PER_M.
- Versions on the lesson box: numpy 2.5.5, pandas 3.0.6, matplotlib 3.11.2, sentence-transformers 6.3.0, torch 2.15.0 (CPU), pytest 9.2.0, Python 3.13.
- Uncertain: credit rates and model lists change, check the consumption table before running. Token counts are estimates (4 characters per token) from mock answers; real answers, especially HyDE passages, are usually longer.

## Hands-on (60-90 min)
- [ ] pip install -r requirements.txt in conda env ds90. Copy the Day 48 exercise files, including tests/ and .gitignore, into day48/. Optional: pip install sentence-transformers.
- [ ] python queries_gen.py. Open day48_queries.csv: the same fact_id asked three ways. Which one shares the fewest words with the note?
- [ ] Read query_transform.py (snippet 1): ABBR, UNITS, normalize(). Try normalize('DM2 pt w/ SOB').
- [ ] python day48_query_transform.py --dense lsa (numpy only, seconds). With a weak dense leg, which strategy wins?
- [ ] Full run: python day48_query_transform.py. Section 3: recall@5 and MRR for the baseline, rewrite, multi-query and HyDE, by query type.
- [ ] Section 3, shorthand only: why does the dense model struggle most there, and how much does the rewrite recover?
- [ ] Section 4: 0 to 3 multi-query variants. Where does the gain flatten, and what does each variant add in lists, embeddings and ms?
- [ ] Section 5: dense search on the question vs on the HyDE passage. What could a real LLM invent in that passage?
- [ ] Section 6: router accuracy and LLM calls per query. Which queries were misrouted, and did it matter?
- [ ] Section 7: cost table. Which strategy would you ship for a clinical search box, and why?
- [ ] Your turn: map 'OP' to 'osteoporosis' in ABBR and rerun. Look at q109's top 5 before and after.
- [ ] pytest -q (12 passed). Add a test: normalize() leaves a query with no abbreviations unchanged.
- [ ] Optional: put a key in LLM_API_KEY (shell only), run --llm real and compare with the mock. Optional, Snowsight: snowflake_cortex_query_rewrite_note.md on DS90_XS (X-Small, auto-suspend 60).
- [ ] Fill in 'My results' in day48/README.md, check git status (no results_*.csv, no llm_cache_*.json, no keys), then commit and push (snippet 7).

## Code
Exercise files: `exercise/query_transform.py`, `exercise/day48_query_transform.py`, `exercise/queries_gen.py`, `exercise/llm_client.py`, `exercise/hybrid.py`, `exercise/notes_gen.py`, `exercise/chunking.py`, `exercise/retrieval_eval.py`, `exercise/embedders.py`, `exercise/tests/test_query_transform.py`, `exercise/discharge_notes.csv`, `exercise/day48_queries.csv`, `exercise/transformed_queries.csv`, `exercise/pytest.ini`, `exercise/transform_card.json`, `exercise/requirements.txt`, `exercise/snowflake_cortex_query_rewrite_note.md`, `exercise/.gitignore`, `exercise/run_output.txt`, `exercise/README.md`. The Day 46-47 generator, chunker, eval, BM25 and RRF code and the Day 43 LLM client are reused unchanged and included in the exercise folder and the zip.

### 1. Rewrite rules, the MOCK LLM (rewrite, multi-query, HyDE), prompts, cache and router (query_transform.py)
```python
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
```

### 2. The full experiment: every strategy vs the Day 47 hybrid by query type, variant count, HyDE, router, cost and latency (Python)
```python
# Day 48: query transformation for retrieval on (SIMULATED) discharge summaries.
#   python day48_query_transform.py                 # MiniLM dense if installed (else numpy LSA), MOCK LLM (offline, no key)
#   python day48_query_transform.py --dense lsa     # numpy only, seconds
#   python day48_query_transform.py --llm real      # optional: a real OpenAI-compatible LLM, key in LLM_API_KEY / XAI_API_KEY
# Baseline = the Day 47 hybrid: BM25 + dense, Reciprocal Rank Fusion (k = 60) on the RAW query.
# Sections: 1 data, 2 rewrite by hand, 3 every strategy by query type, 4 multi-query count, 5 HyDE, 6 router,
#           7 cost and latency, 8 one query through every strategy, 9 Snowflake estimate (not run)
import argparse, json, time
import numpy as np
import pandas as pd
import embedders as E
import hybrid as H
import llm_client
import query_transform as T
from chunking import chunk_note
from queries_gen import build
from retrieval_eval import first_hit_ranks

TYPES = ["semantic", "keyword", "abbrev"]
SF_PER_M = 0.132          # AI_COMPLETE llama3.1-8b, AI credits per 1M tokens, input and output (consumption table, Nov 20, 2026)


def metrics(ranks):
    r = np.asarray(ranks)
    out = {f"recall@{k}": float(np.mean((r > 0) & (r <= k))) for k in (1, 3, 5, 10)}
    out["mrr@10"] = float(np.mean(np.where(r > 0, 1.0 / np.maximum(r, 1), 0.0)))
    return out


def by_type(ranks, qtypes):
    qtypes = np.asarray(qtypes)
    return {t: metrics(ranks[qtypes == t]) for t in TYPES} | {"all": metrics(ranks)}


class LSA:
    """numpy dense FALLBACK (same as Day 47): TF-IDF squeezed to 128 dimensions with an SVD. Not a neural model."""
    name = "lsa"

    def fit(self, docs, dim=128):
        self.t = E.TfidfEmbedder().fit(docs)
        _, _, Vt = np.linalg.svd(self.t.embed(docs), full_matrices=False)
        self.V = Vt[:dim].T
        return self

    def embed(self, texts):
        Z = self.t.embed(texts) @ self.V
        return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", default="auto", help="st (MiniLM), lsa (numpy fallback) or auto")
    ap.add_argument("--llm", default="mock", help="mock (default, offline) or real (needs LLM_API_KEY / XAI_API_KEY)")
    a = ap.parse_args()
    notes, qdf = build()
    queries = qdf.to_dict("records")
    qtext, qtype, n = [q["query"] for q in queries], qdf.qtype.values, len(queries)
    chunks = []
    for r in notes.itertuples():
        chunks += chunk_note(r.note_id, r.text, "section", max_chars=800, header_prefix=True)
    texts = [c["embed_text"] for c in chunks]
    card = {"queries": n, "chunks": len(chunks), "notes": len(notes), **{f"n_{t}": int((qtype == t).sum()) for t in TYPES}}

    # 1. data
    print(f"== 1. Data: {len(notes)} SIMULATED discharge summaries -> {len(chunks)} section-aware chunks (<= 800 chars, [SECTION] prefix) ==")
    print(f"  {n} labeled queries: " + ", ".join(f"{card['n_' + t]} {t}" for t in TYPES) + " (same 42 facts, three ways of asking)")
    for r in qdf[qdf.fact_id == 1].itertuples():
        print(f"  {r.qtype:8s} q{r.qid}: {r.query!r}")
    print(f"  relevant = note {queries[0]['note_id']} AND the chunk contains {queries[0]['key']!r}")
    print("  (one query = 0.024 of recall within a 42-query type, 0.008 across all 126)\n")

    # 2. rewrite by hand: rules first, then the LLM
    llm = T.get_llm(a.llm)
    tr = T.Transformer(llm, f"llm_cache_{llm.name}.json" if llm.name != "mock" else None)
    print(f"== 2. Query rewriting and normalization (LLM = {'MOCK, offline, deterministic' if llm.name == 'mock' else 'real ' + llm_client.MODEL}) ==")
    ab = qdf[qdf.qtype == "abbrev"]
    n_hit = int(sum(bool(T.abbreviations_in(q)) for q in ab["query"]))
    print(f"  abbreviation table: {len(T.ABBR)} entries; {n_hit} of {len(ab)} abbrev queries contain at least one known abbreviation")
    ex_ids = [1, 41, 8, 12, 25]
    ex = []
    for f in ex_ids:
        q = ab[ab.fact_id == f]["query"].iloc[0]
        ex.append({"query": q, "rules": T.normalize(q), "llm_rewrite": tr("rewrite", q)})
        print(f"  {q!r}\n     rules -> {ex[-1]['rules']!r}")
        if llm.name != "mock":
            print(f"     LLM   -> {ex[-1]['llm_rewrite']!r}")
    print("  note the last one: a context-free table reads OP as 'outpatient'; here it meant osteoporosis\n")
    card["rewrite_examples"], card["abbr_entries"], card["abbr_hit"] = ex, len(T.ABBR), n_hit

    # every LLM transformation, once per query (cached; the log only counts real calls)
    t0 = time.perf_counter()
    RW = [tr("rewrite", q) for q in qtext]
    MQ = [tr("multi", q) for q in qtext]
    HY = [tr("hyde", q) for q in qtext]
    t_llm = time.perf_counter() - t0
    tr.save()
    pd.DataFrame({"qid": qdf.qid, "qtype": qtype, "query": qtext, "route": [T.route(q) for q in qtext], "rewrite": RW,
                  "multi_1": [m[0] if len(m) > 0 else "" for m in MQ], "multi_2": [m[1] if len(m) > 1 else "" for m in MQ],
                  "multi_3": [m[2] if len(m) > 2 else "" for m in MQ], "hyde": HY}).to_csv("transformed_queries.csv", index=False)

    # dense model + keyword index
    dense_name = a.dense
    if dense_name in ("auto", "st"):
        try:
            emb = E.STEmbedder()
            dense_name = "st"
        except Exception as e:
            if a.dense == "st":
                raise
            print(f"(sentence-transformers not available: {type(e).__name__}; using the numpy LSA fallback)")
            dense_name = "lsa"
    if dense_name == "lsa":
        emb = LSA().fit(texts)
    label = {"st": "MiniLM", "lsa": "LSA (numpy fallback)"}[dense_name]
    C = emb.embed(texts)
    bm = H.BM25().fit(texts)
    card["dense"], card["dense_label"] = dense_name, label

    def D(strings):
        return emb.embed(list(strings)) @ C.T

    def K(strings):
        return bm.score_many(list(strings))

    def fuse_multi(n_var):
        qs = [[qtext[i]] + MQ[i][:n_var] for i in range(n)]
        flat = [s for q in qs for s in q]
        Df, Kf = D(flat), K(flat)
        S, j = np.zeros((n, len(chunks))), 0
        for i, q in enumerate(qs):
            S[i] = H.rrf(Df[j:j + len(q)], Kf[j:j + len(q)], k=60).sum(axis=0) if len(q) else 0
            j += len(q)
        return S

    # ranks: each strategy timed end to end on the retrieval side (embed + BM25 + fusion); LLM time is separate
    strategies = {
        "BM25 (raw)": lambda: K(qtext),
        f"dense {label} (raw)": lambda: D(qtext),
        "hybrid RRF (Day 47 baseline)": lambda: H.rrf(D(qtext), K(qtext), k=60),
        "rewrite + hybrid": lambda: H.rrf(D(RW), K(RW), k=60),
        "multi-query (3) + RRF": lambda: fuse_multi(3),
        "HyDE + hybrid": lambda: H.rrf(D(HY), K(qtext), k=60),
        "multi-query + HyDE": lambda: fuse_multi(3) + H.rrf(D(HY), k=60),
    }
    R, ms = {}, {}
    for name, fn in strategies.items():
        t0 = time.perf_counter()
        S = fn()
        ms[name] = (time.perf_counter() - t0) / n * 1000
        R[name] = first_hit_ranks(S, chunks, queries, 10)

    # 3. every strategy by query type
    print(f"== 3. Every strategy by query type (dense = {label}; baseline = Day 47 hybrid RRF k=60 on the raw query) ==")
    summ = [{"method": m, "qtype": t, **v} for m, r in R.items() for t, v in by_type(r, qtype).items()]
    smd = pd.DataFrame(summ)
    order = list(R)
    piv = smd.pivot(index="method", columns="qtype", values="recall@5").loc[order, TYPES + ["all"]]
    piv.columns = [f"R@5 {c}" for c in piv.columns]
    piv["MRR all"] = smd[smd.qtype == "all"].set_index("method").loc[order, "mrr@10"]
    print(piv.to_string(float_format="{:.2f}".format))
    mp = smd.pivot(index="method", columns="qtype", values="mrr@10").loc[order, TYPES]
    mp.columns = [f"MRR {c}" for c in mp.columns]
    print(mp.to_string(float_format="{:.2f}".format))
    d47 = metrics(R["hybrid RRF (Day 47 baseline)"][qtype != "abbrev"])
    print(f"  check: baseline on the 84 Day 47 queries only -> R@5 {d47['recall@5']:.2f}, MRR {d47['mrr@10']:.2f} (Day 47 reported 0.71 / 0.67 with MiniLM)")
    base = R["hybrid RRF (Day 47 baseline)"]
    for m in order[3:]:
        up, down = int(np.sum((R[m] > 0) & ((base == 0) | (R[m] < base)))), int(np.sum((base > 0) & ((R[m] == 0) | (R[m] > base))))
        print(f"  {m:24s} vs baseline: first hit moved up for {up} queries, down for {down}")
    card["d47_check"] = d47
    print()

    # 4. how many multi-query variants?
    print("== 4. Multi-query: original + N LLM variants, each searched by BM25 and dense, all lists fused with RRF ==")
    mv = []
    for nv in range(4):
        t0 = time.perf_counter()
        r = first_hit_ranks(fuse_multi(nv), chunks, queries, 10)
        el = (time.perf_counter() - t0) / n * 1000
        for t, v in by_type(r, qtype).items():
            mv.append({"variants": nv, "lists": 2 * (nv + 1), "qtype": t, **v, "ms_per_query": el})
    mvd = pd.DataFrame(mv)
    tab = mvd.pivot(index="variants", columns="qtype", values="recall@5")[TYPES + ["all"]]
    tab.columns = [f"R@5 {c}" for c in tab.columns]
    tab["MRR all"] = mvd[mvd.qtype == "all"].set_index("variants")["mrr@10"]
    tab["lists"] = mvd[mvd.qtype == "all"].set_index("variants")["lists"]
    tab["ms/query"] = mvd[mvd.qtype == "all"].set_index("variants")["ms_per_query"]
    print(tab.to_string(float_format="{:.2f}".format))
    print("  variants = 0 is the Day 47 baseline; each variant adds 2 searches and 1 query embedding, the LLM call is one call for all 3")
    i0 = int(qdf.index[(qdf.fact_id == 1) & (qdf.qtype == "semantic")][0])
    print(f"  variants for q{queries[i0]['qid']}: " + " | ".join(repr(v) for v in MQ[i0]))
    card["multi"] = mv
    print()

    # 5. HyDE
    print("== 5. HyDE: embed a hypothetical answer passage instead of the question ==")
    rd_raw = first_hit_ranks(D(qtext), chunks, queries, 10)
    rd_hy = first_hit_ranks(D(HY), chunks, queries, 10)
    hy = []
    for name, r in [(f"dense {label}, question", rd_raw), (f"dense {label}, HyDE passage", rd_hy),
                    ("hybrid, question (baseline)", base), ("hybrid, HyDE dense + BM25 question", R["HyDE + hybrid"])]:
        for t, v in by_type(r, qtype).items():
            hy.append({"method": name, "qtype": t, **v})
    hyd = pd.DataFrame(hy)
    ho = list(dict.fromkeys(hyd.method))
    tab = hyd.pivot(index="method", columns="qtype", values="recall@5").loc[ho, TYPES + ["all"]]
    tab.columns = [f"R@5 {c}" for c in tab.columns]
    tab["MRR all"] = hyd[hyd.qtype == "all"].set_index("method").loc[ho, "mrr@10"]
    print(tab.to_string(float_format="{:.2f}".format))
    print(f"  q{queries[i0]['qid']} question: {qtext[i0]!r}\n        HyDE passage: {HY[i0]!r}")
    print("  risk: a real LLM may invent details (a dose, a date) that pull in the WRONG patient; keep BM25 on the original words")
    card["hyde"] = hy
    print()

    # 6. router
    print("== 6. Router: rules pick one strategy per query (no LLM call for the decision) ==")
    rt = np.array([T.route(q) for q in qtext])
    cm = pd.crosstab(pd.Series(qtype, name="true type"), pd.Series(rt, name="routed as")).reindex(index=TYPES, columns=TYPES, fill_value=0)
    print(cm.to_string())
    acc = float(np.mean(rt == qtype))
    print(f"  routing accuracy {acc:.2f}; routes: " + "; ".join(f"{k} -> {v}" for k, v in T.ROUTES.items()))
    pick = {"abbrev": "rewrite + hybrid", "keyword": "BM25 (raw)", "semantic": "HyDE + hybrid"}
    R["router (rules)"] = np.array([R[pick[rt[i]]][i] for i in range(n)])
    calls_router = float(np.mean([0 if x == "keyword" else 1 for x in rt]))
    ms["router (rules)"] = float(np.mean([ms[pick[x]] for x in rt]))
    for t, v in by_type(R["router (rules)"], qtype).items():
        summ.append({"method": "router (rules)", "qtype": t, **v})
    smd = pd.DataFrame(summ)
    best_fixed = {t: smd[(smd.qtype == t) & (smd.method != "router (rules)")].sort_values(["mrr@10", "recall@5"], ascending=False).iloc[0] for t in TYPES}
    for t in TYPES:
        rr = smd[(smd.method == "router (rules)") & (smd.qtype == t)].iloc[0]
        bb = smd[(smd.method == "hybrid RRF (Day 47 baseline)") & (smd.qtype == t)].iloc[0]
        print(f"  {t:8s}: router R@5 {rr['recall@5']:.2f} MRR {rr['mrr@10']:.2f} | baseline {bb['recall@5']:.2f} / {bb['mrr@10']:.2f} | "
              f"best fixed (picked after the fact) {best_fixed[t]['method']} {best_fixed[t]['recall@5']:.2f} / {best_fixed[t]['mrr@10']:.2f}")
    ra = metrics(R["router (rules)"])
    print(f"  all: router R@5 {ra['recall@5']:.2f}, MRR {ra['mrr@10']:.2f}, with {calls_router:.2f} LLM calls per query on average")
    card["router"] = {"confusion": cm.to_dict(), "accuracy": acc, "llm_calls": calls_router,
                      "best_fixed": {t: str(best_fixed[t]["method"]) for t in TYPES}}
    print()

    # 7. cost and latency
    print("== 7. Cost and latency per query: what each strategy adds on top of retrieval ==")
    lg = pd.DataFrame(tr.log) if tr.log else pd.DataFrame(columns=["task", "seconds", "prompt_tokens", "completion_tokens"])
    per = {t: lg[lg.task == t][["prompt_tokens", "completion_tokens", "seconds"]].mean() if (lg.task == t).any() else pd.Series(
        {"prompt_tokens": 0.0, "completion_tokens": 0.0, "seconds": 0.0}) for t in ["rewrite", "multi", "hyde"]}
    uses = {"BM25 (raw)": ([], 0), f"dense {label} (raw)": ([], 1), "hybrid RRF (Day 47 baseline)": ([], 1),
            "rewrite + hybrid": (["rewrite"], 1), "multi-query (3) + RRF": (["multi"], 4), "HyDE + hybrid": (["hyde"], 1),
            "multi-query + HyDE": (["multi", "hyde"], 5)}
    share = {t: float(np.mean(rt == t)) for t in TYPES}
    cost = []
    for m in order + ["router (rules)"]:
        if m == "router (rules)":
            pt = share["abbrev"] * per["rewrite"].prompt_tokens + share["semantic"] * per["hyde"].prompt_tokens
            ct = share["abbrev"] * per["rewrite"].completion_tokens + share["semantic"] * per["hyde"].completion_tokens
            calls, embeds = calls_router, share["abbrev"] + share["semantic"]
            llm_s = share["abbrev"] * per["rewrite"].seconds + share["semantic"] * per["hyde"].seconds
        else:
            tasks, embeds = uses[m]
            calls = len(tasks)
            pt = sum(per[t].prompt_tokens for t in tasks)
            ct = sum(per[t].completion_tokens for t in tasks)
            llm_s = sum(per[t].seconds for t in tasks)
        usd = (pt * llm_client.PRICE_IN + ct * llm_client.PRICE_OUT) / 1e6 * 1000
        cost.append({"method": m, "llm_calls": calls, "query_embeds": embeds, "prompt_tokens": pt, "completion_tokens": ct,
                     "retrieval_ms": ms[m], "llm_ms_measured": llm_s * 1000, "usd_per_1k_queries": usd,
                     "sf_credits_per_1k_queries": (pt + ct) / 1e6 * SF_PER_M * 1000,
                     "recall@5": metrics(R[m])["recall@5"], "mrr@10": metrics(R[m])["mrr@10"]})
    cdf = pd.DataFrame(cost)
    print(cdf.to_string(index=False, float_format="{:.2f}".format, formatters={
        "usd_per_1k_queries": "{:.3f}".format, "sf_credits_per_1k_queries": "{:.4f}".format, "llm_ms_measured": "{:.3f}".format}))
    print(f"  tokens are estimates (about 4 characters per token) from the real prompts and the {llm.name} answers; "
          f"USD at ${llm_client.PRICE_IN}/${llm_client.PRICE_OUT} per 1M in/out ({llm_client.MODEL} list price in llm_client.py)")
    if llm.name == "mock":
        print("  llm_ms is the MOCK's time (no network). A real call adds a network round trip per call: run --llm real to measure it")
    print(f"  all LLM transformations for {n} queries took {t_llm:.2f} s ({len(tr.log)} calls; repeats come from the cache for free, and with --llm real the cache is saved to disk)")
    card["cost"], card["price"] = cost, {"in": llm_client.PRICE_IN, "out": llm_client.PRICE_OUT, "model": llm_client.MODEL, "sf_per_m": SF_PER_M}
    print()

    # 8. one query through every strategy
    print("== 8. Where the right chunk lands, strategy by strategy (rank 0 = not in the top 10) ==")
    names = order + ["router (rules)"]
    tr_rows = []
    hurt = next((i for i in range(n) if 0 < base[i] <= 3 and (R["rewrite + hybrid"][i] == 0 or R["rewrite + hybrid"][i] > base[i] + 2)), None)
    helped = next((i for i in range(n) if qtype[i] == "abbrev" and base[i] == 0 and 0 < R["rewrite + hybrid"][i] <= 3), None)
    sem = next((i for i in range(n) if qtype[i] == "semantic" and base[i] == 0 and 0 < R["HyDE + hybrid"][i] <= 5), None)
    for i in [x for x in (helped, sem, hurt) if x is not None]:
        row = {"qid": int(queries[i]["qid"]), "qtype": qtype[i], "query": qtext[i], "rewrite": RW[i], **{m: int(R[m][i]) for m in names}}
        tr_rows.append(row)
        print(f"  q{row['qid']} ({row['qtype']}) {row['query']!r}\n    rewrite: {row['rewrite']!r}")
        print("    " + "  ".join(f"{m}: {row[m]}" for m in names))
    card["trace"] = tr_rows
    print()

    # 9. Snowflake estimate (SQL in snowflake_cortex_query_rewrite_note.md, NOT run here)
    rw_tok = float(per["rewrite"].prompt_tokens + per["rewrite"].completion_tokens)
    print("== 9. Snowflake estimate (NOT run; SQL in snowflake_cortex_query_rewrite_note.md) ==")
    print(f"  rewriting all {n} queries with SNOWFLAKE.CORTEX.COMPLETE('llama3.1-8b', ...): about {rw_tok * n:,.0f} tokens "
          f"-> about {rw_tok * n / 1e6 * SF_PER_M:.4f} AI credits ({SF_PER_M} per 1M tokens), plus X-Small warehouse time (AUTO_SUSPEND = 60)")
    print("  the Cortex Search service itself costs the same as Day 47 (serving per GB-month while resumed): suspend or drop it after")
    card["snowflake"] = {"queries": n, "tokens": rw_tok * n, "credits": rw_tok * n / 1e6 * SF_PER_M, "per_m": SF_PER_M}

    smd.to_csv("results_summary.csv", index=False)
    cdf.to_csv("results_cost.csv", index=False)
    card["summary"] = summ
    card["llm"] = llm.name
    json.dump(card, open("transform_card.json", "w"), indent=1, default=float)
    print("\nwrote transform_card.json, transformed_queries.csv, results_summary.csv, results_cost.csv")


if __name__ == "__main__":
    main()
```

### 3. Unit tests for rewriting, the mock LLM, fusion, the router and the query set (pytest)
```python
# Day 48: unit tests for query rewriting, the mock LLM, multi-query fusion, HyDE, the router and the query set.
# No network, no model, no key.   pytest -q
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
import hybrid as H
import query_transform as T
from queries_gen import ABBREV, KEYWORD, build


def test_expands_common_clinical_abbreviations():
    assert T.normalize("CHF pt w/ SOB") == "congestive heart failure patient with shortness of breath"
    assert T.normalize("DM2 hold metformin") == "type 2 diabetes hold metformin"
    assert "insulin glargine 22 units at bedtime" in T.normalize("lantus 22u qHS")  # brand -> generic, compact units


def test_whole_tokens_only_and_unknown_words_pass_through():
    assert T.normalize("chfx optimal pts") == "chfx optimal patients"   # 'op' inside 'optimal' is not touched
    assert T.normalize("tenecteplase 95 minutes") == "tenecteplase 95 minutes"


def test_units_and_numbers():
    assert T.normalize("pulm rehab 3x/wk") == "pulmonary rehabilitation three times a week"
    assert T.normalize("pred 40 x5d") == "prednisone 40 for 5 days"
    assert T.normalize("wt gain >3 lb/day") == "weight gain more than 3 pounds in a day"
    assert T.normalize("hip fx HD2") == "hip fracture hospital day 2"


def test_context_free_table_can_be_wrong():
    # OP means osteoporosis here, but a lookup table has one meaning per key: a known failure mode of rule rewrites
    assert T.normalize("OP on fosamax") == "outpatient on alendronate"


def test_mock_llm_shape_and_determinism():
    m = T.MockQueryLLM()
    msgs = [{"role": "system", "content": T.SYSTEM}, {"role": "user", "content": T.PROMPTS["rewrite"].format(q="CHF pt")}]
    r1, r2 = m.chat(msgs), m.chat(msgs)
    assert r1["choices"][0]["message"]["content"] == r2["choices"][0]["message"]["content"] == "congestive heart failure patient"
    assert r1["choices"][0]["finish_reason"] == "stop" and r1["usage"]["total_tokens"] > 0


def test_multi_query_parse_json_and_fallback():
    assert T.parse("multi", '{"queries": ["a", "b", "c", "d"]}') == ["a", "b", "c"]
    assert T.parse("multi", "Here you go:\n1. heart failure\n2) furosemide") == ["Here you go:", "heart failure", "furosemide"]
    out = json.loads(T.MockQueryLLM().answer("multi", "water pill dose raised"))["queries"]
    assert len(out) == 3 and "furosemide" in out[1]


def test_hyde_passage_has_section_label_and_no_new_numbers():
    p = T.MockQueryLLM().answer("hyde", "Which patient had the water pill dose raised to twice a day?")
    assert p.startswith("[MEDICATIONS]") and "furosemide" in p
    assert not any(ch.isdigit() for ch in p)


def test_transformer_caches_calls():
    tr = T.Transformer(T.MockQueryLLM())
    tr("rewrite", "SOB"); tr("rewrite", "SOB"); tr("hyde", "SOB")
    assert len(tr.log) == 2 and tr.llm.calls == 2


def test_rrf_over_many_lists():
    A = np.array([[3.0, 2.0, 1.0], [1.0, 2.0, 3.0]])
    F = H.rrf(A, A, k=60).sum(axis=0)       # two query variants, rows fused into one list
    assert F[0] == pytest.approx(2 / 61 + 2 / 63) and F[0] == pytest.approx(F[2])


def test_router_rules():
    assert T.route("CHF pt w/ SOB, lasix incr to 40 BID") == "abbrev"
    assert T.route("lactate 4.8") == "keyword"
    assert T.route("When should the urine culture be rechecked after the kidney infection?") == "semantic"


def test_real_llm_needs_a_key(monkeypatch):
    for k in ("LLM_API_KEY", "XAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    assert T.get_llm("mock").name == "mock"
    with pytest.raises(SystemExit):
        T.get_llm("real")


def test_query_set():
    notes, q = build()
    assert len(q) == 126 and q.groupby("fact_id").size().eq(3).all()
    assert len(ABBREV) == len(KEYWORD) == 42
    text = notes.set_index("note_id").text
    for r in q.itertuples():
        assert r.key in text[r.note_id]                     # every planted fact is really in its note
    assert sum(bool(T.abbreviations_in(x)) for x in ABBREV) >= 38  # nearly every shorthand query uses the table
```

### 4. Three query types for the same facts, including clinician shorthand (queries_gen.py)
```python
# Day 48: three kinds of questions over the SAME 80 simulated discharge summaries (notes_gen.py from Day 46).
#   semantic  the 42 Day 46 queries: plain-language paraphrases ("water pill dose raised") that share few words with the note
#   keyword   the 42 Day 47 searches: exact drug names, lab values, rare terms ("furosemide 40 mg", "lactate 4.8")
#   abbrev    42 NEW clinician shorthand searches for the same facts ("CHF pt w/ SOB, lasix incr to 40 BID"):
#             abbreviations, brand names and compact units, the way notes are often searched by clinicians and coders
# Each query targets one planted fact (fact_id), so the relevance rule is unchanged from Day 46: right note AND the
# whole key phrase inside the retrieved chunk.
#   python queries_gen.py   -> discharge_notes.csv, day48_queries.csv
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
    q.to_csv("day48_queries.csv", index=False)
    print(f"{len(notes)} notes; {len(q)} queries " + ", ".join(f"{(q.qtype == t).sum()} {t}" for t in ["semantic", "keyword", "abbrev"]))
```

### 5. The same idea in Snowflake: SNOWFLAKE.CORTEX.COMPLETE rewrites queries, then Cortex Search (reference SQL, run in Snowsight)
```sql
-- Day 48: rewrite queries with Cortex COMPLETE, then search (reference, not run by the lesson bot)
CREATE WAREHOUSE IF NOT EXISTS DS90_XS
  WAREHOUSE_SIZE = 'XSMALL' AUTO_SUSPEND = 60 AUTO_RESUME = TRUE INITIALLY_SUSPENDED = TRUE;
USE WAREHOUSE DS90_XS;
CREATE SCHEMA IF NOT EXISTS DS90.DAY48;
USE SCHEMA DS90.DAY48;

-- 1. Batch rewrite: one COMPLETE call per query (shorthand and plain-language queries for notes 1-30 only)
CREATE OR REPLACE TABLE QUERY_REWRITES AS
SELECT QID, QTYPE, NOTE_ID, KEY, QUERY,
       TRIM(SNOWFLAKE.CORTEX.COMPLETE('llama3.1-8b',
         'You help search SIMULATED hospital discharge summaries. Rewrite the search query as one clear search query. ' ||
         'Expand clinical abbreviations, use generic drug names, keep numbers exactly as written, add no new facts. ' ||
         'Return only the query.\n<query>' || QUERY || '</query>')) AS REWRITE
FROM DAY48_QUERIES
WHERE NOTE_ID <= 30 AND QTYPE IN ('abbrev', 'semantic');
-- same with the newer function name:  AI_COMPLETE('llama3.1-8b', <same prompt>)

SELECT QTYPE, QUERY, REWRITE FROM QUERY_REWRITES ORDER BY QID LIMIT 20;   -- read them: did OP become osteoporosis?

-- 2. Multi-query: three phrasings as JSON in one call (parse with TRY_PARSE_JSON; models sometimes add extra text)
SELECT QID, QUERY,
       TRY_PARSE_JSON(SNOWFLAKE.CORTEX.COMPLETE('llama3.1-8b',
         'Write 3 different search queries for the same need: (1) abbreviations expanded, (2) clinical terms a discharge ' ||
         'summary would use, (3) a short keyword version. Return only JSON {"queries": [q1, q2, q3]}.\n<query>' ||
         QUERY || '</query>')):queries AS VARIANTS
FROM DAY48_QUERIES WHERE QID = 85;

-- 3. Search: raw vs rewritten (SEARCH_PREVIEW takes constants, so paste the REWRITE text from step 1)
SELECT r.INDEX + 1 AS RANK, r.VALUE:NOTE_ID::INT AS NOTE_ID, LEFT(r.VALUE:CHUNK_TEXT::VARCHAR, 90) AS PREVIEW
FROM TABLE(FLATTEN(PARSE_JSON(SNOWFLAKE.CORTEX.SEARCH_PREVIEW('DS90.DAY47.NOTE_SEARCH',
  '{"query": "CHF pt w/ SOB, lasix incr to 40 BID", "columns": ["CHUNK_TEXT", "NOTE_ID"], "limit": 5}'))['results'])) r;

SELECT r.INDEX + 1 AS RANK, r.VALUE:NOTE_ID::INT AS NOTE_ID, LEFT(r.VALUE:CHUNK_TEXT::VARCHAR, 90) AS PREVIEW
FROM TABLE(FLATTEN(PARSE_JSON(SNOWFLAKE.CORTEX.SEARCH_PREVIEW('DS90.DAY47.NOTE_SEARCH',
  '{"query": "congestive heart failure patient with shortness of breath, furosemide increased to 40 twice daily",
    "columns": ["CHUNK_TEXT", "NOTE_ID"], "limit": 5}'))['results'])) r;

-- 4. Clean up: suspend serving, then the warehouse
ALTER CORTEX SEARCH SERVICE DS90.DAY47.NOTE_SEARCH SUSPEND SERVING;
ALTER WAREHOUSE DS90_XS SUSPEND;
```

### 6. Score raw vs rewrite vs multi-query on Cortex Search with recall@k and MRR (reference Python, Snowpark + snowflake.core)
```python
# Day 48: rewrite with Cortex COMPLETE, then Cortex Search, then score (reference, not run by the lesson bot)
# pip install snowflake snowflake-snowpark-python
import json
import pandas as pd
from snowflake.core import Root
from snowflake.snowpark import Session

session = Session.builder.config("connection_name", "ds90").create()  # reads ~/.snowflake/connections.toml on YOUR machine
svc = Root(session).databases["DS90"].schemas["DAY47"].cortex_search_services["NOTE_SEARCH"]
q = pd.read_csv("day48_queries.csv").query("note_id <= 30")
MODEL, cache = "llama3.1-8b", {}


def complete(prompt):
    if prompt not in cache:  # never pay twice for the same prompt
        cache[prompt] = session.sql("SELECT SNOWFLAKE.CORTEX.COMPLETE(?, ?)", params=[MODEL, prompt]).collect()[0][0].strip()
    return cache[prompt]


def rewrite(text):
    return complete("Rewrite the search query as one clear search query. Expand clinical abbreviations, use generic drug "
                    f"names, keep numbers exactly as written, add no new facts. Return only the query.\n<query>{text}</query>")


def variants(text):
    out = complete("Write 3 different search queries for the same need. Return only JSON {\"queries\": [q1, q2, q3]}."
                   f"\n<query>{text}</query>")
    try:
        return json.loads(out[out.find("{"): out.rfind("}") + 1])["queries"][:3]
    except ValueError:
        return []


def hits(text):
    return svc.search(query=text, columns=["CHUNK_TEXT", "NOTE_ID"], limit=10).results


def first_rank(results, row):
    for i, h in enumerate(results, 1):
        if int(h["NOTE_ID"]) == row.note_id and row.key in " ".join(h["CHUNK_TEXT"].split()):
            return i
    return 0


def rrf(lists, k=60):
    score, keep = {}, {}
    for res in lists:
        for rank, h in enumerate(res, 1):
            key = (int(h["NOTE_ID"]), h["CHUNK_TEXT"])
            score[key] = score.get(key, 0) + 1 / (k + rank)
            keep[key] = h
    return [keep[x] for x in sorted(score, key=score.get, reverse=True)][:10]


rows = []
for row in q.itertuples():
    rows.append({"qtype": row.qtype,
                 "raw": first_rank(hits(row.query), row),
                 "rewrite": first_rank(hits(rewrite(row.query)), row),
                 "multi": first_rank(rrf([hits(v) for v in [row.query] + variants(row.query)]), row)})
df = pd.DataFrame(rows)
for col in ["raw", "rewrite", "multi"]:
    r = df[col]
    print(f"{col:8s} R@5 {((r > 0) & (r <= 5)).mean():.2f}  MRR {(1 / r.where(r > 0)).fillna(0).mean():.2f}")
print(df.groupby("qtype")[["raw", "rewrite", "multi"]].agg(lambda r: ((r > 0) & (r <= 5)).mean()).round(2))
session.close()
```

### 7. Push to GitHub
```bash
cd ~/ds-genai-90-days
mkdir -p day48        # copy the exercise files, including tests/ and .gitignore, into day48/
cd day48 && pip install -r requirements.txt
python queries_gen.py && python day48_query_transform.py && pytest -q && cd ..
git status            # check: no results_*.csv, llm_cache_*.json, .env or keys
git add day48
git commit -m "Day 48: query transformation for retrieval: abbreviation rewrite, multi-query RRF, HyDE, rule router, recall@k and MRR by query type"
git push
```

## Local run output (lesson box)
```
(system Python 3.13: numpy, pandas; no sentence-transformers; no LLM key: MOCK LLM)
$ python3 queries_gen.py
80 notes; 126 queries 42 semantic, 42 keyword, 42 abbrev

$ python3 day48_query_transform.py --dense lsa
== 3. Every strategy by query type (dense = LSA (numpy fallback); baseline = Day 47 hybrid RRF k=60 on the raw query) ==
                                  R@5 semantic  R@5 keyword  R@5 abbrev  R@5 all  MRR all
method                                                                                   
BM25 (raw)                                0.45         1.00        0.71     0.72     0.71
dense LSA (numpy fallback) (raw)          0.19         0.67        0.33     0.40     0.37
hybrid RRF (Day 47 baseline)              0.19         0.81        0.38     0.46     0.44
rewrite + hybrid                          0.19         0.81        0.43     0.48     0.44
multi-query (3) + RRF                     0.33         0.81        0.74     0.63     0.57
HyDE + hybrid                             0.38         0.86        0.67     0.63     0.58
multi-query + HyDE                        0.38         0.79        0.64     0.60     0.56
                                  MRR semantic  MRR keyword  MRR abbrev
method                                                                 
BM25 (raw)                                0.42         1.00        0.71
dense LSA (numpy fallback) (raw)          0.18         0.63        0.30
hybrid RRF (Day 47 baseline)              0.18         0.77        0.37
rewrite + hybrid                          0.18         0.77        0.36
multi-query (3) + RRF                     0.28         0.76        0.68
HyDE + hybrid                             0.38         0.79        0.57
multi-query + HyDE                        0.31         0.76        0.63
  check: baseline on the 84 Day 47 queries only -> R@5 0.50, MRR 0.48 (Day 47 reported 0.71 / 0.67 with MiniLM)
  rewrite + hybrid         vs baseline: first hit moved up for 12 queries, down for 12
  multi-query (3) + RRF    vs baseline: first hit moved up for 34 queries, down for 6
  HyDE + hybrid            vs baseline: first hit moved up for 41 queries, down for 15
  multi-query + HyDE       vs baseline: first hit moved up for 34 queries, down for 13

(separate venv: + sentence-transformers 6.3.0, torch 2.15.0 CPU, all-MiniLM-L6-v2; MOCK LLM)
$ python day48_query_transform.py
== 1. Data: 80 SIMULATED discharge summaries -> 1144 section-aware chunks (<= 800 chars, [SECTION] prefix) ==
  126 labeled queries: 42 semantic, 42 keyword, 42 abbrev (same 42 facts, three ways of asking)
  semantic q1: 'Which patient had the water pill dose raised to twice a day for leg swelling that would not go down?'
  keyword  q43: 'furosemide 40 mg'
  abbrev   q85: 'CHF pt w/ SOB, lasix incr to 40 BID'
  relevant = note 1 AND the chunk contains 'Furosemide was increased to 40 mg twice daily'
  (one query = 0.024 of recall within a 42-query type, 0.008 across all 126)

== 2. Query rewriting and normalization (LLM = MOCK, offline, deterministic) ==
  abbreviation table: 109 entries; 40 of 42 abbrev queries contain at least one known abbreviation
  'CHF pt w/ SOB, lasix incr to 40 BID'
     rules -> 'congestive heart failure patient with shortness of breath, furosemide increased to 40 twice daily'
  'DM2 hold metformin 48h post CT contrast'
     rules -> 'type 2 diabetes hold metformin 48 hour post CT contrast'
  'DKA pt lantus 22u qHS'
     rules -> 'diabetic ketoacidosis patient insulin glargine 22 units at bedtime'
  "AFib pt ASA d/c'd, bleeding risk on DOAC"
     rules -> 'atrial fibrillation patient aspirin stopped, bleeding risk on anticoagulant'
  'OP on fosamax since 2021'
     rules -> 'outpatient on alendronate since 2021'
  note the last one: a context-free table reads OP as 'outpatient'; here it meant osteoporosis

== 3. Every strategy by query type (dense = MiniLM; baseline = Day 47 hybrid RRF k=60 on the raw query) ==
                              R@5 semantic  R@5 keyword  R@5 abbrev  R@5 all  MRR all
method                                                                               
BM25 (raw)                            0.45         1.00        0.71     0.72     0.71
dense MiniLM (raw)                    0.40         0.81        0.36     0.52     0.49
hybrid RRF (Day 47 baseline)          0.50         0.93        0.57     0.67     0.62
rewrite + hybrid                      0.55         0.93        0.69     0.72     0.69
multi-query (3) + RRF                 0.76         0.93        0.81     0.83     0.78
HyDE + hybrid                         0.64         0.93        0.83     0.80     0.72
multi-query + HyDE                    0.74         0.93        0.79     0.82     0.77
                              MRR semantic  MRR keyword  MRR abbrev
method                                                             
BM25 (raw)                            0.42         1.00        0.71
dense MiniLM (raw)                    0.35         0.81        0.31
hybrid RRF (Day 47 baseline)          0.43         0.91        0.52
rewrite + hybrid                      0.48         0.91        0.68
multi-query (3) + RRF                 0.63         0.91        0.80
HyDE + hybrid                         0.53         0.87        0.75
multi-query + HyDE                    0.68         0.89        0.76
  check: baseline on the 84 Day 47 queries only -> R@5 0.71, MRR 0.67 (Day 47 reported 0.71 / 0.67 with MiniLM)
  rewrite + hybrid         vs baseline: first hit moved up for 19 queries, down for 6
  multi-query (3) + RRF    vs baseline: first hit moved up for 37 queries, down for 2
  HyDE + hybrid            vs baseline: first hit moved up for 31 queries, down for 14
  multi-query + HyDE       vs baseline: first hit moved up for 36 queries, down for 10

== 4. Multi-query: original + N LLM variants, each searched by BM25 and dense, all lists fused with RRF ==
          R@5 semantic  R@5 keyword  R@5 abbrev  R@5 all  MRR all  lists  ms/query
variants                                                                          
0                 0.50         0.93        0.57     0.67     0.62      2      1.60
1                 0.55         0.93        0.83     0.77     0.72      4      2.47
2                 0.62         0.93        0.83     0.79     0.75      6      3.55
3                 0.76         0.93        0.81     0.83     0.78      8      6.40
  variants = 0 is the Day 47 baseline; each variant adds 2 searches and 1 query embedding, the LLM call is one call for all 3
  variants for q1: 'Which patient had the water pill dose raised to twice a day for leg swelling that would not go down?' | 'Which patient had the diuretic furosemide dose increased to twice a day for ankle swelling edema that would not go down?' | 'diuretic furosemide dose increased twice day ankle swelling edema would not go down'

== 5. HyDE: embed a hypothetical answer passage instead of the question ==
                                    R@5 semantic  R@5 keyword  R@5 abbrev  R@5 all  MRR all
method                                                                                     
dense MiniLM, question                      0.40         0.81        0.36     0.52     0.49
dense MiniLM, HyDE passage                  0.64         0.79        0.62     0.68     0.63
hybrid, question (baseline)                 0.50         0.93        0.57     0.67     0.62
hybrid, HyDE dense + BM25 question          0.64         0.93        0.83     0.80     0.72
  q1 question: 'Which patient had the water pill dose raised to twice a day for leg swelling that would not go down?'
        HyDE passage: '[MEDICATIONS] Had the diuretic furosemide dose increased to twice a day for ankle swelling edema that would not go down.'
  risk: a real LLM may invent details (a dose, a date) that pull in the WRONG patient; keep BM25 on the original words

== 6. Router: rules pick one strategy per query (no LLM call for the decision) ==
routed as  semantic  keyword  abbrev
true type                           
semantic         41        1       0
keyword           0       42       0
abbrev            0        2      40
  routing accuracy 0.98; routes: abbrev -> rewrite + hybrid; keyword -> BM25 only; semantic -> HyDE + hybrid
  semantic: router R@5 0.62 MRR 0.52 | baseline 0.50 / 0.43 | best fixed (picked after the fact) multi-query + HyDE 0.74 / 0.68
  keyword : router R@5 1.00 MRR 1.00 | baseline 0.93 / 0.91 | best fixed (picked after the fact) BM25 (raw) 1.00 / 1.00
  abbrev  : router R@5 0.71 MRR 0.70 | baseline 0.57 / 0.52 | best fixed (picked after the fact) multi-query (3) + RRF 0.81 / 0.80
  all: router R@5 0.78, MRR 0.74, with 0.64 LLM calls per query on average

== 7. Cost and latency per query: what each strategy adds on top of retrieval ==
                      method  llm_calls  query_embeds  prompt_tokens  completion_tokens  retrieval_ms llm_ms_measured usd_per_1k_queries sf_credits_per_1k_queries  recall@5  mrr@10
                  BM25 (raw)       0.00          0.00           0.00               0.00          0.05           0.000              0.000                    0.0000      0.72    0.71
          dense MiniLM (raw)       0.00          1.00           0.00               0.00          0.66           0.000              0.000                    0.0000      0.52    0.49
hybrid RRF (Day 47 baseline)       0.00          1.00           0.00               0.00          2.32           0.000              0.000                    0.0000      0.67    0.62
            rewrite + hybrid       1.00          1.00          92.18              11.30          2.07           0.021              0.143                    0.0137      0.72    0.69
       multi-query (3) + RRF       1.00          4.00         124.02              38.28          4.87           0.166              0.251                    0.0214      0.83    0.78
               HyDE + hybrid       1.00          1.00         121.78              13.64          2.36           0.161              0.186                    0.0179      0.80    0.72
          multi-query + HyDE       2.00          5.00         245.79              51.92          6.93           0.327              0.437                    0.0393      0.82    0.77
              router (rules)       0.64          0.64          68.89               8.03          1.44           0.059              0.106                    0.0102      0.78    0.74
  tokens are estimates (about 4 characters per token) from the real prompts and the mock answers; USD at $1.25/$2.5 per 1M in/out (grok-4.3 list price in llm_client.py)
  llm_ms is the MOCK's time (no network). A real call adds a network round trip per call: run --llm real to measure it
  all LLM transformations for 126 queries took 0.04 s (378 calls; repeats come from the cache for free, and with --llm real the cache is saved to disk)

== 8. Where the right chunk lands, strategy by strategy (rank 0 = not in the top 10) ==
  q85 (abbrev) 'CHF pt w/ SOB, lasix incr to 40 BID'
    rewrite: 'congestive heart failure patient with shortness of breath, furosemide increased to 40 twice daily'
    BM25 (raw): 0  dense MiniLM (raw): 0  hybrid RRF (Day 47 baseline): 0  rewrite + hybrid: 1  multi-query (3) + RRF: 1  HyDE + hybrid: 2  multi-query + HyDE: 1  router (rules): 1
  q2 (semantic) 'heart failure flare that started after a high sodium meal at a family gathering'
    rewrite: 'heart failure flare that started after a high sodium meal at a family gathering'
    BM25 (raw): 0  dense MiniLM (raw): 0  hybrid RRF (Day 47 baseline): 0  rewrite + hybrid: 0  multi-query (3) + RRF: 3  HyDE + hybrid: 2  multi-query + HyDE: 2  router (rules): 2
  q97 (abbrev) 'hip fx s/p hemiarthroplasty HD2'
    rewrite: 'hip fracture status post hemiarthroplasty hospital day 2'
    BM25 (raw): 1  dense MiniLM (raw): 0  hybrid RRF (Day 47 baseline): 1  rewrite + hybrid: 5  multi-query (3) + RRF: 1  HyDE + hybrid: 2  multi-query + HyDE: 2  router (rules): 5

== 9. Snowflake estimate (NOT run; SQL in snowflake_cortex_query_rewrite_note.md) ==
  rewriting all 126 queries with SNOWFLAKE.CORTEX.COMPLETE('llama3.1-8b', ...): about 13,039 tokens -> about 0.0017 AI credits (0.132 per 1M tokens), plus X-Small warehouse time (AUTO_SUSPEND = 60)
  the Cortex Search service itself costs the same as Day 47 (serving per GB-month while resumed): suspend or drop it after

wrote transform_card.json, transformed_queries.csv, results_summary.csv, results_cost.csv

$ pytest -q
12 passed in 0.38s
```

## What ran, and what did not (note)
Ran on the lesson box: queries_gen.py, then day48_query_transform.py twice, first with system Python (numpy and pandas only, the numpy LSA dense fallback), then the full run in a separate venv with all-MiniLM-L6-v2 as the dense model (sentence-transformers 6.3.0, torch 2.15.0 CPU), plus pytest (12 passed). Both runs used the deterministic MOCK LLM. The notes and queries are simulated; the keyword and shorthand queries were written from the planted facts, and the mock's glossary was written while looking at the queries, so gains are optimistic. With 42 queries per type, one query moves recall by 0.024, so treat small gaps as noise. Did not run: any real LLM call (no key on the lesson box, by design), so real latency and real token counts were not measured; any Snowflake query (no Snowflake connection or config on the lesson box). The Snowflake SQL and Python are reference only.

## Coming up: Days 49-55
Planned outline for Days 49-55 (details may shift):
- Day 49: Week 7 recap: Days 43-49 (structured outputs, embeddings, vector search, chunking, hybrid search, query transformation) in one retrieval story, with a self test.
- Days 50-53: retrieval metrics in depth, cost and latency habits, safety basics (PHI redaction, prompt injection).
- Day 54: mini project, semantic search over simulated clinical documents with an evaluation and a cost log.
- Day 55: RAG begins: answers grounded in retrieved chunks, with citations.

## Tomorrow (Day 49)
Week 7 recap: one retrieval story from Days 43 to 48 (structured outputs, embeddings, vector search, chunking, hybrid search and query transformation), with the numbers you measured and a quick self test.

## Printables
- Cheat sheet: `day48_v1_cheat_sheet.png`
- Infographic: `day48_v2_infographic.png`
- Code worksheet: `day48_v3_worksheet.png`
- Practice quiz: `day48_v4_quiz.png`
- PDF: `day48_lesson.pdf`

## Podcast script
(Audio: `day48_podcast.mp3`)

Welcome to day forty eight of the Data Analyst to Data Scientist plan. Yesterday you built hybrid search, keyword scoring plus vectors, fused into one list. Today we leave the index alone and fix the other half of every search: the question itself. This is called query transformation, and it is one of the cheapest ways to make retrieval better.

Here is the problem. A clinician types, C H F patient with S O B, Lasix increased to forty B I D. The discharge summary says, furosemide was increased to forty milligrams twice daily. Keyword search sees almost no shared words. And a small embedding model has never learned that Lasix is furosemide. In today's run, the dense model alone found the right chunk in the top five for only about a third of these shorthand searches.

The first fix is rewriting, or normalization. You expand abbreviations, so C H F becomes congestive heart failure, S O B becomes shortness of breath, and D M two becomes type two diabetes. You swap brand names for generic names, and you turn compact units like twenty two U into twenty two units. A simple lookup table does a lot of this for free. But a table has one meaning per key. In our data, O P meant osteoporosis, and the table read it as outpatient. That is why people use an LLM for rewriting: it can use the context.

The second fix is multi query. You ask the LLM for three different phrasings of the same need: one with abbreviations expanded, one in the words a discharge summary would use, and one short keyword version. You search every version with both keyword search and vectors, which gives you eight ranked lists, and you merge them with Reciprocal Rank Fusion, the same trick from yesterday.

The third fix is called HyDE, which stands for hypothetical document embeddings. Instead of embedding the question, you ask the LLM to write a short, made up passage that would answer it, in the style of a note. Then you embed that passage. Answers look like notes. Questions do not. The risk is that a real model can invent a dose or a date that points at the wrong patient, so you keep keyword search on the user's original words and fuse the two.

The last piece is a router. Not every query needs an LLM. Short exact searches, like lactate four point eight, already worked perfectly with keyword search alone. So a few simple rules send shorthand to the rewrite, plain language questions to HyDE, and exact keywords straight to keyword search, with no LLM call at all.

So what happened? You used a mock LLM today, which runs offline with no key and gives the same answer every time. Across one hundred twenty six labeled queries, yesterday's hybrid found the right chunk in the top five about two thirds of the time. Rewriting raised that to about seventy two percent. HyDE reached eighty percent, and multi query reached eighty three percent. The router landed at seventy eight percent while using an LLM on only about two out of three queries. On the shorthand searches alone, recall went from fifty seven percent to eighty one with multi query.

Now the honest part. The mock's medical glossary was written while looking at these very queries, so treat those gains as optimistic. A real model has to bring that knowledge itself, and only a real run with your own key tells you how much it does. Also remember the cost side. Every transformation adds an LLM call, tokens, and a network round trip. Our estimate was well under one dollar per thousand queries at list price, but latency is what users feel, so measure it.

You also have Snowflake reference code for later: Cortex Complete rewrites a query with a small model, then Cortex Search runs it, on an extra small warehouse with a sixty second auto suspend. We did not run it today.

Tomorrow is day forty nine, our week seven recap. We will tie days forty three through forty eight together into one retrieval story, from structured outputs and embeddings to vector search, chunking, hybrid search and today's query tricks, with a quick self test. See you tomorrow.
