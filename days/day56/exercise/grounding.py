# Day 50: grounded answer generation over retrieved chunks.
#   prompt      a context block of chunks with ids (c123), rules to cite every sentence and to abstain ("not_found")
#   generator   a deterministic MOCK LLM by default (offline, no key), or a real OpenAI-compatible API (--llm real)
#   validate    Pydantic GroundedAnswer with the allowed ids as validation context; ONE repair retry with the error,
#               then FAIL CLOSED (not_found) if it is still invalid
#   check       per-sentence support: token overlap with the cited chunks (deterministic) and, if installed, a local
#               NLI cross-encoder (premise = cited chunk, hypothesis = sentence); unsupported sentences are dropped,
#               and an answer with no supported sentence becomes not_found
import hashlib, json, os, re, time, zlib
import numpy as np
from pydantic import ValidationError
import query_transform as T
from answer_schema import GroundedAnswer
from chunking import HEADER
from hybrid import bm25_tokens

# ---- 1. the grounding prompt (the same text goes to the mock and to a real LLM) ----------------------------------
SYSTEM = ("You answer questions about SIMULATED hospital discharge summaries for a clinical data team. Use ONLY the "
          "context chunks in the user message. Do not use outside medical knowledge, and do not guess.")
RULES = ("RULES:\n"
         "1. Answer in at most 3 short sentences. Every sentence must be supported by the chunks.\n"
         "2. Every sentence gets a \"citations\" list with the id(s) of the chunk(s) it comes from, for example [\"c12\"].\n"
         "3. Cite only ids that appear in the context. Never invent an id.\n"
         "4. Copy numbers, doses, units and drug names exactly as written in the chunk.\n")
ABSTAIN = ("5. ABSTAIN RULE: if the chunks do not contain the answer, return {\"status\": \"not_found\", \"sentences\": []}. "
           "A chunk about the same topic that does not answer the question is NOT enough.\n")
FORMAT = ('Return JSON only, no prose: {"status": "answered" or "not_found", '
          '"sentences": [{"text": "...", "citations": ["c12"]}]}')


def context_block(chunks):
    """chunks: dicts with id, note_id, section, text. Ids are what the model cites; note and section help it read."""
    return "\n".join(f'<chunk id="{c["id"]}" note="N{int(c["note_id"]):03d}" section="{c["section"]}">\n{c["text"].strip()}\n</chunk>'
                     for c in chunks)


def build_messages(question, chunks, abstain=True):
    user = (f"TASK: GROUNDED_ANSWER\n<context>\n{context_block(chunks)}\n</context>\n{RULES}{ABSTAIN if abstain else ''}"
            f"{FORMAT}\n<question>{question}</question>")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def repair_message(error):
    return {"role": "user", "content": f"REPAIR: your last reply failed validation: {error}. Fix it and return the corrected JSON only."}


def est_tokens(text):
    return max(1, round(len(text) / 4))  # about 4 characters per token in English


# ---- 2. the MOCK grounded LLM ------------------------------------------------------------------------------------
CHUNK_RE = re.compile(r'<chunk id="(c\d+)" note="N(\d+)" section="([A-Z_]+)">\n(.*?)\n</chunk>', re.S)
UNSUPPORTED = ["The patient was readmitted within 30 days.", "A repeat echocardiogram was scheduled for next month.",
               "Blood cultures were still positive on the day of discharge.", "The family declined home health services.",
               "The dose was doubled again at the first clinic visit."]
FAULTS = {0: "bad_id", 1: "no_citation", 2: "wrong_chunk", 3: "unsupported_extra", 4: "not_json"}


def sentences_of(text):
    """Chunk text -> sentences: split on . ! ? and line breaks; drop header lines like 'PLAN:' and bullet dashes."""
    out = []
    for line in text.split("\n"):
        line = line.strip()
        if not line or HEADER.fullmatch(line):
            continue
        line = re.sub(r"^-\s*", "", line)
        out += [s.strip() for s in re.split(r"(?<=[.!?])\s+", line) if len(s.strip()) > 3]
    return out


class MockGroundedLLM:
    """NOT a language model. Deterministic and offline, with the chat-completions response shape.
    It reads the context block and the question from the prompt, scores every sentence of every chunk by how much of
    the question it covers (IDF-weighted share of question words, using the Day 48 mock glossary to map lay words and
    shorthand to clinical words), and copies the best sentence with the id of its chunk (an EXTRACTIVE answer).
    If the prompt has the ABSTAIN RULE and the best coverage is below tau, it returns not_found.
    Faults on purpose, so the checks have something to catch: for about 1 question in `fault_every / 5` (chosen by a
    hash of the question) it cites an id that is not in the context, leaves a sentence uncited, cites the wrong chunk,
    adds an unsupported sentence, or replies in prose instead of JSON. A REPAIR message gets a clean answer."""
    name = "mock"
    model = "mock-grounded-llm"

    def __init__(self, tau=0.5, fault_every=25, max_sentences=2):
        self.tau, self.fault_every, self.max_sentences = tau, fault_every, max_sentences
        self.calls, self.last = 0, {}

    def fault_for(self, question):
        return FAULTS.get(zlib.crc32(question.encode()) % self.fault_every) if self.fault_every else None

    @staticmethod
    def score(question, cands, note_of=None):
        """cands: list of (chunk_id, sentence). Returns coverage per candidate in [0, 1]: the IDF-weighted share of
        question words found in the sentence (full weight) or elsewhere in the same note's chunks (half weight).
        IDF is computed over the context sentences only (the mock sees nothing else)."""
        docs = [set(bm25_tokens(s)) for _, s in cands]
        note_of = note_of or {}
        note_words = {}
        for (cid, _), d in zip(cands, docs):
            note_words.setdefault(note_of.get(cid, cid), set()).update(d)
        n = len(docs)
        df = {}
        for d in docs:
            for t in d:
                df[t] = df.get(t, 0) + 1
        base = T.normalize(question)
        variants = [set(bm25_tokens(base)), set(bm25_tokens(T.to_clinical(base)))]
        out = []
        for (cid, _), d in zip(cands, docs):
            nw = note_words[note_of.get(cid, cid)]
            best = 0.0
            for v in variants:
                if not v:
                    continue
                w = {t: np.log(1 + n / (1 + df.get(t, 0))) for t in v}
                got = sum(w[t] * (1.0 if t in d else 0.5 if t in nw else 0.0) for t in v)
                best = max(best, got / sum(w.values()))
            out.append(best)
        return np.array(out)

    def answer(self, prompt, repair=False):
        q = re.search(r"<question>(.*?)</question>", prompt, re.S).group(1)
        chunks = CHUNK_RE.findall(prompt)
        cands = [(cid, s) for cid, _, _, text in chunks for s in sentences_of(text)]
        fault = None if repair else self.fault_for(q)
        self.last = {"fault": fault, "bad_sentences": []}
        if not cands:
            return json.dumps({"status": "not_found", "sentences": []})
        note_of = {cid: note for cid, note, _, _ in chunks}
        cov = self.score(q, cands, note_of)
        self.last["best_coverage"] = float(cov.max())
        order = np.argsort(-cov, kind="stable")
        best = cov[order[0]]
        if "ABSTAIN RULE" in prompt and best < self.tau:
            return "I could not find this in the notes." if fault == "not_json" else json.dumps({"status": "not_found", "sentences": []})
        picked = [order[0]]
        for j in order[1:]:
            if len(picked) >= self.max_sentences or cov[j] < max(self.tau, 0.9 * best):
                break
            if cands[j][1] != cands[order[0]][1]:
                picked.append(j)
        sents = [{"text": cands[j][1], "citations": [cands[j][0]]} for j in picked]
        ids = [c[0] for c in chunks]
        k = zlib.crc32(q.encode()) % len(UNSUPPORTED)
        if fault == "bad_id":
            sents[0]["citations"] = ["c99999"]
        elif fault == "no_citation":
            sents.append({"text": UNSUPPORTED[k], "citations": []})
        elif fault == "wrong_chunk":
            other = [i for i in ids if i != sents[0]["citations"][0]]
            if other:
                sents[0]["citations"] = [other[0]]
                self.last["bad_sentences"].append(sents[0]["text"])
        elif fault == "unsupported_extra":
            sents.append({"text": UNSUPPORTED[k], "citations": [sents[0]["citations"][0]]})
            self.last["bad_sentences"].append(UNSUPPORTED[k])
        elif fault == "not_json":
            return "Based on the notes: " + " ".join(s["text"] for s in sents)
        return json.dumps({"status": "answered", "sentences": sents[:3]})

    def chat(self, messages, model=None, temperature=0.0, max_tokens=400, response_format=None, timeout=30):
        self.calls += 1
        prompt = "\n".join(m["content"] for m in messages)
        content = self.answer(prompt, repair="REPAIR:" in messages[-1]["content"])
        p, c = est_tokens(prompt) + 4 * len(messages), est_tokens(content)
        return {"id": f"mock-{self.calls}", "object": "chat.completion", "model": self.model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}}


def get_llm(kind="mock", tau=0.5):
    if kind == "mock":
        return MockGroundedLLM(tau=tau)
    import llm_client
    key = llm_client.api_key()
    if not key:
        raise SystemExit("No LLM_API_KEY / XAI_API_KEY in the environment. Run with --llm mock (the default).")
    c = llm_client.RealClient(key)
    c.model = llm_client.MODEL
    return c


# ---- 3. parse + validate, with one repair retry ------------------------------------------------------------------
def short_error(e):
    if isinstance(e, ValidationError):
        er = e.errors()[0]
        return f"{'.'.join(str(x) for x in er['loc']) or 'answer'}: {er['msg']}"
    return str(e)


def parse_answer(content, allowed_ids):
    """Reply text -> (GroundedAnswer or None, error or None). The JSON object is cut out of any surrounding prose."""
    m = re.search(r"\{.*\}", content or "", re.S)
    if not m:
        return None, "no JSON object in the reply"
    try:
        return GroundedAnswer.model_validate_json(m.group(0), context={"allowed_ids": set(allowed_ids)}), None
    except ValidationError as e:
        return None, short_error(e)


def raw_citation_stats(content, allowed_ids):
    """Citation checks on the FIRST reply, before any repair: how many cited ids exist, how many sentences cite."""
    m = re.search(r"\{.*\}", content or "", re.S)
    try:
        d = json.loads(m.group(0)) if m else None
        sents = d.get("sentences", []) if isinstance(d, dict) else []
    except ValueError:
        d, sents = None, []
    cited = [c for s in sents if isinstance(s, dict) for c in (s.get("citations") or [])]
    return {"raw_json": d is not None, "raw_n_sent": len(sents), "raw_n_sent_cited": sum(bool(s.get("citations")) for s in sents if isinstance(s, dict)),
            "raw_n_cited": len(cited), "raw_n_valid": sum(c in allowed_ids for c in cited)}


class Generator:
    """One grounded answer per (question, context): prompt -> LLM -> validate -> one repair -> fail closed.
    Real-API replies are cached in llm_cache_grounded_real.json (git-ignored)."""

    def __init__(self, llm, abstain=True, repair=True, cache_path=None):
        self.llm, self.abstain, self.repair = llm, abstain, repair
        self.cache_path = cache_path
        self.cache = json.load(open(cache_path)) if cache_path and os.path.exists(cache_path) else {}

    def _call(self, messages):
        key = hashlib.sha1(json.dumps(messages).encode()).hexdigest()
        if self.llm.name != "mock" and key in self.cache:
            return self.cache[key], 0.0
        t0 = time.perf_counter()
        if self.llm.name == "mock":
            r = self.llm.chat(messages)
        else:
            import llm_client
            r = llm_client.chat_with_retries(self.llm, messages, max_tokens=400, response_format={"type": "json_object"})
            self.cache[key] = {"choices": r["choices"], "usage": r.get("usage", {})}
        return r, (time.perf_counter() - t0) * 1000

    def __call__(self, question, chunks):
        ids = [c["id"] for c in chunks]
        msgs = build_messages(question, chunks, self.abstain)
        r, ms = self._call(msgs)
        content = r["choices"][0]["message"]["content"] or ""
        meta = dict(getattr(self.llm, "last", {}) or {})
        pt, ct = r.get("usage", {}).get("prompt_tokens", 0), r.get("usage", {}).get("completion_tokens", 0)
        out = {"first_reply": content, **raw_citation_stats(content, set(ids)), "fault": meta.get("fault"),
               "bad_sentences": meta.get("bad_sentences", []), "attempts": 1, "repaired": False, "failed_closed": False}
        ans, err = parse_answer(content, ids)
        out["first_error"] = err
        if ans is None and self.repair:
            r2, ms2 = self._call(msgs + [{"role": "assistant", "content": content}, repair_message(err)])
            content2 = r2["choices"][0]["message"]["content"] or ""
            pt += r2.get("usage", {}).get("prompt_tokens", 0)
            ct += r2.get("usage", {}).get("completion_tokens", 0)
            ms += ms2
            out["attempts"] = 2
            ans, err2 = parse_answer(content2, ids)
            out["repaired"] = ans is not None
        if ans is None:   # FAIL CLOSED: an answer we cannot validate is never shown
            ans, out["failed_closed"] = GroundedAnswer(status="not_found"), True
        out.update({"answer": ans, "prompt_tokens": pt, "completion_tokens": ct, "gen_ms": ms})
        return out

    def save(self):
        if self.cache_path and self.llm.name != "mock":
            json.dump(self.cache, open(self.cache_path, "w"), indent=0)


# ---- 4. citation and support checks ------------------------------------------------------------------------------
def citation_check(answer: GroundedAnswer, allowed_ids):
    """Rule checks you can run on ANY answer: share of cited ids that exist, share of sentences with a citation."""
    cited = [c for s in answer.sentences for c in s.citations]
    return {"n_cited": len(cited), "valid_rate": (sum(c in allowed_ids for c in cited) / len(cited)) if cited else 1.0,
            "sentence_coverage": (sum(bool(s.citations) for s in answer.sentences) / len(answer.sentences)) if answer.sentences else 1.0}


def overlap_support(sentence, texts):
    """Deterministic support score: share of the sentence's content words (and numbers) found in the cited chunk text.
    Cheap and transparent; it cannot see negation or a changed relation between the same words."""
    s = set(bm25_tokens(sentence))
    if not s:
        return 0.0
    d = set(t for x in texts for t in bm25_tokens(x))
    return len(s & d) / len(s)


class NLISupport:
    """Local NLI cross-encoder: does the premise (cited chunk) ENTAIL the hypothesis (answer sentence)?
    cross-encoder/nli-deberta-v3-xsmall, about 70M parameters, CPU. Results are cached per pair."""

    def __init__(self, model="cross-encoder/nli-deberta-v3-xsmall"):
        from sentence_transformers import CrossEncoder
        self.m = CrossEncoder(model, device="cpu")
        lab = {v.lower(): int(k) for k, v in self.m.config.id2label.items()}
        self.ent = lab["entailment"]
        self.name, self.cache = model, {}

    def entail(self, pairs):
        todo = [p for p in dict.fromkeys(pairs) if p not in self.cache]
        if todo:
            logits = np.asarray(self.m.predict(todo, batch_size=16, show_progress_bar=False), dtype=float)
            e = np.exp(logits - logits.max(axis=1, keepdims=True))
            prob = e / e.sum(axis=1, keepdims=True)
            for p, pr in zip(todo, prob[:, self.ent]):
                self.cache[p] = float(pr)
        return [self.cache[p] for p in pairs]


OVERLAP_MIN, NLI_MIN = 0.75, 0.5


def support_check(answer, chunk_text, mode="overlap", nli=None):
    """Per sentence: overlap score, NLI entailment (if available) and the decision under `mode`
    (overlap | nli | both). Also per (sentence, cited chunk) pair, for citation precision.
    NLI premise granularity: each SENTENCE of the cited chunk(s), keep the max entailment ("nli"). The whole chunk as one
    premise is also scored ("nli_chunk") to show why sentence level is used: long premises dilute entailment."""
    rows, sent_pairs, chunk_pairs, owner = [], [], [], []
    for i, s in enumerate(answer.sentences):
        texts = [chunk_text[c] for c in s.citations]
        rows.append({"text": s.text, "citations": s.citations, "overlap": overlap_support(s.text, texts)})
        chunk_pairs.append(("\n".join(texts), s.text))
        for t in texts:
            for p in sentences_of(t):
                sent_pairs.append((p, s.text)); owner.append(i)
    t0 = time.perf_counter()
    if nli is not None and rows:
        probs = nli.entail(sent_pairs)
        for r in rows:
            r["nli"] = 0.0
        for i, p in zip(owner, probs):
            rows[i]["nli"] = max(rows[i]["nli"], p)
    nli_ms = (time.perf_counter() - t0) * 1000
    if nli is not None and rows:
        for r, p in zip(rows, nli.entail(chunk_pairs)):   # comparison only, not used in the decision, not timed
            r["nli_chunk"] = p
    for r in rows:
        ok_o = r["overlap"] >= OVERLAP_MIN
        ok_n = r.get("nli", 0.0) >= NLI_MIN
        r["supported"] = ok_o if mode == "overlap" or "nli" not in r else (ok_n if mode == "nli" else ok_o and ok_n)
        r["pair_supported"] = [overlap_support(r["text"], [chunk_text[c]]) >= OVERLAP_MIN for c in r["citations"]]
    return rows, nli_ms


def keep_supported(answer, rows):
    """Drop unsupported sentences. Nothing left -> not_found (the system abstains even if the model did not)."""
    kept = [s for s, r in zip(answer.sentences, rows) if r["supported"]]
    if answer.status == "answered" and not kept:
        return GroundedAnswer(status="not_found")
    return GroundedAnswer(status=answer.status, sentences=kept)
