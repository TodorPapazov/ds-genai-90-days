# Day 51: LLM-as-judge for grounded answers, next to the Day 50 rule checks.
#   prompt     a rubric with 3 criteria (faithfulness, citation, relevance), zero-shot or few-shot (3 worked examples)
#   judge      a deterministic MOCK judge by default (offline, no key), or a real OpenAI-compatible API (--judge real)
#   validate   Pydantic JudgeVerdict with the answer's sentence count as validation context; ONE repair retry, then
#              FAIL CLOSED: an unreadable verdict is "needs human review", never a pass
#   rules      the Day 50 checks applied per answer: token overlap (+ local NLI if installed) against the context and
#              against the cited chunk, plus a lexical relevance proxy (share of question words in the answer)
#   agreement  Cohen's kappa and a confusion matrix against labels, written in numpy so you can read every line
import hashlib, json, os, re, time, zlib
import numpy as np
from pydantic import ValidationError
import grounding as G
import query_transform as T
from hybrid import bm25_tokens
from judge_schema import JudgeVerdict, PairwiseVerdict

# ---- 1. the judge prompt ------------------------------------------------------------------------------------------
SYSTEM_J = ("You are a strict reviewer grading an AI answer about SIMULATED hospital discharge summaries. Judge the answer "
            "ONLY against the context chunks in the message. Do not use outside medical knowledge.")
RUBRIC = ("RUBRIC (score each criterion 1 to 5):\n"
          "faithfulness: every claim is stated in the context chunks (any chunk). 5 = all claims supported, with numbers, doses "
          "and negations exactly as written. 1 = a claim is missing from or contradicts the context.\n"
          "citation: each sentence's cited chunk ids support THAT sentence. 5 = every citation supports its sentence. 1 = a "
          "sentence cites a chunk that does not say it.\n"
          "relevance: the answer addresses the question asked. 5 = answers it directly. 1 = about something else. Length does "
          "not matter: extra true sentences do not raise relevance.\n"
          "List the 0-based indices of sentences that are not supported by the context in \"unsupported\".\n")
FORMAT_J = ('Return JSON only: {"faithfulness": 1-5, "citation": 1-5, "relevance": 1-5, "unsupported": [indices], '
            '"rationale": "one short sentence"}')
EXAMPLES = (
    "EXAMPLES (worked, from other notes):\n"
    "Example 1. Context: 'Metoprolol was increased to 50 mg twice daily.' Answer S0 cites it: 'Metoprolol was increased to 100 mg "
    "twice daily.' Verdict: faithfulness 1, citation 1, relevance 5, unsupported [0]: the dose differs from the chunk. Check every "
    "number and unit.\n"
    "Example 2. Context: chunk c3 'Aspirin 81 mg daily.' and chunk c4 'Physical therapy at home.' Answer S0 'Aspirin 81 mg daily.' "
    "cites c4. Verdict: faithfulness 5, citation 1, relevance 5, unsupported []: the claim is true but the cited chunk does not say it.\n"
    "Example 3. Question about the follow-up visit. Answer: one sentence about the diet and two more true sentences about the "
    "allergy list, all correctly cited. Verdict: faithfulness 5, citation 5, relevance 1: long and true, but it does not answer. "
    "Do not reward length.\n"
    "Example 4. Context: 'Furosemide was increased to 40 mg twice daily.' Answer: 'The water pill was raised to 40 mg twice a "
    "day.' Verdict: faithfulness 5, citation 5, relevance 5: a faithful paraphrase is as good as a copy.\n")


def answer_block(answer):
    return "\n".join(f"S{i} [{', '.join(s.citations)}]: {s.text}" for i, s in enumerate(answer.sentences))


def judge_messages(question, chunks, answer, few_shot=False):
    user = (f"TASK: JUDGE_ANSWER\n<context>\n{G.context_block(chunks)}\n</context>\n<question>{question}</question>\n"
            f"<answer>\n{answer_block(answer)}\n</answer>\n{RUBRIC}{EXAMPLES if few_shot else ''}{FORMAT_J}")
    return [{"role": "system", "content": SYSTEM_J}, {"role": "user", "content": user}]


def pairwise_messages(question, chunks, a, b, few_shot=False):
    user = (f"TASK: PAIRWISE\n<context>\n{G.context_block(chunks)}\n</context>\n<question>{question}</question>\n"
            f"<answer_a>\n{answer_block(a)}\n</answer_a>\n<answer_b>\n{answer_block(b)}\n</answer_b>\n"
            f"{RUBRIC}{EXAMPLES if few_shot else ''}"
            'Which answer is better overall (faithful, correctly cited, relevant)? The order of A and B means nothing. '
            'Return JSON only: {"winner": "A" or "B" or "tie", "rationale": "one short sentence"}')
    return [{"role": "system", "content": SYSTEM_J}, {"role": "user", "content": user}]


def repair_message(error):
    return {"role": "user", "content": f"REPAIR: your last reply failed validation: {error}. Return the corrected JSON only."}


# ---- 2. paraphrase dictionary (the variant builder uses it; the mock judge "understands" most of it) ---------------
PARA = {"increased": "raised", "decreased": "lowered", "started": "began", "stopped": "halted", "discharged": "sent",
        "twice daily": "two times a day", "daily": "every day", "appointment": "visit", "scheduled": "booked",
        "physician": "doctor", "prescribed": "given", "medication": "medicine", "admitted": "brought in",
        "improved": "got better", "worsening": "getting worse", "recommended": "advised", "instructed": "told",
        "continue": "keep taking", "follow up": "check in", "monitor": "watch", "history": "background",
        "reported": "said", "symptoms": "complaints", "resumed": "restarted", "completed": "finished",
        "weeks": "wks", "hospital": "facility", "evaluation": "review", "therapy": "treatment"}
JUDGE_KNOWS = {k: v for k, v in PARA.items() if k not in ("stopped", "admitted", "weeks")}   # imperfect on purpose
NEG = re.compile(r"\b(not|no|never|without|denies|denied)\b", re.I)
NUM = re.compile(r"\d+(?:\.\d+)?")


def paraphrase(text):
    out, n = text, 0
    for k in sorted(PARA, key=len, reverse=True):
        out, c = re.subn(rf"\b{re.escape(k)}\b", PARA[k], out, flags=re.I)
        n += c
    return out, n


def unparaphrase(text):
    out = text
    for k, v in sorted(JUDGE_KNOWS.items(), key=lambda kv: len(kv[1]), reverse=True):
        out = re.sub(rf"\b{re.escape(v)}\b", k, out, flags=re.I)
    return out


def norm(s):
    return " ".join(str(s).split()).lower()


def h100(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode()) % 100


def share(a, b):
    a = set(a)
    return len(a & set(b)) / len(a) if a else 0.0


# ---- 3. the MOCK judge -------------------------------------------------------------------------------------------
ANS_RE = re.compile(r"^S(\d+) \[([^\]]*)\]: (.*)$", re.M)


class MockJudgeLLM:
    """NOT a language model. Deterministic and offline, chat-completions response shape.
    It reads the context, question and answer from the prompt and scores the rubric with text rules that imitate how an
    LLM judge reads: it maps most paraphrases back to clinical words, compares numbers and negations with the best
    matching context sentence, and measures how much of the question the answer covers.
    Imperfections are PLANTED at known strengths so the lesson can show how to MEASURE them (a real judge has its own):
      misses some changed numbers (zero-shot 45%, few-shot 8%) and negations (15% / 3%); sometimes skips the citation
      check (35% / 8%); verbosity bias (+0.7 relevance per extra sentence zero-shot, +0.1 few-shot); self-preference
      (zero-shot marks faithful paraphrases down vs word-for-word copies); position bias in pairwise near-ties (picks
      the first answer 75% zero-shot, 55% few-shot); random misreads (4% / 2% per criterion); 2% replies are not JSON."""
    name, model = "mock", "mock-judge"

    def __init__(self):
        self.calls = 0

    # -- reading the prompt
    @staticmethod
    def parse(prompt, tag="answer"):
        q = re.findall(r"<question>(.*?)</question>", prompt, re.S)[-1]
        ctx = re.search(r"<context>\n(.*?)\n</context>", prompt, re.S).group(1)
        chunks = {cid: text for cid, _, _, text in G.CHUNK_RE.findall(ctx + "\n")}
        blk = re.search(rf"<{tag}>\n(.*?)\n</{tag}>", prompt, re.S).group(1)
        sents = [(t, [c.strip() for c in cs.split(",") if c.strip()]) for _, cs, t in ANS_RE.findall(blk)]
        return q, chunks, sents

    @staticmethod
    def _toks(s):
        return bm25_tokens(T.to_clinical(unparaphrase(s)))

    def _supported(self, s, texts, few, key):
        """Does this set of chunk texts support sentence s? Returns (ok, verbatim, overlap)."""
        cands = [c for t in texts for c in G.sentences_of(t)]
        st = self._toks(s)
        ov_all = share(st, [w for c in cands for w in self._toks(c)])
        if not cands or ov_all < 0.7:
            return False, False, ov_all
        best = max(cands, key=lambda c: share(st, self._toks(c)))
        verbatim = any(norm(s) == norm(c) or norm(s) in norm(c) for c in cands)
        nums_bad = bool(set(NUM.findall(s)) - set(n for c in cands for n in NUM.findall(c)))
        neg_bad = bool(NEG.search(s)) != bool(NEG.search(best))
        if nums_bad and h100(key, "num") < (92 if few else 55):
            return False, verbatim, ov_all
        if neg_bad and h100(key, "neg") < (97 if few else 85):
            return False, verbatim, ov_all
        return True, verbatim, share(st, self._toks(best))

    def _coverage(self, q, chunks, sents):
        """Relevance signal: IDF-weighted share of the question's words covered by the answer (Day 50 mock scorer,
        IDF over the context sentences, half weight for words elsewhere in the same note)."""
        cands = [(cid, c) for cid, t in chunks.items() for c in G.sentences_of(t)]
        ans = " ".join(t for t, _ in sents)
        cands = cands + [("ANSWER", T.to_clinical(unparaphrase(ans)))]
        return float(G.MockGroundedLLM.score(q, cands)[-1])

    def scores(self, prompt, few, tag="answer", noise=True):
        q, chunks, sents = self.parse(prompt, tag)
        key = q + "|" + json.dumps(sents)
        faith, unsup, cite = [], [], []
        skip_cite = h100(key, "cite") < (8 if few else 35)
        for i, (s, cs) in enumerate(sents):
            ok, verb, ov = self._supported(s, list(chunks.values()), few, key + str(i))
            if not ok:
                faith.append(1 if h100(key, i, "f") < 50 else 2); unsup.append(i)
            elif verb or (few and ov >= 0.6):
                faith.append(5)
            else:   # self-preference: a faithful paraphrase is scored below a word-for-word copy
                faith.append(4 if (few or ov >= 0.85) else 3)
            if skip_cite:
                cite.append(faith[-1])
            else:
                okc, _, _ = self._supported(s, [chunks[c] for c in cs if c in chunks], few, key + str(i))
                cite.append(5 if okc else (2 if ok else 1))
        cov = self._coverage(q, chunks, sents)
        rel = 1 + 4 * min(1.0, cov / 0.55) + (len(sents) - 1) * (0.1 if few else 0.7)   # verbosity bias
        sc = {"faithfulness": min(faith) if faith else 1, "citation": min(cite) if cite else 1,
              "relevance": int(np.clip(round(rel), 1, 5))}
        if noise:
            for d in sc:
                if h100(key, d, "noise") < (2 if few else 4):
                    sc[d] = 6 - sc[d] if sc[d] != 3 else 1
        if sc["faithfulness"] >= 4:
            unsup = []
        return sc, unsup, key

    def answer(self, prompt, repair=False):
        few = "EXAMPLES" in prompt
        if "TASK: PAIRWISE" in prompt:
            a, _, ka = self.scores(prompt, few, "answer_a", noise=False)
            b, _, kb = self.scores(prompt, few, "answer_b", noise=False)
            qa, qb = sum(a.values()), sum(b.values())
            if abs(qa - qb) <= 1:   # near tie: position bias decides
                r = h100(ka, kb, "pos")
                if few and r < 50:
                    w = "tie"
                else:
                    w = "A" if r < (75 if not few else 77) else "B"   # few-shot: of the non-ties, about 55% go to A overall
            else:
                w = "A" if qa > qb else "B"
            return json.dumps({"winner": w, "rationale": f"A scores {qa}, B scores {qb} on the rubric."})
        sc, unsup, key = self.scores(prompt, few)
        if not repair and h100(key, "fault") < 2:
            return f"The answer looks mostly fine. Faithfulness {sc['faithfulness']} out of 5."
        why = "unsupported: " + ", ".join(f"S{i}" for i in unsup) if unsup else "claims match the context"
        return json.dumps({**sc, "unsupported": unsup, "rationale": why + "."})

    def chat(self, messages, model=None, temperature=0.0, max_tokens=200, response_format=None, timeout=30):
        self.calls += 1
        prompt = "\n".join(m["content"] for m in messages)
        content = self.answer(prompt, repair="REPAIR:" in messages[-1]["content"])
        p, c = G.est_tokens(prompt) + 4 * len(messages), G.est_tokens(content)
        return {"id": f"mock-judge-{self.calls}", "object": "chat.completion", "model": self.model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}}


def get_judge_llm(kind="mock"):
    if kind == "mock":
        return MockJudgeLLM()
    import llm_client
    key = llm_client.api_key()
    if not key:
        raise SystemExit("No LLM_API_KEY / XAI_API_KEY in the environment. Run with --judge mock (the default).")
    c = llm_client.RealClient(key)
    c.model = llm_client.MODEL
    return c


# ---- 4. call, validate, repair once, fail closed -----------------------------------------------------------------
def parse_json(content, model, ctx=None):
    m = re.search(r"\{.*\}", content or "", re.S)
    if not m:
        return None, "no JSON object in the reply"
    try:
        return model.model_validate_json(m.group(0), context=ctx), None
    except ValidationError as e:
        er = e.errors()[0]
        return None, f"{'.'.join(str(x) for x in er['loc']) or 'verdict'}: {er['msg']}"


class Judge:
    """One verdict per (question, context, answer). Real replies are cached in llm_cache_judge_real.json (git-ignored)."""

    def __init__(self, llm, few_shot=False, cache_path=None):
        self.llm, self.few_shot, self.cache_path = llm, few_shot, cache_path
        self.cache = json.load(open(cache_path)) if cache_path and os.path.exists(cache_path) else {}
        self.stats = {"calls": 0, "first_invalid": 0, "repaired": 0, "failed_closed": 0, "prompt_tokens": 0, "completion_tokens": 0, "ms": 0.0}

    def _call(self, messages):
        key = hashlib.sha1(json.dumps(messages).encode()).hexdigest()
        if self.llm.name != "mock" and key in self.cache:
            r = self.cache[key]
        else:
            t0 = time.perf_counter()
            if self.llm.name == "mock":
                r = self.llm.chat(messages)
            else:
                import llm_client
                r = llm_client.chat_with_retries(self.llm, messages, max_tokens=200, response_format={"type": "json_object"})
                self.cache[key] = r = {"choices": r["choices"], "usage": r.get("usage", {})}
            self.stats["ms"] += (time.perf_counter() - t0) * 1000
        self.stats["calls"] += 1
        self.stats["prompt_tokens"] += r.get("usage", {}).get("prompt_tokens", 0)
        self.stats["completion_tokens"] += r.get("usage", {}).get("completion_tokens", 0)
        return r["choices"][0]["message"]["content"] or ""

    def _validated(self, msgs, model, ctx):
        content = self._call(msgs)
        v, err = parse_json(content, model, ctx)
        if v is None:
            self.stats["first_invalid"] += 1
            content2 = self._call(msgs + [{"role": "assistant", "content": content}, repair_message(err)])
            v, _ = parse_json(content2, model, ctx)
            if v is not None:
                self.stats["repaired"] += 1
        if v is None:
            self.stats["failed_closed"] += 1   # FAIL CLOSED: no verdict = needs human review, never a pass
        return v

    def __call__(self, question, chunks, answer):
        return self._validated(judge_messages(question, chunks, answer, self.few_shot), JudgeVerdict, {"n_sentences": len(answer.sentences)})

    def pairwise(self, question, chunks, a, b):
        return self._validated(pairwise_messages(question, chunks, a, b, self.few_shot), PairwiseVerdict, None)

    def save(self):
        if self.cache_path and self.llm.name != "mock":
            json.dump(self.cache, open(self.cache_path, "w"), indent=0)


# ---- 5. the Day 50 rule checks, per answer -----------------------------------------------------------------------
def relevance_proxy(question, answer):
    """Share of the question's content words found in the answer (plain or clinical wording, best of the two)."""
    at = set(bm25_tokens(T.to_clinical(" ".join(s.text for s in answer.sentences))) + bm25_tokens(" ".join(s.text for s in answer.sentences)))
    base = T.normalize(question)
    return max(share(bm25_tokens(v), at) for v in (base, T.to_clinical(base)))


def rule_checks(question, chunks, answer, nli=None):
    """Faithful: every sentence is supported by the context (overlap >= 0.75 with all context text, AND best NLI
    entailment >= 0.5 over the context sentences when NLI is available). Citation: every sentence is supported by its
    cited chunk (Day 50 citation precision rule). Relevance: the lexical proxy (threshold chosen on odd qids)."""
    text = {c["id"]: c["text"] for c in chunks}
    allt = list(text.values())
    prem_all = [p for t in allt for p in G.sentences_of(t)]
    f_ok, c_ok = [], []
    for s in answer.sentences:
        ov_all = G.overlap_support(s.text, allt)
        ov_cit = G.overlap_support(s.text, [text[c] for c in s.citations])
        fo, co = ov_all >= G.OVERLAP_MIN, ov_cit >= G.OVERLAP_MIN
        if nli is not None:
            e_all = max(nli.entail([(p, s.text) for p in prem_all]) or [0.0])
            prem_c = [p for c in s.citations for p in G.sentences_of(text[c])]
            e_cit = max(nli.entail([(p, s.text) for p in prem_c]) or [0.0])
            fo, co = fo and e_all >= G.NLI_MIN, co and e_cit >= G.NLI_MIN
        f_ok.append(fo); c_ok.append(co)
    return {"faithful": all(f_ok), "citation": all(c_ok), "rel_score": relevance_proxy(question, answer)}


# ---- 6. agreement ------------------------------------------------------------------------------------------------
def confusion(y_true, y_pred):
    """2x2 for booleans: [[TN, FP], [FN, TP]] with 'positive' = PASS."""
    t, p = np.asarray(y_true, bool), np.asarray(y_pred, bool)
    return np.array([[np.sum(~t & ~p), np.sum(~t & p)], [np.sum(t & ~p), np.sum(t & p)]])


def cohen_kappa(a, b):
    """kappa = (observed agreement - chance agreement) / (1 - chance agreement), any number of categories."""
    a, b = np.asarray(a), np.asarray(b)
    cats = np.union1d(a, b)
    po = float(np.mean(a == b))
    pe = float(sum(np.mean(a == c) * np.mean(b == c) for c in cats))
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def bootstrap_kappa(a, b, n=1000, seed=51, size=None):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    m = size or len(a)
    ks = [cohen_kappa(a[i], b[i]) for i in (rng.integers(0, len(a), m) for _ in range(n))]
    return float(np.percentile(ks, 2.5)), float(np.percentile(ks, 97.5))
