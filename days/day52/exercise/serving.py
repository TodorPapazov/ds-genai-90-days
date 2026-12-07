# Day 52: cost and latency habits for an LLM app (the Day 49-51 grounded answer pipeline on SIMULATED notes).
#   prices    a ModelCard per role (small, big) with list prices and an ASSUMED latency model (the mocks have no real latency)
#   caches    exact cache (normalized question + prompt version + note versions) and semantic cache (embedding cosine
#             >= threshold, plus an entity guard: numbers, negations and opposite words must match)
#   budgets   context trimming to a token budget (keep the sentences that cover the question) and an output cap
#   routing   small model first; escalate to the big model on observable signals (invalid JSON, abstain, unsupported
#             sentence) or on a judge verdict; or a rule router that reads the question before any call
#   batching  concurrency for live traffic, packing several items per prompt and the Batch API for offline jobs
import hashlib, math, re, time, unicodedata
import numpy as np
import grounding as G
import judge as J
import query_transform as T
from answer_schema import GroundedAnswer
from cost_schema import ModelCard
from hybrid import bm25_tokens

PROMPT_VERSION = "grounded-v50"
# ---- 1. price cards (xAI list prices, docs.grok.com/developers/pricing, checked Dec 7, 2026, prompts < 200k tokens) ----
# The MOCK models play these ROLES; the latency numbers are ASSUMPTIONS for the simulation, not measurements.
MODELS = {
    "big": ModelCard(name="grok-4.7 (role: big)", role="big", usd_in_per_m=2.00, usd_cached_in_per_m=0.50, usd_out_per_m=6.00,
                     base_s=0.60, prefill_ms_per_tok=0.15, decode_ms_per_tok=25.0),
    "small": ModelCard(name="grok-4.3 (role: small)", role="small", usd_in_per_m=1.25, usd_cached_in_per_m=0.20, usd_out_per_m=2.50,
                       base_s=0.30, prefill_ms_per_tok=0.06, decode_ms_per_tok=10.0),
}
MODELS["judge"] = MODELS["big"].model_copy(update={"role": "judge", "name": "grok-4.7 (role: judge)"})
BATCH_DISCOUNT = 0.20   # xAI Batch API: 20% off all token types for these models, results typically within 24 hours
SF_CREDITS = {"small": ("llama3.1-8b", 0.132), "big": ("llama3.3-70b", 0.432), "judge": ("llama3.3-70b", 0.432)}  # AI credits / 1M tokens


def unit(key, salt):
    """Deterministic number in (0, 1) from a string: the same request always gets the same 'random' latency."""
    return (int(hashlib.sha256(f"{key}|{salt}".encode()).hexdigest()[:12], 16) + 0.5) / 16 ** 12


def sim_latency_s(card, prompt_tokens, completion_tokens, key):
    """ASSUMED latency: time to first token + prefill per input token + decode per output token, times log-normal
    jitter (sigma 0.25); 3% of calls land in a slow tail (x2.5, queueing). Deterministic per key."""
    z = math.sqrt(-2 * math.log(unit(key, "a"))) * math.cos(2 * math.pi * unit(key, "b"))
    mult = math.exp(0.25 * z) * (2.5 if unit(key, "tail") < 0.03 else 1.0)
    return (card.base_s + prompt_tokens * card.prefill_ms_per_tok / 1000 + completion_tokens * card.decode_ms_per_tok / 1000) * mult


def pct(x, p):
    return float(np.percentile(np.asarray(x, float), p)) if len(x) else 0.0


# ---- 2. the small MOCK model and an output cap -------------------------------------------------------------------
class MockSmallLLM(G.MockGroundedLLM):
    """NOT a language model. The Day 50 mock with three planted weaknesses, so routing has something to route around:
    it reads the question LITERALLY (no abbreviation or lay-word glossary: 'HFrEF ACEi' or 'water pill' do not map to
    the clinical words), copies at most one sentence, and breaks the JSON format more often (1 question in 3, vs 1 in 5)."""
    model = "mock-small-llm"

    def __init__(self, tau=0.4):
        super().__init__(tau=tau, fault_every=15, max_sentences=1)

    def score(self, question, cands, note_of=None):
        docs = [set(bm25_tokens(s)) for _, s in cands]
        note_of, note_words, df = note_of or {}, {}, {}
        for (cid, _), d in zip(cands, docs):
            note_words.setdefault(note_of.get(cid, cid), set()).update(d)
            for t in d:
                df[t] = df.get(t, 0) + 1
        v, n = set(bm25_tokens(question.lower())), len(docs)
        if not v:
            return np.zeros(n)
        w = {t: np.log(1 + n / (1 + df.get(t, 0))) for t in v}
        tot = sum(w.values())
        return np.array([sum(w[t] * (1.0 if t in d else 0.5 if t in note_words[note_of.get(cid, cid)] else 0.0) for t in v) / tot
                         for (cid, _), d in zip(cands, docs)])


class Capped:
    """Wraps a client and enforces max_tokens like a real API: a reply longer than the cap is CUT and marked
    finish_reason = 'length'. A cut JSON answer fails validation, costs a repair call, and may fail closed."""

    def __init__(self, llm, max_tokens):
        self.llm, self.cap = llm, max_tokens

    def __getattr__(self, k):
        return getattr(self.llm, k)

    def chat(self, messages, **kw):
        r = self.llm.chat(messages, **kw)
        c = r["choices"][0]["message"]["content"]
        if G.est_tokens(c) > self.cap:
            r["choices"][0]["message"]["content"] = c[: self.cap * 4]
            r["choices"][0]["finish_reason"] = "length"
            r["usage"]["completion_tokens"] = self.cap
        return r


# ---- 3. prompt layout and the provider's prompt (prefix) cache -----------------------------------------------------
def messages_static_first(question, chunks):
    """Same content as G.build_messages, but every STATIC part (system, rules, abstain rule, format) comes first and
    the variable parts (context, question) last, so consecutive requests share a long identical prefix."""
    user = (f"TASK: GROUNDED_ANSWER\n{G.RULES}{G.ABSTAIN}{G.FORMAT}\n<context>\n{G.context_block(chunks)}\n</context>\n"
            f"<question>{question}</question>")
    return [{"role": "system", "content": G.SYSTEM}, {"role": "user", "content": user}]


def flat(messages):
    return "\n".join(m["role"] + ": " + m["content"] for m in messages)


def shared_prefix_tokens(a, b):
    """Tokens of the longest common prefix of two prompts (about 4 characters per token)."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n // 4


# ---- 4. token budget: trim the context to the sentences that cover the question ----------------------------------
def trim_context(question, chunks, budget):
    """Keep the highest-scoring sentences (share of question words, plain or clinical wording) until the budget is
    used; ties go to the higher-ranked chunk. Chunk ids stay the same, so citations still point at real chunks."""
    base = T.normalize(question)
    qv = set(bm25_tokens(base)) | set(bm25_tokens(T.to_clinical(base)))
    sents = [(ci, si, s) for ci, c in enumerate(chunks) for si, s in enumerate(G.sentences_of(c["text"]))]
    if not sents:
        return chunks
    def score(s):
        t = set(bm25_tokens(T.to_clinical(s))) | set(bm25_tokens(s))
        return len(t & qv) / math.sqrt(1 + len(t))
    order = sorted(sents, key=lambda x: (-score(x[2]), x[0], x[1]))
    keep, used = [], 0
    for ci, si, s in order:
        need = G.est_tokens(s) + 1
        if keep and used + need > budget:
            continue
        keep.append((ci, si, s)); used += need
    out = []
    for ci, c in enumerate(chunks):
        mine = [s for cj, si, s in sorted(keep) if cj == ci]
        if mine:
            out.append({**c, "text": "\n".join(mine)})
    return out


# ---- 5. caches -----------------------------------------------------------------------------------------------------
def normalize_q(q):
    """Case, unicode, spacing and punctuation do not change the question. Numbers and words are kept exactly."""
    s = unicodedata.normalize("NFKC", str(q)).lower()
    s = re.sub(r"[^\w\s./%-]", " ", s)
    s = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", s)
    return re.sub(r"\s+", " ", s).strip(" -/")


def cache_key(q, scope, normalize=True):
    return hashlib.sha256(f"{PROMPT_VERSION}|{scope}|{normalize_q(q) if normalize else q}".encode()).hexdigest()


NEG = {"not", "no", "without", "never", "denied", "denies", "none", "didn"}
OPPOSITES = [("increased", "decreased"), ("increase", "decrease"), ("raised", "lowered"), ("started", "stopped"),
             ("start", "stop"), ("before", "after"), ("left", "right"), ("daily", "weekly"), ("high", "low"),
             ("morning", "evening"), ("first", "second"), ("admission", "discharge"), ("upper", "lower")]
GUARD_WORDS = NEG | {w for p in OPPOSITES for w in p}


def guard_signature(q):
    """What must match before a semantic hit is allowed: every number, negation and 'opposite' word."""
    s = normalize_q(q)
    return frozenset(re.findall(r"\d+(?:\.\d+)?", s)) | (set(re.findall(r"[a-z]+", s)) & GUARD_WORDS)


def fresh(deps, versions):
    return all(versions.get(n, 0) == v for n, v in deps.items())


class ExactCache:
    """Key = prompt version + scope (model route, context settings) + the NORMALIZED question.
    Versioned: an entry built from a note that has changed since is dropped (a miss), never served."""

    def __init__(self, versioned=True, normalize=True):
        self.d, self.versioned, self.normalize = {}, versioned, normalize

    def get(self, q, scope, versions):
        k = cache_key(q, scope, self.normalize)
        e = self.d.get(k)
        if e is None:
            return None, "miss"
        if not fresh(e["deps"], versions):
            if self.versioned:
                del self.d[k]
                return None, "invalidated"
            return e, "stale"
        return e, "hit"

    def put(self, q, scope, value, deps):
        self.d[cache_key(q, scope, self.normalize)] = {"q": q, "value": value, "deps": dict(deps)}


class SemanticCache:
    """Nearest cached question by cosine similarity of unit-length embeddings. A hit needs: similarity >= threshold,
    the same scope, the same guard signature (if the guard is on) and fresh note versions."""

    def __init__(self, threshold, guard=True, versioned=True, dim=None):
        self.th, self.guard, self.versioned = threshold, guard, versioned
        self.vecs, self.meta = [], []
        self._M = None

    def best(self, v, scope):
        if not self.vecs:
            return None, 0.0
        if self._M is None or len(self._M) != len(self.vecs):
            self._M = np.vstack(self.vecs)
        sims = self._M @ v
        for i in np.argsort(-sims)[:5]:
            if self.meta[i]["scope"] == scope:
                return i, float(sims[i])
        return None, 0.0

    def get(self, q, v, scope, versions):
        i, sim = self.best(v, scope)
        if i is None or sim < self.th:
            return None, sim, "miss"
        e = self.meta[i]
        if self.guard and guard_signature(q) != guard_signature(e["q"]):
            return None, sim, "guard_blocked"
        if not fresh(e["deps"], versions):
            return (None, sim, "invalidated") if self.versioned else (e, sim, "stale")
        return e, sim, "hit"

    def put(self, q, v, scope, value, deps):
        self.vecs.append(np.asarray(v, float)); self.meta.append({"q": q, "scope": scope, "value": value, "deps": dict(deps)})


class CharNgramEmbedder:
    """numpy only: hashed character 3-5 grams of the normalized question, TF-IDF weighted, unit length.
    Good at spelling and word-order noise; blind to meaning (a number swap looks almost identical)."""
    name = "char 3-5 gram TF-IDF (numpy)"

    def __init__(self, dim=2 ** 15):
        self.dim, self.idf = dim, np.ones(dim)

    def _grams(self, q):
        s = f" {normalize_q(q)} "
        return [int(hashlib.md5(s[i:i + n].encode()).hexdigest()[:8], 16) % self.dim for n in (3, 4, 5) for i in range(len(s) - n + 1)]

    def fit(self, texts):
        df = np.zeros(self.dim)
        for t in texts:
            df[list(set(self._grams(t)))] += 1
        self.idf = np.log((1 + len(texts)) / (1 + df)) + 1
        return self

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim))
        for r, t in enumerate(texts):
            for g in self._grams(t):
                out[r, g] += 1
        out = np.log1p(out) * self.idf
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


class MiniLMEmbedder:
    name = "all-MiniLM-L6-v2 (sentence-transformers, CPU)"

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")

    def fit(self, texts):
        return self

    def encode(self, texts):
        return np.asarray(self.m.encode(list(texts), normalize_embeddings=True, batch_size=64, show_progress_bar=False))


# ---- 6. routing ----------------------------------------------------------------------------------------------------
ABBR_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, T.ABBR), key=len, reverse=True)) + r")\b", re.I)
LAY_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, T.LAY), key=len, reverse=True)) + r")\b", re.I)


def rules_router(question):
    """Decide BEFORE any call, from the question text only: shorthand, abbreviations, units or lay words -> big model."""
    if ABBR_RE.search(question) or LAY_RE.search(question) or T.normalize(question).lower() != question.lower():
        return "big"
    return "small"


def needs_escalation(out, accept_abstain=False):
    """Observable signals after the small model answered (no peeking at the gold answer):
    the reply failed validation even after the repair (fail closed), a sentence was unsupported and dropped, or it
    abstained. A reply that needed one repair but then validated is kept (the repair already cost a call)."""
    if out["failed_closed"] or out["dropped"] > 0:
        return True
    return out["answer"].status == "not_found" and not accept_abstain


def judge_pass(verdict, cut=4):
    return verdict is not None and min(verdict.faithfulness, verdict.citation, verdict.relevance) >= cut


def judge_tokens(judge):
    return judge.stats["prompt_tokens"], judge.stats["completion_tokens"], judge.stats["calls"]


# ---- 7. batching ---------------------------------------------------------------------------------------------------
def run_concurrent(latencies_s, workers, scale=100.0):
    """Send the calls through a thread pool; each call 'takes' its simulated latency (slept at 1/scale speed). Returns
    the measured wall time scaled back up, so the queueing is real even though the latencies are simulated."""
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(lambda s: time.sleep(s / scale), latencies_s))
    return (time.perf_counter() - t0) * scale


def packed_judge_tokens(items, few_shot=True):
    """Prompt tokens to judge len(items) answers in ONE call: the system prompt, rubric and examples are sent once,
    then one <item> block per answer. items: (question, chunks, answer)."""
    head = J.SYSTEM_J + "\nTASK: JUDGE_BATCH\n" + J.RUBRIC + (J.EXAMPLES if few_shot else "") + \
        'Return JSON only: {"verdicts": [one verdict per item, in order]}\n'
    body = "".join(f'<item n="{i}">\n' + J.judge_messages(q, c, a)[1]["content"].split("RUBRIC")[0] + "</item>\n"
                   for i, (q, c, a) in enumerate(items))
    return G.est_tokens(head) + G.est_tokens(body), G.est_tokens(head)
