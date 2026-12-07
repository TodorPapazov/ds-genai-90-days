# Day 44: four ways to turn text into vectors, all with the same .embed(list_of_texts) -> numpy array.
#   tfidf  word counts weighted by rarity (numpy only, offline). Matches WORDS, not meaning.
#   hash   MOCK embedder: hashed character trigrams (numpy only, offline, deterministic). Same shape as an
#          API result, no understanding at all. Good for testing code paths without a key.
#   st     sentence-transformers all-MiniLM-L6-v2 on CPU (optional: pip install sentence-transformers).
#          A real small embedding model that runs on your laptop. Downloads about 90 MB the first time.
#   api    an OpenAI-compatible POST /v1/embeddings (default base URL: xAI). Needs a key in an env var.
# Keys live ONLY in environment variables. Never paste a key into this file, a notebook, or git.
import hashlib, json, os, re, time, urllib.error, urllib.request
import numpy as np

STOP = set("a an and the of in on at to for with from by is was were be been after before into then "
           "this that as or no not per day days".split())


def tokens(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


def est_tokens(text):
    return max(1, round(len(text) / 4))  # rough rule: about 4 characters per token in English


class TfidfEmbedder:
    name = "tfidf"

    def __init__(self, normalize=True):
        self.normalize = normalize

    def fit(self, docs):
        vocab = sorted({w for d in docs for w in tokens(d)})
        self.vocab = {w: i for i, w in enumerate(vocab)}
        df = np.zeros(len(vocab))
        for d in docs:
            for w in set(tokens(d)):
                df[self.vocab[w]] += 1
        self.idf = np.log((1 + len(docs)) / (1 + df)) + 1  # smoothed idf, same formula as scikit-learn
        return self

    def embed(self, texts):
        X = np.zeros((len(texts), len(self.vocab)))
        for i, t in enumerate(texts):
            for w in tokens(t):
                if w in self.vocab:  # words never seen in the notes are dropped: a big weakness
                    X[i, self.vocab[w]] += 1
        X *= self.idf
        if self.normalize:
            X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        return X


class HashEmbedder:
    """MOCK. Each character trigram is hashed (md5, so it is the same on every computer) to one of
    `dim` slots with a +1 or -1 sign. Similar spelling -> similar vector. It knows nothing about meaning."""
    name = "hash"

    def __init__(self, dim=256):
        self.dim = dim

    def embed(self, texts):
        X = np.zeros((len(texts), self.dim))
        for i, t in enumerate(texts):
            s = " " + re.sub(r"\s+", " ", t.lower()) + " "
            for j in range(len(s) - 2):
                h = int(hashlib.md5(s[j:j + 3].encode()).hexdigest()[:8], 16)
                X[i, h % self.dim] += 1 if (h >> 31) & 1 else -1
        return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


class STEmbedder:
    name = "st"

    def __init__(self, model="sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # optional dependency
        self.model_name = model
        self.m = SentenceTransformer(model, device="cpu")

    def embed(self, texts):
        return np.asarray(self.m.encode(list(texts), batch_size=32, normalize_embeddings=True))


class ApiEmbedder:
    """POST {base_url}/embeddings, body {"model", "input": [..], "encoding_format": "float"}.
    Response: {"data": [{"index", "embedding": [...]}], "usage": {"prompt_tokens", "total_tokens"}}.
    Checked against the xAI OpenAPI spec (api.x.ai/api-docs/openapi.json) on Nov 29, 2026.
    The model id and the price are NOT certain: list what your key can use first (list_models)."""
    name = "api"

    def __init__(self, key, base_url=None, model=None, batch_size=32, prefix=True):
        self._key = key
        self.base_url = (base_url or os.environ.get("EMBED_BASE_URL", "https://api.x.ai/v1")).rstrip("/")
        self.model = model or os.environ.get("EMBED_MODEL", "v1")
        self.batch_size, self.prefix = batch_size, prefix
        self.tokens_used = 0

    def _post(self, path, body=None, tries=3, timeout=30):
        data = json.dumps(body).encode() if body is not None else None
        for attempt in range(1, tries + 1):
            req = urllib.request.Request(f"{self.base_url}{path}", data=data, method="POST" if data else "GET",
                                         headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504) and attempt < tries:
                    time.sleep(2 ** attempt)
                    continue
                raise RuntimeError(f"HTTP {e.code}: {e.read()[:200].decode(errors='replace')}")

    def list_models(self):
        return self._post("/embedding-models")  # xAI only; other providers use GET /models

    def embed(self, texts, kind="passage"):
        out = []
        for i in range(0, len(texts), self.batch_size):  # batch: one request for many texts
            chunk = list(texts[i:i + self.batch_size])
            if self.prefix:  # xAI docs suggest "query: " and "passage: " prefixes for retrieval
                chunk = [f"{kind}: {t}" for t in chunk]
            r = self._post("/embeddings", {"model": self.model, "input": chunk, "encoding_format": "float"})
            rows = sorted(r["data"], key=lambda d: d["index"])  # keep the input order
            out += [d["embedding"] for d in rows]
            self.tokens_used += (r.get("usage") or {}).get("prompt_tokens", sum(est_tokens(t) for t in chunk))
        return np.asarray(out, dtype=np.float64)


def api_key():
    return os.environ.get("EMBED_API_KEY") or os.environ.get("LLM_API_KEY") or os.environ.get("XAI_API_KEY")


def make(name, docs):
    if name == "tfidf":
        return TfidfEmbedder().fit(docs)
    if name == "hash":
        return HashEmbedder()
    if name == "st":
        return STEmbedder()
    if name == "api":
        k = api_key()
        if not k:
            raise SystemExit("No EMBED_API_KEY / XAI_API_KEY in the environment. Run without 'api' (offline).")
        return ApiEmbedder(k)
    raise ValueError(name)
