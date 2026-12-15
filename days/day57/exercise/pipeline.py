# Day 49: ONE configurable retrieval pipeline built from the Day 43-48 parts. numpy + pandas + pydantic;
# MiniLM and the cross-encoder only if sentence-transformers is installed (numpy fallbacks otherwise).
#   query -> [LLM: structured filter (Day 43 + 45)] -> [LLM: rewrite / multi-query / HyDE / router (Day 48)]
#         -> BM25 + dense over section-aware chunks (Days 44, 46, 47) -> RRF -> metadata pre-filter
#         -> rerank the top N (Day 47) -> top_k chunks
# Every switch lives in a PipelineConfig (pipeline_config.py), so an ablation is just a different config.
import json, re, time
import numpy as np
import embedders as E
import hybrid as H
import query_transform as T
from chunking import chunk_note
from pipeline_config import PipelineConfig, QueryFilter
from pydantic import ValidationError

# ---- 1. the structured-output task for the metadata filter (same prompt goes to the mock and to a real LLM) ----------
T.PROMPTS["filter"] = (
    "TASK: FILTER\nReturn JSON {{\"dx\": <one of heart_failure, copd, pneumonia, sepsis_uti, dka, stroke, afib, hip_fracture, "
    "or null>, \"section\": <one of CC, HPI, PMH, COURSE, EXAM, RESULTS, ASSESSMENT, PLAN, MEDICATIONS, ALLERGIES, FOLLOW_UP, "
    "or null>}}. Use null unless the query clearly names the admission diagnosis or the section. JSON only.\n<query>{q}</query>")
DX_TERMS = {  # the MOCK's rules: diagnosis words and abbreviations only (no drug or symptom hints)
    "heart_failure": r"heart failure|\bchf\b|\bhfref\b|\bhf\b", "copd": r"\bcopd\b|\baecopd\b|emphysema",
    "pneumonia": r"pneumonia|\bpna\b|\bcap\b", "sepsis_uti": r"sepsis|septic|\buti\b|\bpyelo|kidney infection",
    "dka": r"\bdka\b|ketoacidosis", "stroke": r"stroke|\bcva\b", "afib": r"atrial fibrillation|\bafib\b|\baf\b|irregular heartbeat",
    "hip_fracture": r"\bhip\b|hemiarthroplasty"}
SEC_TERMS = [("ALLERGIES", r"allerg"), ("MEDICATIONS", r"discharge med|medication list"), ("FOLLOW_UP", r"follow[- ]?up|f/u\b")]


class MockPipelineLLM(T.MockQueryLLM):
    """Day 48 mock + one more task: FILTER returns a JSON object (structured output). Deterministic and offline.
    Rule: the diagnosis named EARLIEST in the query wins ('CVA ... r/o AF' -> stroke); no diagnosis word -> null."""

    def answer(self, task, q):
        if task != "filter":
            return super().answer(task, q)
        ql = q.lower()
        hits = [(m.start(), dx) for dx, pat in DX_TERMS.items() for m in [re.search(pat, ql)] if m]
        sec = next((s for s, pat in SEC_TERMS if re.search(pat, ql)), None)
        return json.dumps({"dx": min(hits)[1] if hits else None, "section": sec})


def parse_filter(content):
    """LLM text -> QueryFilter. Anything invalid FAILS OPEN (no filter) and is counted, never crashes the search."""
    m = re.search(r"\{.*\}", content or "", re.S)
    try:
        return QueryFilter.model_validate_json(m.group(0)), True
    except (ValidationError, AttributeError, ValueError):
        return QueryFilter(), False


class LSA:
    """numpy dense FALLBACK (Days 47-48): TF-IDF squeezed to 128 dimensions with an SVD."""

    def fit(self, docs, dim=128):
        self.t = E.TfidfEmbedder().fit(docs)
        _, _, Vt = np.linalg.svd(self.t.embed(docs), full_matrices=False)
        self.V = Vt[:dim].T
        return self

    def embed(self, texts):
        Z = self.t.embed(texts) @ self.V
        return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)


class Resources:
    """Everything expensive, built once and shared by all configs: indexes per (chunking, dense model), models, LLM cache."""

    def __init__(self, notes, llm, cache_path=None, ce_model="cross-encoder/ms-marco-MiniLM-L6-v2"):
        self.notes, self.llm = notes, llm
        self.dx_of = dict(zip(notes.note_id, notes.dx))
        self.tr = T.Transformer(llm, cache_path)
        self.indexes, self._st, self._ce, self.ce_model = {}, None, None, ce_model
        self.ce_error = None

    def minilm(self):
        if self._st is None:
            self._st = E.STEmbedder()
        return self._st

    def cross_encoder(self):
        if self._ce is None:
            from sentence_transformers import CrossEncoder
            self._ce = CrossEncoder(self.ce_model, device="cpu")
        return self._ce

    def index(self, cfg: PipelineConfig):
        ck = cfg.chunking
        key = (ck.model_dump_json(), cfg.retrieval.dense_model)
        if key not in self.indexes:
            chunks = []
            for r in self.notes.itertuples():
                kw = {"max_chars": ck.max_chars} if ck.strategy == "section" else {"size": ck.max_chars, "overlap": ck.overlap}
                chunks += chunk_note(r.note_id, r.text, ck.strategy, header_prefix=ck.header_prefix, **kw)
            texts = [c["embed_text"] for c in chunks]
            emb = self.minilm() if cfg.retrieval.dense_model == "minilm" else LSA().fit(texts)
            t0 = time.perf_counter()
            Cm = emb.embed(texts)
            self.indexes[key] = {"chunks": chunks, "texts": texts, "emb": emb, "C": Cm, "bm25": H.BM25().fit(texts),
                                 "dx": np.array([self.dx_of[c["note_id"]] for c in chunks]),
                                 "section": np.array([c["section"] for c in chunks]),
                                 "embed_s": time.perf_counter() - t0}
        return self.indexes[key]

    def llm_usage(self, task, q):
        """Tokens of one (task, query) call from the cache. Cache hits are free in money, but we price every query as if
        it were new, because in production most queries are."""
        key = f"{getattr(self.llm, 'model', self.llm.name)}|{task}|{q}"
        u = self.tr.cache.get(key, {}).get("usage", {})
        return u.get("prompt_tokens", 0), u.get("completion_tokens", 0)


class Pipeline:
    def __init__(self, cfg: PipelineConfig, res: Resources):
        self.cfg, self.res = cfg, res
        self.ix = res.index(cfg)

    def plan(self, q):
        """LLM steps for one query (run BEFORE the timer: a mock answers in microseconds, a real LLM in hundreds of ms).
        Returns the texts each leg searches, the filter, and the LLM tasks used (for cost)."""
        cfg, tr, tasks = self.cfg, self.res.tr, []
        f, f_ok = QueryFilter(), True
        if cfg.filter.enabled:
            raw = tr("filter", q)
            tasks.append("filter")
            f, f_ok = parse_filter(raw)
        mode = cfg.transform.mode
        route = T.route(q) if mode == "router" else None
        if route:
            mode = {"abbrev": "rewrite", "keyword": "bm25_only", "semantic": "hyde"}[route]
        dq, kq = [q], [q]
        if mode == "rewrite":
            rw = tr("rewrite", q); tasks.append("rewrite"); dq, kq = [rw], [rw]
        elif mode == "multi":
            mq = tr("multi", q)[:cfg.transform.n_variants]; tasks.append("multi"); dq = kq = [q] + mq
        elif mode == "hyde":
            hy = tr("hyde", q); tasks.append("hyde"); dq = [hy]          # BM25 stays on the user's own words
        if not cfg.retrieval.dense or mode == "bm25_only":
            dq = [] if cfg.retrieval.bm25 else dq
        if not cfg.retrieval.bm25:
            kq = []
        rq = q
        if cfg.rerank.query == "rewritten":
            rq = tr("rewrite", q)
            if "rewrite" not in tasks:
                tasks.append("rewrite")
        return {"dq": dq, "kq": kq, "filter": f, "filter_ok": f_ok, "tasks": tasks, "route": route, "rerank_q": rq}

    def mask(self, f):
        allowed = np.ones(len(self.ix["chunks"]), bool)
        if self.cfg.filter.enabled:
            if "dx" in self.cfg.filter.fields and f.dx:
                allowed &= self.ix["dx"] == f.dx
            if "section" in self.cfg.filter.fields and f.section:
                allowed &= self.ix["section"] == f.section
            if not allowed.any():   # a filter that removes everything is ignored (fail open), and you log it
                allowed[:] = True
        return allowed

    def search(self, q, plan=None):
        """Returns (top_k chunk indices, info). info has the timing, the pre-rerank order and the plan."""
        p = plan or self.plan(q)
        cfg, ix = self.cfg, self.ix
        t0 = time.perf_counter()
        lists = []
        if p["dq"]:
            lists.append(ix["emb"].embed(p["dq"]) @ ix["C"].T)
        if p["kq"]:
            lists.append(ix["bm25"].score_many(p["kq"]))
        S = np.vstack(lists)
        allowed = self.mask(p["filter"])
        S[:, ~allowed] = -np.inf                      # PRE-filter: excluded chunks rank last in every list
        fused = S[0] if len(S) == 1 else H.rrf(S, k=cfg.retrieval.rrf_k).sum(axis=0)
        fused = np.where(allowed, fused, -np.inf)
        pool = max(cfg.top_k, cfg.rerank.candidates if cfg.rerank.mode != "none" else 0)
        order = np.argsort(-fused, kind="stable")[:pool]
        order = order[np.isfinite(fused[order])]
        pre = order.copy()
        t_rr = 0.0
        if cfg.rerank.mode != "none" and len(order):
            t1 = time.perf_counter()
            cand = order[:cfg.rerank.candidates]
            if cfg.rerank.mode == "cross-encoder":
                sc = self.res.cross_encoder().predict([(p["rerank_q"], ix["texts"][j]) for j in cand], batch_size=32,
                                                      show_progress_bar=False)
            else:
                sc = H.lexical_rerank(p["rerank_q"], [ix["texts"][j] for j in cand])
            order = np.concatenate([H.rerank(cand, sc), order[cfg.rerank.candidates:]])
            t_rr = time.perf_counter() - t1
        ms = (time.perf_counter() - t0) * 1000
        return order[:cfg.top_k], {"ms": ms, "rerank_ms": t_rr * 1000, "pre": pre, "n_allowed": int(allowed.sum()), **p}
