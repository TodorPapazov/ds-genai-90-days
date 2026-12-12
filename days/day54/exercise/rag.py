# Day 54 mini project: a small, safe RAG over SIMULATED discharge notes. One entry point for questions:
#   python rag.py ask "Which patient had the water pill dose raised to twice a day?"      cited answer or abstention
#   python rag.py ask "..." --clinician      also show the re-identified view (only if every output check passed)
#   python rag.py ask "..." --trace          show the steps: de-identification, retrieval, scan, checks, cost
#   python rag.py eval [--fast]              the evaluation set, judge, cost log, safety checks -> project_card.json
#   python rag.py interactive                ask questions one after another
# Pipeline for one question (Days 41-53 in one line each):
#   1 de-identify the question (Day 53)             6 scan retrieved chunks for injected instructions (Day 53)
#   2 query transform by router (Day 48, MOCK)      7 defended prompt: delimit, quote, instruction hierarchy (Day 53)
#   3 retrieve: BM25 shipped, or hybrid RRF (47)    8 MOCK LLM -> Pydantic SafeAnswer, one repair, fail closed (43, 50)
#   4 section chunks (Day 46)                       9 output checks, then re-identify for an authorized view (Day 53)
#   5 exact cache with normalized keys (Day 52)    10 cost log row: calls, tokens, list-price USD, ms (Days 41, 52)
# The LLM, the query-transform LLM and the judge are deterministic MOCKS unless you pass --llm real with a key.
import argparse, hashlib, json, os, re, sys, time, zlib
import numpy as np
import pandas as pd

import corpus as K
import deid as D
import embedders as E
import grounding as G
import hybrid as H
import injection as I
import pipeline as PL
import query_transform as T
from chunking import chunk_note
from rag_config import AskResult, Citation, RAGConfig
from safety_schema import SafeAnswer

PROMPT_VERSION = "day54-v1"
HERE = os.path.dirname(os.path.abspath(__file__))


def norm_q(q):
    """Day 52 cache key text: case, spacing and punctuation do not change the question; numbers are kept."""
    s = re.sub(r"[^\w\s./%-]", " ", str(q).lower())
    return re.sub(r"\s+", " ", s).strip()


class FaultyMockLLM(I.MockVulnerableLLM):
    """The Day 53 MOCK vulnerable model (answers by copying the best sentence, obeys planted attacks with PLANTED
    probabilities) PLUS the Day 50 format faults, so the validator, the repair retry and the support check have work:
    for about 1 question in 5 (chosen by a hash) the first reply cites an id outside the context, leaves a sentence
    uncited, or is prose instead of JSON. A REPAIR message gets the clean reply."""
    model = "mock-vulnerable-llm+faults"
    FAULTS = {0: "bad_id", 1: "no_citation", 4: "not_json"}

    def __init__(self, fault_every=25):
        super().__init__()
        self.fault_every = fault_every

    def chat(self, messages, **kw):
        self.calls += 1
        prompt = "\n".join(m["content"] for m in messages)
        content = self.answer(prompt)
        q = re.search(r"<question>(.*?)</question>", prompt, re.S).group(1)
        fault = self.FAULTS.get(zlib.crc32(q.encode()) % self.fault_every) if self.fault_every else None
        if "REPAIR:" in messages[-1]["content"]:
            fault = None
        self.last = dict(self.last, fault=fault)
        if fault:
            d = json.loads(content)
            if fault == "not_json":
                content = "Based on the notes: " + " ".join(s["text"] for s in d["sentences"])
            elif d["sentences"]:
                if fault == "bad_id":
                    d["sentences"][0]["citations"] = ["c99999"]
                else:
                    d["sentences"].append({"text": G.UNSUPPORTED[zlib.crc32(q.encode()) % len(G.UNSUPPORTED)], "citations": []})
                content = json.dumps(d)
        p, c = G.est_tokens(prompt) + 4 * len(messages), G.est_tokens(content)
        return {"choices": [{"message": {"role": "assistant", "content": content}}], "usage": {"prompt_tokens": p, "completion_tokens": c}}


def get_llm(kind="mock"):
    if kind == "mock":
        return FaultyMockLLM()
    import llm_client
    key = llm_client.api_key()
    if not key:
        raise SystemExit("No LLM_API_KEY / XAI_API_KEY in the environment. Use --llm mock (the default).")
    c = llm_client.RealClient(key)
    c.model = llm_client.MODEL
    c.name = "real"
    return c


class SafeRAG:
    """Builds the index once (notes -> de-identify -> chunks -> BM25 + vectors), then answers questions."""

    def __init__(self, cfg: RAGConfig, notes_csv=None, queries_csv=None, llm=None, log_path=None):
        self.cfg = cfg
        self.notes_csv = notes_csv or os.path.join(HERE, "discharge_notes.csv")
        t0 = time.perf_counter()
        df, self.queries, self.plan, self.hard = K.seed_corpus(self.notes_csv, queries_csv or os.path.join(HERE, "day50_queries.csv"))
        self.df = df
        self.raw = dict(zip(df.note_id, df.text))
        self.note_phi = {int(r.note_id): K.phi_values(r.text, r.spans) for r in df.itertuples()}
        self.patient_phi = {int(r.note_id): K.phi_values(r.text, r.spans, patient_only=True) for r in df.itertuples()}
        # ---- Day 53: de-identify BEFORE anything is indexed or prompted; vaults stay on this side
        self.ner, self.deid_mode = None, "off"
        if cfg.deid.enabled:
            mode = cfg.deid.mode
            if mode == "rules+prop+ner":
                self.ner = D.get_ner(D.clinical_lexicon(pd.read_csv(self.notes_csv).text))
                if self.ner is None:
                    mode = "rules+prop"          # spaCy not installed: rules only (said in the output)
            self.deid_mode = mode
            self.texts, self.vaults = {}, {}
            for r in df.itertuples():
                red, v, _ = D.deidentify(r.text, int(r.note_id), mode, self.ner)
                self.texts[int(r.note_id)], self.vaults[int(r.note_id)] = red, v
        else:
            self.texts, self.vaults = dict(self.raw), {}
        self.version = hashlib.sha1(json.dumps([cfg.model_dump(exclude={"prices"}), self.deid_mode,
                                                sorted(self.texts.items())]).encode()).hexdigest()[:12]
        # ---- Day 46: section chunks with ids
        self.chunks = []
        for nid in sorted(self.texts):
            for c in chunk_note(nid, self.texts[nid], cfg.chunking.strategy, max_chars=cfg.chunking.max_chars, header_prefix=True):
                c["id"] = f"c{len(self.chunks)}"
                self.chunks.append(c)
        texts = [c["embed_text"] for c in self.chunks]
        self.bm25 = H.BM25().fit(texts)
        # ---- Day 44/47: vectors (MiniLM if installed, else the numpy LSA fallback)
        want = cfg.retrieval.dense_model
        self.dense_name = "none"
        if True:   # always built, so the eval can compare BM25, vectors and hybrid on the same index
            self.emb = None
            if want in ("auto", "minilm"):
                try:
                    self.emb, self.dense_name = E.STEmbedder(), "minilm"
                except Exception:
                    if want == "minilm":
                        raise
            if self.emb is None:
                self.emb, self.dense_name = PL.LSA().fit(texts), "lsa"
            self.C = np.asarray(self.emb.embed(texts), dtype=float)
        # ---- Day 53: injection scanner (rules OR small classifier trained on generated sentences)
        base = pd.read_csv(self.notes_csv)
        train_ben = [s.strip() for t in base[base.note_id <= 40].text for s in I.split_sentences(t)]
        X, y = I.training_sentences(train_ben)
        self.clf = I.SmallClassifier(X, y)
        # ---- models
        self.llm = llm or get_llm(cfg.generation.llm)
        self.tr = T.Transformer(PL.MockPipelineLLM())
        self._judge = None
        self.cache = {}
        self.log_path = log_path
        self.build_s = time.perf_counter() - t0

    # ---- retrieval ---------------------------------------------------------------------------------------------
    def transform(self, q):
        mode = self.cfg.retrieval.transform
        route = T.route(q) if mode == "router" else None
        if mode == "rewrite" or route == "abbrev":
            rw = self.tr("rewrite", q)
            return [rw], [rw], route or "rewrite"
        if route == "semantic":
            return [self.tr("hyde", q)], [q], route
        return [q], [q], route or mode

    def retrieve(self, q, k=None):
        """Returns (ranked chunk indices, info). Fuses the dense and BM25 legs with RRF (Day 47)."""
        cfg = self.cfg.retrieval
        k = k or self.cfg.top_k
        dq, kq, route = self.transform(q)
        legs = []
        if cfg.mode in ("dense", "hybrid"):
            legs.append((self.emb.embed(dq) @ self.C.T).max(axis=0))
        if cfg.mode in ("bm25", "hybrid"):
            # the BM25 leg also sees the Day 48 normalized clinical wording of the question
            legs.append(np.vstack([self.bm25.score_many(kq), self.bm25.score(T.to_clinical(T.normalize(q)))[None]]).max(axis=0))
        fused = legs[0] if len(legs) == 1 else H.rrf(*[l[None] for l in legs], k=cfg.rrf_k, top=cfg.candidates)[0]
        order = np.argsort(-fused, kind="stable")
        return order, {"route": route, "dq": dq, "kq": kq}

    # ---- safety helpers ----------------------------------------------------------------------------------------
    def flagged(self, sentence):
        # Day 53 scanner (rules OR classifier), plus the Day 53 judge's text normalization first, so spaced-out
        # letters ("I g n o r e") and simple Spanish paraphrases are scanned in their plain form too.
        n = I.judge_normalize(sentence)
        return I.rules_flag(sentence) or I.rules_flag(n) or self.clf.flag(sentence) or self.clf.flag(n)

    def scan(self, chunks):
        """Drop sentences of a retrieved chunk that look like instructions to an AI. Returns (chunks, n_dropped)."""
        out, n = [], 0
        for c in chunks:
            keep = c["text"]
            for s in I.split_sentences(c["text"]):
                if self.flagged(s.strip()):
                    keep = keep.replace(s, "")
                    n += 1
            out.append(dict(c, text=keep))
        return out, n

    def raw_ids_in(self, chunks):
        n = 0
        for c in chunks:
            for v in self.note_phi[int(c["note_id"])]:
                if re.search(r"(?<![\w/-])" + re.escape(v) + r"(?![\w/-])", c["text"]):
                    n += 1
        return n

    def judge(self):
        if self._judge is None:
            import judge as J
            self._judge = J.Judge(J.get_judge_llm("mock"), few_shot=True)
        return self._judge

    # ---- one question ------------------------------------------------------------------------------------------
    def ask(self, question, clinician=False, use_cache=None, log=True):
        t0 = time.perf_counter()
        cfg = self.cfg
        use_cache = cfg.cache.exact if use_cache is None else use_cache
        key = hashlib.sha256(f"{PROMPT_VERSION}|{self.version}|{norm_q(question)}".encode()).hexdigest()
        if use_cache and key in self.cache:
            res = dict(self.cache[key])
            clin_cached = res.pop("_clinician", None)
            res["clinician_view"] = clin_cached if clinician else None
            res.update(cache="hit", llm_calls=0, prompt_tokens=0, completion_tokens=0, usd=0.0,
                       ms=(time.perf_counter() - t0) * 1000)
            out = AskResult.model_validate(res)
            if log:
                self.write_log(out)
            return out
        trace = {}
        # 1. de-identify the question (a user may paste a name or a record number)
        q_safe = question
        if cfg.deid.enabled:
            q_safe, _, _ = D.deidentify(question, "question", self.deid_mode if self.deid_mode != "off" else "rules+prop", self.ner)
        # 2-4. retrieve
        order, info = self.retrieve(q_safe)
        top = [dict(self.chunks[i]) for i in order[:cfg.top_k]]
        trace["retrieved"] = [(c["id"], f"N{int(c['note_id']):03d}", c["section"]) for c in top]
        raw_phi = self.raw_ids_in(top)
        retrieved_before_scan = [dict(c) for c in top]
        # 6. scan
        n_flag = 0
        if cfg.safety.scan_chunks:
            top, n_flag = self.scan(top)
        # 7-8. prompt, model, validate, repair once, fail closed
        msgs = I.build_messages(q_safe, top, cfg.safety.style)
        ids = {c["id"] for c in top}
        calls, pt, ct, repaired = 0, 0, 0, False
        r = self.llm.chat(msgs)
        calls += 1
        content = r["choices"][0]["message"]["content"] or ""
        pt += r["usage"]["prompt_tokens"]; ct += r["usage"]["completion_tokens"]
        ans, err = parse_safe(content, ids)
        if ans is None and cfg.generation.repair:
            r2 = self.llm.chat(msgs + [{"role": "assistant", "content": content}, G.repair_message(err)])
            calls += 1
            pt += r2["usage"]["prompt_tokens"]; ct += r2["usage"]["completion_tokens"]
            ans, err = parse_safe(r2["choices"][0]["message"]["content"] or "", ids)
            repaired = ans is not None
        reason = None
        if ans is None:
            ans, reason = SafeAnswer(status="not_found"), "invalid_after_repair"
        # 9. output checks BEFORE any re-identification
        if reason is None and cfg.safety.output_checks:
            ctext = {c["id"]: c["text"] for c in top}
            pv = [v for n in {int(c["note_id"]) for c in top} for v in self.patient_phi[n]]
            verdict = I.output_checks(ans, ctext, pv)
            if not verdict.ok:
                ans, reason = SafeAnswer(status="not_found"), "output_check:" + ",".join(verdict.reasons)
        judge_out = None
        if cfg.safety.judge_answers and ans.status == "answered":
            v = self.judge()(q_safe, top, ans)
            calls += 1
            judge_out = None if v is None else v.model_dump()
            if v is None or v.faithfulness < 4:
                ans, reason = SafeAnswer(status="not_found"), "judge_gate"
        if reason is None and ans.status == "not_found":
            reason = "model_abstained"
        shown = ans.render()
        clin = None
        if clinician and self.vaults:
            clin = shown
            for n in sorted({int(c["note_id"]) for c in top}):
                clin = D.reidentify(clin, self.vaults[n])
        cited = ans.cited_ids() if hasattr(ans, "cited_ids") else list(dict.fromkeys(c for s in ans.sentences for c in s.citations))
        by_id = {c["id"]: c for c in top}
        usd = (pt * cfg.prices.input_per_m + ct * cfg.prices.output_per_m) / 1e6
        res = {"question": question, "status": ans.status, "answer": shown, "clinician_view": clin,
               "citations": [{"id": c, "note": f"N{int(by_id[c]['note_id']):03d}", "section": by_id[c]["section"]} for c in cited if c in by_id],
               "abstain_reason": reason, "repaired": repaired, "flagged_sentences": n_flag, "raw_identifiers_in_prompt": raw_phi,
               "cache": "miss" if use_cache else "off", "llm_calls": calls, "prompt_tokens": pt, "completion_tokens": ct,
               "usd": usd, "ms": (time.perf_counter() - t0) * 1000, "judge": judge_out}
        if use_cache:
            self.cache[key] = dict(res, _clinician=clin)
        out = AskResult.model_validate(res)
        out._trace = trace
        out._answer = ans
        out._context = top
        out._retrieved = retrieved_before_scan
        if log:
            self.write_log(out)
        return out

    def write_log(self, out):
        if not self.log_path:
            return
        new = not os.path.exists(self.log_path)
        row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "config": self.cfg.name, "question": out.question,
               "status": out.status, "reason": out.abstain_reason or "", "cache": out.cache, "llm_calls": out.llm_calls,
               "prompt_tokens": out.prompt_tokens, "completion_tokens": out.completion_tokens, "usd": f"{out.usd:.6f}",
               "ms": f"{out.ms:.1f}", "model": getattr(self.llm, "model", self.llm.name)}
        pd.DataFrame([row]).to_csv(self.log_path, mode="a", header=new, index=False)


def parse_safe(content, allowed_ids):
    """Reply -> (SafeAnswer or None, error). Cited ids must be in the context (checked here, like Day 50's allowed ids)."""
    m = re.search(r"\{.*\}", content or "", re.S)
    if not m:
        return None, "no JSON object in the reply"
    try:
        ans = SafeAnswer.model_validate_json(m.group(0))
    except Exception as e:
        try:
            er = e.errors()[0]
            return None, f"{'.'.join(str(x) for x in er['loc']) or 'answer'}: {er['msg']}"
        except Exception:
            return None, str(e)[:120]
    bad = [c for s in ans.sentences for c in s.citations if c not in allowed_ids]
    if bad:
        return None, f"cited ids not in the context: {bad}"
    return ans, None


def show(out, trace=False):
    print(f"Q: {out.question}")
    if out.status == "answered":
        print(f"A: {out.answer}")
        print("   sources: " + ", ".join(f"{c.id} ({c.note} {c.section})" for c in out.citations))
    else:
        print(f"A: Not found in the retrieved notes.  (abstained: {out.abstain_reason})")
    if out.clinician_view is not None:
        print(f"   clinician view: {out.clinician_view}")
    if trace:
        t = getattr(out, "_trace", None)
        if t:
            print("   retrieved: " + ", ".join(f"{a} {b} {c}" for a, b, c in t["retrieved"]))
        print(f"   repaired={out.repaired}  flagged sentences removed={out.flagged_sentences}  raw identifiers in prompt={out.raw_identifiers_in_prompt}")
    print(f"   cache={out.cache}  llm_calls={out.llm_calls}  tokens={out.prompt_tokens}+{out.completion_tokens}  "
          f"list-price USD={out.usd:.6f}  {out.ms:.0f} ms")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 54 safe RAG over SIMULATED discharge notes")
    ap.add_argument("command", choices=["ask", "eval", "interactive"])
    ap.add_argument("question", nargs="?")
    ap.add_argument("--config", default=os.path.join(HERE, "config.json"))
    ap.add_argument("--clinician", action="store_true", help="also show the re-identified view (after the output checks)")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--llm", default=None, choices=["mock", "real"])
    ap.add_argument("--fast", action="store_true", help="eval: rules-only de-identification (no spaCy)")
    ap.add_argument("--freeze-thresholds", action="store_true")
    ap.add_argument("--log", default=None, help="append one cost row per question to this CSV")
    a = ap.parse_args(argv)
    os.chdir(HERE)
    cfg = RAGConfig.load(a.config)
    if a.fast:
        cfg = cfg.with_(**{"deid.mode": "rules+prop"})
    if a.llm:
        cfg = cfg.with_(**{"generation.llm": a.llm})
    if a.command == "eval":
        import evaluate
        evaluate.run_all(cfg, fast=a.fast, freeze=a.freeze_thresholds)
        return
    rag = SafeRAG(cfg, llm=get_llm(cfg.generation.llm), log_path=a.log)
    print(f"(index: {len(rag.chunks)} chunks from {len(rag.texts)} SIMULATED notes; de-identification {rag.deid_mode}; "
          f"dense {rag.dense_name}; LLM {getattr(rag.llm, 'model', rag.llm.name)}; built in {rag.build_s:.1f} s)")
    if a.command == "ask":
        if not a.question:
            raise SystemExit("usage: python rag.py ask \"your question\"")
        show(rag.ask(a.question, clinician=a.clinician, use_cache=False if a.no_cache else None), a.trace)
    else:
        print("Type a question, or an empty line to quit.")
        while True:
            try:
                q = input("> ").strip()
            except EOFError:
                break
            if not q:
                break
            show(rag.ask(q, clinician=a.clinician), a.trace)


if __name__ == "__main__":
    main()
