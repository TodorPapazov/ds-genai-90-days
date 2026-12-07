# Day 52: cost and latency habits for LLM apps, on the Day 49-51 grounded answer pipeline. All data is SIMULATED.
# The LLMs are deterministic MOCKS playing two roles (small, big) with list prices; their latency is an ASSUMED model.
# Measured for real on this machine: tokens of the actual prompts, cache lookups, embeddings, retrieval, rule checks.
#   python day52_cost_eval.py                      # MiniLM semantic cache + Day 49 MiniLM retrieval (sentence-transformers)
#   python day52_cost_eval.py --fast               # numpy only: char n-gram semantic cache, LSA retrieval
#   python day52_cost_eval.py --freeze-thresholds  # ALSO write this mode's floors to cost_thresholds.json
# Sections: 1 data + traffic, 2 prices, latency model, prompt anatomy, 3 baseline, 4 exact cache, 5 semantic cache,
#           6 token budgets, 7 model routing, 8 batching, 9 the habits ladder, 10 by request form,
#           11 Snowflake estimate, card + thresholds
import argparse, json, time
from datetime import date
import numpy as np
import pandas as pd
import grounding as G
import judge as J
import pipeline as P
import serving as S
from cost_schema import CostCard, CostMetrics, CostThresholds, ServingConfig
from day50_grounded_eval import context as d50_context, norm
from pipeline_config import PipelineConfig
from queries50 import build
from traffic import build_traffic

THRESHOLDS = [0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98]
BUDGETS = [80, 120, 160, 240, 320]
CAPS = [32, 48, 64, 96, 160, 400]
MAX_WRONG = 0.01     # semantic threshold: the most hits with at most 1% wrong hits per lookup (fold A)


# ---- reusable pieces (pytest imports these) ----------------------------------------------------------------------
def is_correct(answer, q):
    if q["kind"] == "answerable":
        return answer.status == "answered" and norm(q["key"]) in norm(answer.render())
    return answer.status == "not_found"


class Env:
    """Everything built once: notes, Day 49 retrieval, the mock models, the judge, the embedder, and memo tables so the
    same (model, question, context) is generated once (its COST is still counted every time a request needs it)."""

    def __init__(self, fast=False, quiet=False):
        notes, qdf = build()
        self.queries = qdf.to_dict("records")
        self.q_of = {int(q["qid"]): q for q in self.queries}
        res = P.Resources(notes, P.MockPipelineLLM())
        d = json.load(open("pipeline_card.json"))["config"]; d["name"] = "full-router"
        self.dense = not fast
        if self.dense:
            try:
                res.minilm(); res.cross_encoder()
                self.embedder = S.MiniLMEmbedder()
            except Exception as e:
                if not quiet:
                    print(f"(sentence-transformers not available: {type(e).__name__}; numpy fallbacks)")
                self.dense = False
        if not self.dense:
            d["retrieval"]["dense_model"], d["rerank"]["mode"] = "lsa", "lexical"
            self.embedder = S.CharNgramEmbedder()
        self.embedder.fit([q["query"] for q in self.queries])
        self.mode = "ship-minilm" if self.dense else "ci-numpy"
        self.pipe = P.Pipeline(PipelineConfig.model_validate(d), res)
        self.chunks = self.pipe.ix["chunks"]
        self.text_of = {f"c{j}": c["text"] for j, c in enumerate(self.chunks)}
        th50 = {t["config"]: t for t in json.load(open("answer_thresholds.json"))["thresholds"]}
        self.tau = th50["ship" if self.dense else "ci-numpy"]["tau"]
        self.llm = {"big": G.MockGroundedLLM(tau=self.tau), "small": S.MockSmallLLM(tau=self.tau)}
        self.judge = J.Judge(J.MockJudgeLLM(), few_shot=True)
        self._r, self._g, self._v, self._j = {}, {}, {}, {}
        self.pipe.search(self.queries[0]["query"])   # warm-up

    def retrieve(self, text):
        if text not in self._r:
            t0 = time.perf_counter()
            top, _ = self.pipe.search(text, self.pipe.plan(text))
            self._r[text] = ([int(j) for j in top], (time.perf_counter() - t0) * 1000)
        return self._r[text]

    def vec(self, text):
        if text not in self._v:
            t0 = time.perf_counter()
            v = self.embedder.encode([text])[0]
            self._v[text] = (v, (time.perf_counter() - t0) * 1000)
        return self._v[text]

    def context(self, text, cfg):
        top, ms = self.retrieve(text)
        ctx = d50_context(self.chunks, top[:3 if cfg.context == "k3" else 5])
        if cfg.context == "trim":
            ctx = S.trim_context(text, ctx, cfg.budget_tokens)
        return ctx, ms

    def generate(self, role, text, ctx, cap):
        key = (role, text, tuple((c["id"], len(c["text"])) for c in ctx), cap)
        if key not in self._g:
            gen = G.Generator(S.Capped(self.llm[role], cap), abstain=True, repair=True)
            o = gen(text, ctx)
            t0 = time.perf_counter()
            rows, _ = G.support_check(o["answer"], self.text_of, "overlap")
            final = G.keep_supported(o["answer"], rows)
            self._g[key] = {"answer": final, "pt": o["prompt_tokens"], "ct": o["completion_tokens"], "attempts": o["attempts"],
                            "failed_closed": o["failed_closed"], "dropped": sum(not r["supported"] for r in rows),
                            "check_ms": (time.perf_counter() - t0) * 1000}
        return self._g[key]

    def judge_answer(self, text, ctx, answer):
        key = (text, tuple(c["id"] for c in ctx), answer.model_dump_json())
        if key not in self._j:
            a0 = S.judge_tokens(self.judge)
            v = self.judge(text, ctx, answer)
            a1 = S.judge_tokens(self.judge)
            self._j[key] = {"pass": S.judge_pass(v), "pt": a1[0] - a0[0], "ct": a1[1] - a0[1], "attempts": a1[2] - a0[2]}
        return self._j[key]


def prefix_tokens(env):
    """Measured shared prefix between consecutive DIFFERENT requests, per prompt layout (what a provider can cache)."""
    qs = env.queries[:40]
    def avg(fn):
        ps = [S.flat(fn(q["query"], d50_context(env.chunks, env.retrieve(q["query"])[0][:5]))) for q in qs]
        return int(np.mean([S.shared_prefix_tokens(a, b) for a, b in zip(ps, ps[1:])]))
    return {"default": avg(G.build_messages), "static_first": avg(S.messages_static_first),
            "judge_default": S.shared_prefix_tokens("system: " + J.SYSTEM_J + "\nuser: TASK: JUDGE_ANSWER\n<context>\n<chunk id=\"c1",
                                                    "system: " + J.SYSTEM_J + "\nuser: TASK: JUDGE_ANSWER\n<context>\n<chunk id=\"c2")}


def route(env, cfg, text, ctx):
    """Returns (calls, out, escalated, judged). calls: list of (role, prompt_tokens, completion_tokens, attempts)."""
    calls, judged, escalated = [], False, False
    def gen(role):
        o = env.generate(role, text, ctx, cfg.max_output_tokens)
        calls.append((role, o["pt"], o["ct"], o["attempts"], o["check_ms"]))
        return o
    if cfg.route in ("big", "small"):
        return calls, gen(cfg.route), False, False
    if cfg.route == "rules":
        r = S.rules_router(text)
        return calls, gen(r), r == "big", False
    o = gen("small")
    escalated = S.needs_escalation(o, cfg.accept_small_abstain)
    if not escalated and cfg.route == "cascade_judge" and o["answer"].status == "answered":
        j = env.judge_answer(text, ctx, o["answer"])
        calls.append(("judge", j["pt"], j["ct"], j["attempts"], 0.0))
        judged, escalated = True, not j["pass"]
    if escalated:
        o = gen("big")
    return calls, o, escalated, judged


def serve(env, reqs, cfg, prefix, update=None):
    """Replay a request log through one ServingConfig. One row per request: what was served, from where, at what
    cost and latency, and whether it was right. update = (request index, [note ids]) bumps those notes' versions."""
    scope = f"{cfg.route}|{cfg.context}|{cfg.budget_tokens}|{cfg.max_output_tokens}|{cfg.accept_small_abstain}"
    exact = S.ExactCache(versioned=cfg.versioned_keys) if cfg.exact_cache else None
    sem = S.SemanticCache(cfg.sem_threshold, cfg.entity_guard, cfg.versioned_keys) if cfg.semantic_cache else None
    pre = prefix["static_first" if cfg.static_prefix_first else "default"]
    versions, rows = {}, []
    for r in reqs.itertuples(index=False):
        if update and r.rid == update[0]:
            for n in update[1]:
                versions[n] = versions.get(n, 0) + 1
        local_ms, e, how, st, sim = 0.0, None, "", "", np.nan
        if exact:
            t0 = time.perf_counter()
            e, st = exact.get(r.text, scope, versions)
            local_ms += (time.perf_counter() - t0) * 1000
            how = "exact" if e else ""
        if e is None and sem:
            v, ems = env.vec(r.text)
            t0 = time.perf_counter()
            e, sim, st2 = sem.get(r.text, v, scope, versions)
            local_ms += ems + (time.perf_counter() - t0) * 1000
            how, st = ("semantic", st2) if e else ("", st if st == "invalidated" else st2)
        calls, esc, judged = [], False, False
        if e is not None:
            served = e["value"]
        else:
            ctx, rms = env.context(r.text, cfg)
            calls, out, esc, judged = route(env, cfg, r.text, ctx)
            local_ms += rms
            served = {"answer": out["answer"], "intent": r.intent}
            deps = {int(c["note_id"]): versions.get(int(c["note_id"]), 0) for c in ctx}
            if exact:
                exact.put(r.text, scope, served, deps)
            if sem:
                sem.put(r.text, env.vec(r.text)[0], scope, served, deps)
        usd = sum(S.MODELS[c[0]].cost(c[1], c[2], (pre if c[0] != "judge" else prefix["judge_default"]) * c[3]) for c in calls)
        llm_s = sum(S.sim_latency_s(S.MODELS[c[0]], c[1] / c[3], c[2] / c[3], f"{r.rid}|{c[0]}|{k}") for c in calls for k in range(c[3]))
        local_ms += sum(c[4] for c in calls)
        gradable = r.form != "near_miss"
        rows.append({"rid": r.rid, "qid": r.qid, "intent": r.intent, "form": r.form, "fold": r.fold, "kind": r.kind, "qtype": r.qtype,
                     "hit": how, "status": st, "sim": sim, "wrong_hit": bool(how and served["intent"] != r.intent),
                     "stale": st == "stale", "invalidated": st == "invalidated", "calls": sum(c[3] for c in calls),
                     "small_calls": sum(c[3] for c in calls if c[0] == "small"), "big_calls": sum(c[3] for c in calls if c[0] == "big"),
                     "judge_calls": sum(c[3] for c in calls if c[0] == "judge"),
                     "pt": sum(c[1] for c in calls), "ct": sum(c[2] for c in calls),
                     "pt_small": sum(c[1] + c[2] for c in calls if c[0] == "small"),
                     "pt_big": sum(c[1] + c[2] for c in calls if c[0] in ("big", "judge")),
                     "usd": usd, "latency_s": llm_s + local_ms / 1000, "local_ms": local_ms, "escalated": esc, "judged": judged,
                     "status_out": served["answer"].status,
                     "correct": bool(is_correct(served["answer"], env.q_of[r.qid])) if gradable else np.nan})
    return pd.DataFrame(rows)


def metrics(name, d):
    hits = d.hit != ""
    return {"config": name, "requests": len(d), "usd_per_1k": float(d.usd.sum() / len(d) * 1000),
            "llm_calls_per_request": float(d.calls.mean()), "prompt_tokens_per_request": float(d.pt.mean()),
            "mean_s": float(d.latency_s.mean()), "p50_s": S.pct(d.latency_s, 50), "p95_s": S.pct(d.latency_s, 95), "hit_rate": float(hits.mean()),
            "wrong_hit_rate": float(d.wrong_hit.mean()), "stale_hits": int(d.stale.sum()),
            "quality": float(d.correct.dropna().mean()), "escalated_share": float(d.escalated.mean())}


def base_log(env, fold=None):
    qs = [q for q in env.queries if fold is None or (q["qid"] % 2 == 0) == (fold == "A")]
    return pd.DataFrame([{"rid": i, "qid": int(q["qid"]), "intent": str(q["qid"]), "form": "verbatim", "near_miss": "",
                          "kind": q["kind"], "qtype": q["qtype"], "text": q["query"], "fold": "A" if q["qid"] % 2 == 0 else "B"}
                         for i, q in enumerate(qs)])


def traffic(env):
    t = build_traffic(env.queries)
    return t, (t.attrs["update_at"], t.attrs["updated_notes"])


def line(m):
    return (f"${m['usd_per_1k']:.3f}/1k req, {m['llm_calls_per_request']:.2f} calls/req, {m['prompt_tokens_per_request']:.0f} prompt tok/req, "
            f"mean {m['mean_s']:.2f} s, p50 {m['p50_s']:.3f} s, p95 {m['p95_s']:.2f} s, hit {m['hit_rate']:.2f}, wrong hit {m['wrong_hit_rate']:.3f}, quality {m['quality']:.3f}")


# ---- the experiment ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--freeze-thresholds", action="store_true")
    a = ap.parse_args()
    env = Env(fast=a.fast)
    reqs, upd = traffic(env)
    card = {"mode": env.mode}

    # 1. data + traffic
    na = sum(q["kind"] == "answerable" for q in env.queries)
    print(f"== 1. Data: {len(env.queries)} questions over 80 SIMULATED discharge summaries ({na} answerable, {len(env.queries) - na} unanswerable); "
          f"{len(reqs)} SIMULATED requests ==")
    print(f"  retrieval = Day 49 full-router ({'MiniLM + BM25, RRF, cross-encoder rerank' if env.dense else 'LSA + BM25, RRF, lexical rerank (numpy)'}); "
          f"semantic cache embedder = {env.embedder.name}")
    fc = reqs.form.value_counts()
    print("  request forms: " + ", ".join(f"{f} {fc[f]}" for f in ["verbatim", "surface", "reworded", "near_miss"]) +
          f"; unique texts {reqs.text.nunique()}, unique intents {reqs.intent.nunique()}")
    top10 = reqs.qid.value_counts().head(10).sum() / len(reqs)
    print(f"  popularity (Zipf): the 10 most asked questions are {top10:.0%} of requests; notes {upd[1]} get an addendum at request {upd[0]}")
    for f in ["surface", "reworded", "near_miss"]:
        ex = reqs[reqs.form == f].iloc[3]
        print(f"  {f:9s} q{ex.qid}: {env.q_of[ex.qid]['query'][:52]!r} -> {ex.text[:60]!r}")
    print()
    card.update({"n_requests": len(reqs), "forms": fc.to_dict(), "unique_texts": int(reqs.text.nunique()),
                 "unique_intents": int(reqs.intent.nunique()), "top10_share": float(top10), "updated_notes": upd[1], "update_at": upd[0]})

    # 2. prices, latency model, prompt anatomy
    pre = prefix_tokens(env)
    q0 = env.queries[0]
    ctx0 = d50_context(env.chunks, env.retrieve(q0["query"])[0][:5])
    parts = {"system": G.est_tokens(G.SYSTEM), "rules + abstain + format": G.est_tokens(G.RULES + G.ABSTAIN + G.FORMAT),
             "context (5 chunks)": int(np.mean([G.est_tokens(G.context_block(d50_context(env.chunks, env.retrieve(q["query"])[0][:5]))) for q in env.queries])),
             "question": int(np.mean([G.est_tokens(q["query"]) for q in env.queries]))}
    jst = G.est_tokens(J.SYSTEM_J + J.RUBRIC + J.EXAMPLES + J.FORMAT_J)
    print("== 2. Price cards (list prices, USD per 1M tokens), ASSUMED latency, prompt anatomy ==")
    for k, m in S.MODELS.items():
        print(f"  {k:5s} {m.name:24s} in ${m.usd_in_per_m:.2f}  cached in ${m.usd_cached_in_per_m:.2f}  out ${m.usd_out_per_m:.2f}   "
              f"latency = {m.base_s:.2f} s + {m.prefill_ms_per_tok} ms/in tok + {m.decode_ms_per_tok:.0f} ms/out tok (x jitter, 3% slow tail)")
    print(f"  Batch API: {S.BATCH_DISCOUNT:.0%} off, results typically within 24 h. Tokens = characters / 4 (estimate).")
    print("  grounding prompt, average tokens: " + ", ".join(f"{k} {v}" for k, v in parts.items()))
    print(f"  shared prefix between two different requests: default layout {pre['default']} tokens, static parts first {pre['static_first']} tokens "
          f"(cacheable at the cached-input price if the provider caches a prefix this short; many need about 1,024 tokens, check yours)")
    print(f"  few-shot judge prompt: {jst} static tokens (system, rubric, 4 examples); default layout shares {pre['judge_default']}\n")
    card.update({"prompt_parts": parts, "prefix": pre, "judge_static_tokens": jst})

    # 3. baseline
    base_cfg = ServingConfig(name="baseline: big model, top 5 chunks, no cache")
    D0 = serve(env, reqs, base_cfg, pre, upd)
    m0 = metrics(base_cfg.name, D0)
    print("== 3. Baseline: every request -> big model, top 5 full chunks, no cache, one call at a time ==")
    print("  " + line(m0))
    print(f"  total for {len(reqs)} requests: {D0.calls.sum()} calls, {D0.pt.sum():,} prompt + {D0.ct.sum():,} completion tokens, ${D0.usd.sum():.3f}; "
          f"repairs (2nd call) {int((D0.calls > 1).sum())}\n")

    # 4. exact cache
    print("== 4. Exact cache: key = prompt version + scope + question ==")
    ex_rows = []
    for nm, kw in [("raw text key", dict(exact_cache=True)), ("normalized key", dict(exact_cache=True)),
                   ("normalized, no note versions", dict(exact_cache=True, versioned_keys=False))]:
        cfg = ServingConfig(name=nm, **kw)
        if nm == "raw text key":
            orig = S.normalize_q
            S.normalize_q = lambda q: q
            d = serve(env, reqs, cfg, pre, upd)
            S.normalize_q = orig
        else:
            d = serve(env, reqs, cfg, pre, upd)
        m = metrics(nm, d)
        by = d.groupby("form").apply(lambda x: (x.hit != "").mean(), include_groups=False)
        ex_rows.append({**m, **{f"hit_{k}": float(v) for k, v in by.items()}, "invalidated": int(d.invalidated.sum())})
        print(f"  {nm:30s} hit {m['hit_rate']:.3f} (verbatim {by['verbatim']:.2f}, surface {by['surface']:.2f}, reworded {by['reworded']:.2f}, "
              f"near miss {by['near_miss']:.2f}), ${m['usd_per_1k']:.3f}/1k, stale served {m['stale_hits']}, invalidated {int(d.invalidated.sum())}, "
              f"quality {m['quality']:.3f}")
    print("  normalizing case, spacing and punctuation is free; versioned keys turn stale answers into misses\n")
    card["exact"] = ex_rows

    # 5. semantic cache
    print(f"== 5. Semantic cache on top of the exact cache: threshold sweep on fold A (even qids), embedder = {env.embedder.name} ==")
    A, B = reqs[reqs.fold == "A"].reset_index(drop=True), reqs[reqs.fold == "B"].reset_index(drop=True)
    sweep = []
    for guard in (False, True):
        for th in THRESHOLDS:
            cfg = ServingConfig(name="sem", exact_cache=True, semantic_cache=True, sem_threshold=th, entity_guard=guard)
            d = serve(env, A, cfg, pre)
            sh = d.hit == "semantic"
            sweep.append({"guard": guard, "threshold": th, "sem_hit": float(sh.mean()), "wrong_hit": float(d.wrong_hit.mean()),
                          "wrong_near_miss": int((d.wrong_hit & (d.form == "near_miss")).sum()),
                          "reworded_hit": float((d[d.form == "reworded"].hit != "").mean()),
                          "guard_blocked": int((d.status == "guard_blocked").sum()), "quality": float(d.correct.dropna().mean())})
    SW = pd.DataFrame(sweep)
    print(SW.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    ok = SW[SW.guard & (SW.wrong_hit <= MAX_WRONG)]
    th_star = float(ok.sort_values(["sem_hit", "threshold"], ascending=[False, False]).iloc[0].threshold) if len(ok) else 0.98
    okn = SW[~SW.guard & (SW.wrong_hit <= MAX_WRONG)]
    th_ng = float(okn.sort_values(["sem_hit", "threshold"], ascending=[False, False]).iloc[0].threshold) if len(okn) else None
    sem_cfg = ServingConfig(name="sem", exact_cache=True, semantic_cache=True, sem_threshold=th_star)
    dB = serve(env, B, sem_cfg, pre)
    dBn = serve(env, B, sem_cfg.model_copy(update={"entity_guard": False}), pre)
    print(f"  chosen on fold A: guarded threshold {th_star} (most semantic hits with wrong hits <= {MAX_WRONG:.0%}); " +
          (f"without the guard the same rule picks {th_ng}" if th_ng else f"without the guard NO threshold keeps wrong hits <= {MAX_WRONG:.0%}"))
    print(f"  fold B check at {th_star}: semantic hit {(dB.hit == 'semantic').mean():.3f}, wrong hit {dB.wrong_hit.mean():.3f} with guard; "
          f"without guard: semantic hit {(dBn.hit == 'semantic').mean():.3f}, wrong hit {dBn.wrong_hit.mean():.3f}")
    # examples: near misses and their similarity to the cached original
    vq = {t: env.vec(t)[0] for t in set(reqs.text) | {q["query"] for q in env.queries}}
    nm = reqs[reqs.form == "near_miss"].drop_duplicates("intent").head(400)
    sims = [(float(vq[r.text] @ vq[env.q_of[r.qid]["query"]]), r.text, env.q_of[r.qid]["query"], r.near_miss) for r in nm.itertuples()]
    sims.sort(reverse=True)
    rw = reqs[reqs.form == "reworded"].drop_duplicates("text")
    rsims = np.array([float(vq[r.text] @ vq[env.q_of[r.qid]["query"]]) for r in rw.itertuples()])
    nsims = np.array([s[0] for s in sims])
    print(f"  cosine to the original question: reworded median {np.median(rsims):.3f} (10th pct {np.percentile(rsims, 10):.3f}); "
          f"near misses median {np.median(nsims):.3f} (90th pct {np.percentile(nsims, 90):.3f}): they overlap, so a threshold alone cannot separate them")
    def around(a, b):
        i = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        lo = max(0, i - 24)
        return ("..." if lo else "") + a[lo:i + 20], ("..." if lo else "") + b[lo:i + 24]
    for s, t, o, k in sims[:3]:
        x, y = around(o, t)
        print(f"    {s:.3f} [{k}] {x!r} vs {y!r}")
    print()
    card.update({"sem_sweep": sweep, "sem_threshold": th_star, "sem_threshold_unguarded": th_ng,
                 "sem_foldB": {"hit": float((dB.hit == "semantic").mean()), "wrong": float(dB.wrong_hit.mean()),
                               "hit_noguard": float((dBn.hit == "semantic").mean()), "wrong_noguard": float(dBn.wrong_hit.mean())},
                 "sims": {"reworded_median": float(np.median(rsims)), "reworded_p10": float(np.percentile(rsims, 10)),
                          "near_median": float(np.median(nsims)), "near_p90": float(np.percentile(nsims, 90)),
                          "reworded": rsims.round(4).tolist(), "near": nsims.round(4).tolist()},
                 "near_examples": [{"sim": s, "kind": k, "original": o, "near_miss": t} for s, t, o, k in sims[:3]]})

    # 6. token budgets
    print("== 6. Token budgets on the base questions (big model, no cache): context size and output cap ==")
    BL = base_log(env)
    bud = []
    for nm, kw in [("top 5 full chunks", {}), ("top 3 full chunks", {"context": "k3"})] + \
                  [(f"trim to {b} tokens", {"context": "trim", "budget_tokens": b}) for b in BUDGETS]:
        d = serve(env, BL, ServingConfig(name=nm, **kw), pre)
        bud.append({"context": nm, "budget": kw.get("budget_tokens", 0), "prompt_tokens": float(d.pt.mean()), "usd_per_1k": float(d.usd.mean() * 1000),
                    "p50_s": S.pct(d.latency_s, 50), "quality": float(d.correct.mean()),
                    "quality_A": float(d[d.fold == "A"].correct.mean()), "quality_answerable": float(d[d.kind == "answerable"].correct.mean())})
    BU = pd.DataFrame(bud)
    print(BU.drop(columns=["budget"]).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    k5A = BU.iloc[0].quality_A
    okb = BU[(BU.budget > 0) & (BU.quality_A >= k5A - 0.01)]
    b_star = int(okb.budget.min()) if len(okb) else None
    caps = []
    for c in CAPS:
        d = serve(env, BL, ServingConfig(name=f"cap {c}", max_output_tokens=c), pre)
        caps.append({"max_tokens": c, "repairs": int((d.calls > 1).sum()), "failed_closed_or_lost": float(1 - d.correct.mean()),
                     "usd_per_1k": float(d.usd.mean() * 1000), "quality": float(d.correct.mean()), "quality_A": float(d[d.fold == "A"].correct.mean()),
                     "ct": float(d.ct.mean())})
    CP = pd.DataFrame(caps)
    print(CP[["max_tokens", "repairs", "ct", "usd_per_1k", "quality"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    okc = CP[CP.quality_A >= CP.iloc[-1].quality_A - 1e-9]
    c_star = int(okc.max_tokens.min())
    print(f"  chosen on fold A: trim budget {b_star} tokens (smallest within 1 point of top 5 quality), output cap {c_star} "
          "(smallest that loses nothing). Too tight a cap cuts the JSON, costs a repair call and can fail closed.\n")
    card.update({"budgets": bud, "caps": caps, "budget": b_star, "cap": c_star})

    # 7. routing
    print("== 7. Model routing on the base questions (trimmed context, no cache) ==")
    rk = dict(context="trim" if b_star else "k5", budget_tokens=b_star, max_output_tokens=c_star)
    rts = []
    small_ok = {}
    for nm, kw in [("all big", {"route": "big"}), ("all small", {"route": "small"}), ("rule router (reads the question)", {"route": "rules"}),
                   ("cascade: small, escalate on signals", {"route": "cascade"}),
                   ("cascade, trust small abstain", {"route": "cascade", "accept_small_abstain": True}),
                   ("cascade + judge on small passes", {"route": "cascade_judge"})]:
        d = serve(env, BL, ServingConfig(name=nm, **rk, **kw), pre)
        if nm == "all small":
            small_ok = dict(zip(d.qid, d.correct))
        if nm == "all big":
            big_ok = dict(zip(d.qid, d.correct)); big_usd = dict(zip(d.qid, d.usd))
        rts.append((nm, kw, d))
    rows = []
    for nm, kw, d in rts:
        need = np.array([not small_ok[q] for q in d.qid])
        dec = d.escalated.values if kw["route"] != "big" else np.ones(len(d), bool)
        if kw["route"] == "small":
            dec = np.zeros(len(d), bool)
        tp, fp, fn = int((dec & need).sum()), int((dec & ~need).sum()), int((~dec & need).sum())
        rows.append({"strategy": nm, "quality": float(d.correct.mean()), "quality_A": float(d[d.fold == "A"].correct.mean()),
                     "usd_per_1k": float(d.usd.mean() * 1000), "p50_s": S.pct(d.latency_s, 50), "p95_s": S.pct(d.latency_s, 95),
                     "big_share": float((d.big_calls > 0).mean()), "judge_share": float(d.judged.mean()),
                     "route_acc": float((dec == need).mean()), "route_precision": tp / max(1, tp + fp), "route_recall": tp / max(1, tp + fn)})
    # oracle: a perfect router that knows when the small model would be wrong
    ds, db = rts[1][2], rts[0][2]
    orc = np.where([small_ok[q] for q in ds.qid], ds.usd.values, db.usd.values)
    oq = np.array([small_ok[q] or big_ok[q] for q in ds.qid])
    rows.append({"strategy": "oracle router (upper bound)", "quality": float(oq.mean()), "quality_A": float(oq[(ds.fold == "A").values].mean()),
                 "usd_per_1k": float(orc.mean() * 1000), "p50_s": np.nan, "p95_s": np.nan, "big_share": float(np.mean([not small_ok[q] for q in ds.qid])),
                 "judge_share": 0.0, "route_acc": 1.0, "route_precision": 1.0, "route_recall": 1.0})
    RT = pd.DataFrame(rows)
    print(RT.drop(columns=["quality_A"]).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    byq = pd.DataFrame({"qtype": ds.qtype, "kind": ds.kind, "small": ds.correct, "big": db.correct}).groupby(["kind", "qtype"])[["small", "big"]].mean()
    print("  correct rate by question type (small vs big): " + "; ".join(f"{k[1]} {v.small:.2f} vs {v.big:.2f}" for k, v in byq.iterrows()))
    bigA = RT.iloc[0].quality_A
    cand = RT[(RT.strategy != "oracle router (upper bound)") & (RT.quality_A >= bigA - 0.02)].sort_values("usd_per_1k")
    r_star = cand.iloc[0].strategy
    rkw = dict(rts[[x[0] for x in rts].index(r_star)][1])
    print(f"  chosen on fold A: {r_star!r} (cheapest within 2 points of all-big quality)\n")
    card.update({"routing": rows, "route": r_star, "by_qtype": {f"{k[0]}/{k[1]}": {"small": float(v.small), "big": float(v.big)} for k, v in byq.iterrows()}})

    # 8. batching
    print("== 8. Batching: concurrency for live traffic, packing and the Batch API for offline jobs ==")
    lat = [S.sim_latency_s(S.MODELS["big"], r.pt, r.ct, f"b{r.rid}") for r in rts[0][2].itertuples()]
    conc = []
    for w in (1, 4, 8, 16):
        wall = S.run_concurrent(lat, w)
        conc.append({"workers": w, "wall_s": wall, "req_per_s": len(lat) / wall})
    print("  " + "; ".join(f"{c['workers']} in flight: {c['wall_s']:.0f} s wall, {c['req_per_s']:.1f} req/s" for c in conc) +
          f"  ({len(lat)} big-model calls; simulated latencies, real thread pool; each request still takes its own latency)")
    texts = list(reqs.text.unique())
    t0 = time.perf_counter()
    for t in texts:
        env.embedder.encode([t])
    one = (time.perf_counter() - t0) * 1000 / len(texts)
    t0 = time.perf_counter()
    env.embedder.encode(texts)
    bat = (time.perf_counter() - t0) * 1000 / len(texts)
    print(f"  embeddings ({env.embedder.name}), measured: {one:.2f} ms per text one at a time vs {bat:.2f} ms per text in one batch of {len(texts)}")
    items = []
    for r in rts[0][2].itertuples():
        q = env.q_of[r.qid]
        ctx = S.trim_context(q["query"], d50_context(env.chunks, env.retrieve(q["query"])[0][:5]), b_star) if b_star else d50_context(env.chunks, env.retrieve(q["query"])[0][:5])
        o = env.generate("big", q["query"], ctx, c_star)
        if o["answer"].status == "answered":
            items.append((q["query"], ctx, o["answer"]))
    pk = []
    jc = S.MODELS["judge"]
    for k in (1, 5, 10, 20):
        groups = [items[i:i + k] for i in range(0, len(items), k)]
        pt = sum(S.packed_judge_tokens(g)[0] for g in groups) / len(items)
        ct = 45.0
        rt = jc.cost(pt, ct) * 1000
        pk.append({"items_per_call": k, "prompt_tokens_per_answer": pt, "usd_per_1k_realtime": rt, "usd_per_1k_batch_api": rt * (1 - S.BATCH_DISCOUNT)})
    PK = pd.DataFrame(pk)
    print("  judging answers offline (few-shot judge, big-model price, about 45 output tokens per verdict):")
    print(PK.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("  packing shares the rubric and examples; risk: one broken reply loses the whole pack, and items can leak into each other\n")
    card.update({"concurrency": conc, "embed_ms": {"one": one, "batch": bat, "n": len(texts)}, "packing": pk})

    # 9. ladder
    print("== 9. The habits ladder on the full SIMULATED traffic (each row adds one habit) ==")
    steps = [("0 baseline: big, top 5, no cache", {}),
             ("1 + exact cache (normalized, versioned)", dict(exact_cache=True)),
             (f"2 + semantic cache (guarded, {th_star})", dict(exact_cache=True, semantic_cache=True, sem_threshold=th_star)),
             (f"3 + token budget ({b_star} ctx, cap {c_star})", dict(exact_cache=True, semantic_cache=True, sem_threshold=th_star, **rk)),
             ("4 + routing: " + r_star.split(":")[0].split(" (")[0], dict(exact_cache=True, semantic_cache=True, sem_threshold=th_star, **rk, **rkw)),
             ("5 + static prefix first (prompt cache)", dict(exact_cache=True, semantic_cache=True, sem_threshold=th_star, **rk, **rkw, static_prefix_first=True))]
    lad, LD = [], {}
    for nm, kw in steps:
        cfg = ServingConfig(name=nm, **kw)
        d = serve(env, reqs, cfg, pre, upd)
        LD[nm] = d
        lad.append(metrics(nm, d))
        print(f"  {nm:44s} " + line(lad[-1]))
    ship = ServingConfig(name="ship", **steps[-1][1])
    risks = []
    for nm, kw in [("semantic cache WITHOUT the guard", dict(entity_guard=False)), ("cache keys WITHOUT note versions", dict(versioned_keys=False)),
                   (f"semantic threshold {th_star - 0.10:.2f}, no guard (loose)", dict(sem_threshold=round(th_star - 0.10, 2), entity_guard=False))]:
        d = serve(env, reqs, ship.model_copy(update=kw), pre, upd)
        risks.append({"variant": nm, **metrics(nm, d)})
        print(f"  risk check: {nm:38s} wrong hit {risks[-1]['wrong_hit_rate']:.3f}, stale served {risks[-1]['stale_hits']}, quality {risks[-1]['quality']:.3f}, "
              f"${risks[-1]['usd_per_1k']:.3f}/1k")
    m5 = lad[-1]
    print(f"  baseline -> ship: cost {m0['usd_per_1k']:.3f} -> {m5['usd_per_1k']:.3f} USD per 1k requests ({1 - m5['usd_per_1k'] / m0['usd_per_1k']:.0%} less), "
          f"mean {m0['mean_s']:.2f} -> {m5['mean_s']:.2f} s, p50 {m0['p50_s']:.2f} -> {m5['p50_s']:.3f} s, p95 {m0['p95_s']:.2f} -> {m5['p95_s']:.2f} s, quality {m0['quality']:.3f} -> {m5['quality']:.3f}\n")
    card.update({"ladder": lad, "risks": risks, "ship": json.loads(ship.model_dump_json())})

    # 10. by form
    dS = LD[steps[-1][0]]
    print("== 10. Ship config by request form ==")
    bf = dS.groupby("form").agg(n=("rid", "size"), hit=("hit", lambda x: (x != "").mean()), wrong_hit=("wrong_hit", "mean"),
                                usd_per_1k=("usd", lambda x: x.mean() * 1000), p50_s=("latency_s", lambda x: S.pct(x, 50)),
                                quality=("correct", "mean")).reset_index()
    print(bf.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    hl = dS[dS.hit != ""].latency_s
    print(f"  a cache hit answers in {hl.median() * 1000:.2f} ms median (measured: lookup + embedding); a miss takes {dS[dS.hit == ''].latency_s.median():.2f} s median (simulated LLM)\n")
    card["by_form"] = bf.to_dict("records")
    card["hit_ms"] = float(hl.median() * 1000)

    # 11. Snowflake estimate, card, thresholds
    def credits(d):
        return float(d.pt_small.sum() / 1e6 * S.SF_CREDITS["small"][1] + d.pt_big.sum() / 1e6 * S.SF_CREDITS["big"][1])
    c0, c5 = credits(D0), credits(dS)
    print("== 11. Snowflake estimate (NOT run), card and regression floors ==")
    print(f"  same token counts on AI_COMPLETE (llama3.1-8b small 0.132, llama3.3-70b big 0.432 AI credits per 1M tokens): baseline "
          f"{c0:.3f} AI credits, ship {c5:.3f} AI credits for {len(reqs)} requests, plus X-Small warehouse time (AUTO_SUSPEND = 60)")
    card["sf_credits"] = {"baseline": c0, "ship": c5}
    tm = CostThresholds(config=env.mode, max_usd_per_1k=round(m5["usd_per_1k"] * 1.10, 4), min_quality=round(m5["quality"] - 0.03, 3),
                        max_wrong_hit_rate=round(m5["wrong_hit_rate"] + 0.005, 3), min_hit_rate=round(m5["hit_rate"] - 0.03, 3),
                        max_p95_s=round(m5["p95_s"] * 1.15, 2), max_stale_hits=m5["stale_hits"], serving=ship)
    try:
        TH = json.load(open("cost_thresholds.json"))
    except FileNotFoundError:
        TH = {"frozen": None, "thresholds": []}
    if a.freeze_thresholds:
        TH["thresholds"] = [t for t in TH["thresholds"] if t["config"] != env.mode] + [json.loads(tm.model_dump_json())]
        TH["frozen"] = str(date.today())
        json.dump(TH, open("cost_thresholds.json", "w"), indent=1)
    ths = [CostThresholds.model_validate(t) for t in TH["thresholds"]]
    cc = CostCard(date=str(date.today()), data="SIMULATED discharge summaries and SIMULATED request log; not real patients",
                  llm="deterministic MOCK small and big models (no real LLM call); latency is an assumed model",
                  prices_checked="xAI list prices, docs.grok.com/developers/pricing, Dec 7, 2026",
                  models=list(S.MODELS.values()), ship=ship, ladder=[CostMetrics(**m) for m in lad], thresholds=ths,
                  caveats=["mock models: quality gaps between small and big are planted",
                           "latency is simulated from an assumed formula; cache, embedding, retrieval and checks are measured",
                           "tokens are estimated as characters / 4",
                           "prompt-cache savings assume every repeated prefix is cached; providers may need a minimum prefix length"])
    if env.mode == "ship-minilm" or a.fast:
        json.dump(json.loads(cc.model_dump_json()), open("cost_card.json" if not a.fast else "cost_card_fast.json", "w"), indent=1)
        json.dump(card, open("eval_card.json" if not a.fast else "eval_card_fast.json", "w"), indent=1, default=float)
    print("  cost_card.json validated and written" if not a.fast else "  cost_card_fast.json validated and written")
    for t in ths:
        print(f"  floors {t.config}: usd/1k <= {t.max_usd_per_1k}, quality >= {t.min_quality}, wrong hit <= {t.max_wrong_hit_rate}, "
              f"hit >= {t.min_hit_rate}, p95 <= {t.max_p95_s} s, stale served <= {t.max_stale_hits}")
    if a.freeze_thresholds:
        print(f"  cost_thresholds.json: {env.mode} frozen from this run")
    reqs.to_csv("day52_traffic.csv", index=False)
    dS.to_csv("results_ship.csv", index=False)
    D0.to_csv("results_baseline.csv", index=False)
    print("  written: day52_traffic.csv, results_ship.csv, results_baseline.csv")


if __name__ == "__main__":
    main()
