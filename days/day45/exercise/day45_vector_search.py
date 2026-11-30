# Day 45: vector search on SIMULATED clinical notes: store vectors in a table, then search them fast.
#   python day45_vector_search.py                 full run: 40 real snippets + 40,000 synthetic vectors
#   python day45_vector_search.py --n 10000       smaller synthetic set (faster)
#   python day45_vector_search.py --no-faiss      numpy only (skip the FAISS comparison)
# Embeds the 40 Day 44 snippets with all-MiniLM-L6-v2 if sentence-transformers is installed, else TF-IDF.
# Writes vector_card.json (summary numbers), results_latency.csv, note_store/ and notes.duckdb.
import os
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(v, "1")   # one CPU thread for every method, so the timings compare fairly
import argparse, csv, json, shutil, time
import numpy as np
import pandas as pd
import embedders as E
from similarity import precision_at_k
from vector_store import IVFIndex, VectorStore, l2n, recall_vs_exact, topk_from_scores

try:
    import faiss
    faiss.omp_set_num_threads(1)
except ImportError:
    faiss = None

UNITS = ["Cardiology 4W", "Pulmonary 5E", "Medicine 6N", "Ortho 3S", "ICU", "Med-Surg 7W"]
HOME_UNIT = {"heart_failure": 0, "afib": 0, "copd": 1, "pneumonia": 1, "diabetes": 2, "hip_replacement": 3,
             "sepsis_uti": 4, "cellulitis": 5}
SNOW_CREDITS_PER_M = 0.03   # AI_EMBED snowflake-arctic-embed-m-v1.5, AI Credits per 1M tokens (Nov 2026 table)
K = 10


def sim_meta(topics, rng):
    """Simulated metadata: a note date in 2025-01-01..2026-11-30 and a hospital unit (60% the topic's home unit)."""
    days = rng.integers(0, (pd.Timestamp("2026-11-30") - pd.Timestamp("2025-01-01")).days + 1, len(topics))
    dates = (pd.Timestamp("2025-01-01") + pd.to_timedelta(days, unit="D")).date
    home = np.array([HOME_UNIT[t] for t in topics])
    unit = np.where(rng.random(len(topics)) < 0.6, home, rng.integers(0, len(UNITS), len(topics)))
    return pd.DataFrame({"topic": topics, "note_date": pd.to_datetime(dates), "unit": [UNITS[u] for u in unit]})


def synth(B, n, rng, sub_per_base=25, spread=(1.5, 1.2)):
    """n synthetic vectors near the real note vectors B: base note -> sub-center -> point, with Gaussian noise.
    Returns (vectors, base index of each row). The structure is made up; only the shapes are realistic.
    The noise is set high on purpose so neighbors overlap across topics and the ANN trade-offs are visible."""
    d = B.shape[1]
    subs = l2n(np.repeat(B, sub_per_base, 0) + spread[0] * rng.standard_normal((len(B) * sub_per_base, d)) / np.sqrt(d))
    pick = rng.integers(0, len(subs), n)
    X = l2n(subs[pick] + spread[1] * rng.standard_normal((n, d)) / np.sqrt(d))
    return X, pick // sub_per_base


def one_by_one(search, Q):
    """Latency the way a search box sees it: one query at a time. Returns (stacked ids, seconds per query)."""
    t0 = time.perf_counter()
    I = np.vstack([search(Q[i:i + 1]) for i in range(len(Q))])
    return I, (time.perf_counter() - t0) / len(Q)


def n_partitions(n):
    return max(4, min(int(round(np.sqrt(n))), n // 39))   # about sqrt(N); FAISS wants 39+ training points each


def exact(Q, X, k=K):
    return topk_from_scores(Q @ X.T, k)[0]


def faiss_indexes(X, nlist, nprobe=8, M=32, ef=64):
    d, out = X.shape[1], {}
    t0 = time.perf_counter(); flat = faiss.IndexFlatIP(d); flat.add(X); out["faiss Flat (exact)"] = (flat, time.perf_counter() - t0)
    t0 = time.perf_counter()
    ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(d), d, nlist, faiss.METRIC_INNER_PRODUCT)
    ivf.train(X); ivf.add(X); ivf.nprobe = nprobe
    out["faiss IVF"] = (ivf, time.perf_counter() - t0)
    t0 = time.perf_counter()
    hn = faiss.IndexHNSWFlat(d, M, faiss.METRIC_INNER_PRODUCT); hn.hnsw.efConstruction = 80; hn.add(X); hn.hnsw.efSearch = ef
    out["faiss HNSW"] = (hn, time.perf_counter() - t0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40000)
    ap.add_argument("--embedder", default="auto", choices=["auto", "st", "tfidf"])
    ap.add_argument("--no-faiss", action="store_true")
    a = ap.parse_args()
    use_faiss = faiss is not None and not a.no_faiss
    card = {"n": a.n, "k": K, "faiss": faiss.__version__ if use_faiss else None}

    # ---- 1. A vector table for the 40 real (simulated) notes -------------------------------------------
    notes = list(csv.DictReader(open("clinical_snippets.csv")))
    qs = list(csv.DictReader(open("similarity_queries.csv")))
    texts = [n["note_text"] for n in notes]
    name = a.embedder
    if name == "auto":
        try:
            import sentence_transformers  # noqa: F401
            name = "st"
        except ImportError:
            name = "tfidf"
    emb = E.make(name, texts)
    D, Q8 = l2n(emb.embed(texts)), l2n(emb.embed([q["query_text"] for q in qs]))
    dim = D.shape[1]
    rng = np.random.default_rng(45)
    meta = sim_meta([n["topic"] for n in notes], rng)
    meta["note_text"] = texts
    ids = [int(n["note_id"]) for n in notes]
    store = VectorStore(dim).add(ids, D, meta)
    print(f"== 1. Vector table: {len(store)} notes x {dim} dims ({name}), float32, with metadata columns ==")
    print("  " + store.meta.drop(columns="note_text").head(3).to_string(index=False).replace("\n", "\n  "))
    p5 = np.mean([precision_at_k(list(store.search(Q8[i], 5)["id"]), {int(x) for x in q["relevant_note_ids"].split()}, 5)
                  for i, q in enumerate(qs)])
    print(f"  P@5 on the 8 labeled queries, searched through the store: {p5:.2f} (same vectors as Day 44)")
    card["real"] = {"embedder": name, "dim": dim, "p@5": round(float(p5), 3)}

    import duckdb
    if os.path.exists("notes.duckdb"):
        os.remove("notes.duckdb")
    con = duckdb.connect("notes.duckdb")
    df = store.meta.rename(columns={"id": "note_id"}).copy()
    df["emb"] = list(store.vectors)
    con.execute(f"CREATE TABLE note_vecs (note_id INTEGER, topic VARCHAR, note_date DATE, unit VARCHAR, "
                f"note_text VARCHAR, emb FLOAT[{dim}])")
    con.execute(f"INSERT INTO note_vecs SELECT note_id, topic, note_date::DATE, unit, note_text, emb::FLOAT[{dim}] FROM df")
    sql = (f"SELECT note_id, topic, unit, round(array_cosine_similarity(emb, $q::FLOAT[{dim}]), 3) AS cos "
           "FROM note_vecs {where} ORDER BY cos DESC LIMIT 5")
    top_sql = con.execute(sql.format(where=""), {"q": Q8[0].tolist()}).fetchall()
    top_np = list(store.search(Q8[0], 5)["id"])
    same = [r[0] for r in top_sql] == top_np
    print(f"\n  DuckDB table note_vecs (emb FLOAT[{dim}]), query 1 top 5 by SQL: {[r[0] for r in top_sql]}")
    print(f"  numpy store top 5: {top_np}  -> same: {same}")
    filt = con.execute(sql.format(where="WHERE unit = 'Cardiology 4W'"), {"q": Q8[0].tolist()}).fetchall()
    print(f"  With WHERE unit = 'Cardiology 4W' (a pre-filter): {[(r[0], r[1]) for r in filt]}")
    con.close()
    card["duckdb_same_top5"] = bool(same)

    # ---- 2. Scale up: synthetic vectors around the real ones --------------------------------------------
    t0 = time.perf_counter()
    X, base = synth(D, a.n, rng)
    Qs, qbase = synth(D, 200, np.random.default_rng(4545))   # 200 held-out query vectors
    mb = X.nbytes / 1e6
    print(f"\n== 2. {a.n:,} synthetic vectors near the 40 note vectors ({time.perf_counter() - t0:.1f} s), "
          f"{mb:.0f} MB as float32; 200 query vectors ==")
    I_true = exact(Qs, X)
    same_topic = np.mean([np.mean(np.array([notes[b]["topic"] for b in base[I_true[i]]]) == notes[qbase[i]]["topic"])
                          for i in range(len(Qs))])
    print(f"  Exact top {K}: {same_topic:.2f} of neighbors share the query's topic (sanity check of the synthetic set)")

    # ---- 3. Exact vs approximate at full size -----------------------------------------------------------
    nlist = n_partitions(a.n)   # common starting point: about sqrt(N) partitions
    print(f"\n== 3. Exact vs approximate search, N = {a.n:,}, top {K}, 200 queries one at a time, 1 CPU thread ==")
    print(f"  {'method':24s} {'build s':>8s} {'ms/query':>9s} {'recall@10':>10s}")
    rows = []
    _, t = one_by_one(lambda q: exact(q, X), Qs)
    rows.append(("numpy brute force", 0.0, t, 1.0))
    t0 = time.perf_counter(); ivf = IVFIndex(nlist, 8).train(X).add(X); tb = time.perf_counter() - t0
    Ii, t = one_by_one(lambda q: ivf.search(q, K)[1], Qs)
    rows.append(("numpy IVF (nprobe 8)", tb, t, recall_vs_exact(Ii, I_true)))
    fx = {}
    if use_faiss:
        fx = faiss_indexes(X, nlist)
        for nm, (ix, tb) in fx.items():
            If, t = one_by_one(lambda q: ix.search(q, K)[1], Qs)
            rows.append((nm + (" (nprobe 8)" if "IVF" in nm else " (M 32, ef 64)" if "HNSW" in nm else ""), tb, t,
                         recall_vs_exact(If, I_true)))
    for nm, tb, t, r in rows:
        print(f"  {nm:24s} {tb:8.2f} {1000 * t:9.3f} {r:10.3f}")
    card["full"] = [{"method": nm, "build_s": round(tb, 2), "ms_per_query": round(1000 * t, 4),
                     "recall@10": round(r, 3)} for nm, tb, t, r in rows]
    card["nlist"] = nlist

    # ---- 4. The knob: nprobe ----------------------------------------------------------------------------
    print(f"\n== 4. IVF trade-off: nprobe (partitions scanned of {nlist}) vs recall@10 and speed ==")
    sweep = []
    for p in [1, 2, 4, 8, 16, 32]:
        Ii, t = one_by_one(lambda q: ivf.search(q, K, nprobe=p)[1], Qs)
        row = {"nprobe": p, "numpy_recall": round(recall_vs_exact(Ii, I_true), 3), "numpy_ms": round(1000 * t, 3),
               "share_scanned": round(float(np.mean([ivf.list_sizes()[np.argsort(-(Qs[i] @ ivf.centroids.T))[:p]].sum()
                                                   for i in range(len(Qs))])) / a.n, 4)}
        if use_faiss:
            fi = fx["faiss IVF"][0]; fi.nprobe = p
            If, t = one_by_one(lambda q: fi.search(q, K)[1], Qs)
            row |= {"faiss_recall": round(recall_vs_exact(If, I_true), 3), "faiss_ms": round(1000 * t, 4)}
        sweep.append(row)
        print("  " + "  ".join(f"{k} {v}" for k, v in row.items()))
    if use_faiss:
        fx["faiss IVF"][0].nprobe = 8
    card["nprobe_sweep"] = sweep

    # ---- 5. Latency vs N -------------------------------------------------------------------------------
    print("\n== 5. Latency vs N (ms per query, one query at a time; ANN recall@10 vs exact) ==")
    lat = []
    for n in [1000, 5000, 10000, 20000, 40000]:
        if n > a.n:
            break
        Xn = X[:n]; It = exact(Qs, Xn)
        _, t = one_by_one(lambda q: exact(q, Xn), Qs)
        row = {"n": n, "numpy_brute_ms": round(1000 * t, 4)}
        nl = n_partitions(n)
        ivn = IVFIndex(nl, 8).train(Xn).add(Xn)
        Ii, t = one_by_one(lambda q: ivn.search(q, K)[1], Qs)
        row |= {"nlist": nl, "numpy_ivf_ms": round(1000 * t, 4), "numpy_ivf_recall": round(recall_vs_exact(Ii, It), 3)}
        if use_faiss:
            fxn = faiss_indexes(Xn, nl)
            for key, (ix, _) in [("faiss_flat", fxn["faiss Flat (exact)"]), ("faiss_ivf", fxn["faiss IVF"]), ("faiss_hnsw", fxn["faiss HNSW"])]:
                If, t = one_by_one(lambda q: ix.search(q, K)[1], Qs)
                row |= {f"{key}_ms": round(1000 * t, 4)}
                if key != "faiss_flat":
                    row[f"{key}_recall"] = round(recall_vs_exact(If, It), 3)
        lat.append(row)
        print("  " + "  ".join(f"{k} {v}" for k, v in row.items()))
    pd.DataFrame(lat).to_csv("results_latency.csv", index=False)
    card["latency_vs_n"] = lat

    # ---- 6. Metadata filtering: pre vs post ------------------------------------------------------------
    big = VectorStore(dim).add(np.arange(1, a.n + 1), X, sim_meta([notes[b]["topic"] for b in base], rng))
    where = lambda m: (m["unit"] == "ICU") & (m["note_date"] >= "2026-09-01")
    sel = float(np.mean(where(big.meta)))
    print(f"\n== 6. Metadata filter: unit = 'ICU' AND note_date >= 2026-09-01 ({sel:.1%} of rows match), top {K}, 200 queries ==")
    filt = []
    for label, kw in [("pre-filter (filter, then rank)", {"mode": "pre"}),
                      ("post-filter, top 10 then filter", {"mode": "post", "oversample": 1}),
                      ("post-filter, top 100 then filter", {"mode": "post", "oversample": 10}),
                      ("post-filter, top 500 then filter", {"mode": "post", "oversample": 50})]:
        got, rec, t0 = [], [], time.perf_counter()
        for i in range(len(Qs)):
            r = big.search(Qs[i], K, where=where, **kw)
            truth = set(big.search(Qs[i], K, where=where, mode="pre")["id"]) if label.startswith("post") else set(r["id"])
            got.append(len(r)); rec.append(len(set(r["id"]) & truth) / K)
        t = time.perf_counter() - t0
        filt.append({"method": label, "avg_returned": round(float(np.mean(got)), 2), "recall@10": round(float(np.mean(rec)), 3),
                     "share_with_10": round(float(np.mean(np.array(got) == K)), 3)})
        print(f"  {label:34s} avg results {np.mean(got):5.2f} of {K}; recall@10 vs filtered truth {np.mean(rec):.3f}; "
              f"queries with all 10: {np.mean(np.array(got) == K):.0%}")
    card["filter"] = {"selectivity": round(sel, 4), "rows": filt}

    # ---- 7. Persistence and incremental adds -----------------------------------------------------------
    print("\n== 7. Save, reload, and add new notes later ==")
    shutil.rmtree("note_store", ignore_errors=True)
    t0 = time.perf_counter(); big.save("note_store"); ts = time.perf_counter() - t0
    t0 = time.perf_counter(); back = VectorStore.load("note_store"); tl = time.perf_counter() - t0
    ok = all(list(back.search(Qs[i], K)["id"]) == list(big.search(Qs[i], K)["id"]) for i in range(20))
    size = sum(os.path.getsize(os.path.join("note_store", f)) for f in os.listdir("note_store")) / 1e6
    ivf.save("note_store/ivf.npz"); ivf2 = IVFIndex.load("note_store/ivf.npz")
    ok_ivf = np.array_equal(ivf2.search(Qs, K)[1], ivf.search(Qs, K)[1])
    msg = f"  store: vectors.npy + meta.parquet = {size:.1f} MB, save {ts:.2f} s, load {tl:.2f} s, same results after reload: {ok}; " \
          f"numpy IVF saved/reloaded same results: {ok_ivf}"
    card["persist"] = {"mb": round(size, 1), "save_s": round(ts, 2), "load_s": round(tl, 2), "same": bool(ok and ok_ivf)}
    if use_faiss:
        faiss.write_index(fx["faiss IVF"][0], "note_store/notes_ivf.faiss")
        fi2 = faiss.read_index("note_store/notes_ivf.faiss"); fi2.nprobe = 8
        okf = np.array_equal(fi2.search(Qs, K)[1], fx["faiss IVF"][0].search(Qs, K)[1])
        msg += f"; FAISS IVF write_index/read_index same results: {okf}"
        card["persist"]["faiss_same"] = bool(okf)
    print(msg)

    # incremental: train on 7 topics, then add a topic the index has never seen (cellulitis, notes 36-40)
    new_topic = np.array([notes[b]["topic"] == "cellulitis" for b in base])
    old, new = X[~new_topic], X[new_topic]
    qnew = np.array([notes[b]["topic"] == "cellulitis" for b in qbase])
    inc = {}
    for label, build in [("added later, centroids NOT retrained", lambda: IVFIndex(nlist, 8).train(old).add(old).add(new)),
                         ("rebuilt (retrained on all rows)", lambda: IVFIndex(nlist, 8).train(np.vstack([old, new])).add(np.vstack([old, new])))]:
        ix = build()
        Xall = np.vstack([old, new]); It = exact(Qs, Xall)
        Ii, t = one_by_one(lambda q: ix.search(q, K)[1], Qs)
        r_new = recall_vs_exact(Ii[qnew], It[qnew]); r_old = recall_vs_exact(Ii[~qnew], It[~qnew])
        sizes = ix.list_sizes()
        inc[label] = {"recall_new_topic": round(r_new, 3), "recall_old_topics": round(r_old, 3),
                      "largest_list": int(sizes.max()), "median_list": int(np.median(sizes)), "ms_per_query": round(1000 * t, 3)}
        print(f"  {label:38s} recall@10 new topic {r_new:.3f}, old topics {r_old:.3f}; partition sizes median "
              f"{int(np.median(sizes))}, largest {int(sizes.max())}; {1000 * t:.2f} ms/query")
    print(f"  ({int(new_topic.sum()):,} cellulitis vectors were added after training on {int((~new_topic).sum()):,}; "
          f"{int(qnew.sum())} of the 200 queries are cellulitis)")
    card["incremental"] = inc

    # ---- 8. What the same table would cost in Snowflake (estimate) --------------------------------------
    tok = round(sum(len(t) for t in texts) / 4 / len(texts))
    tot = tok * a.n
    print(f"\n== 8. Snowflake estimate (not run here) ==\n  {a.n:,} notes x about {tok} tokens = {tot:,} tokens; AI_EMBED "
          f"arctic-embed-m-v1.5 at {SNOW_CREDITS_PER_M} credits/1M = {tot / 1e6 * SNOW_CREDITS_PER_M:.3f} credits, "
          f"plus X-Small warehouse time (1 credit/hour, billed per second, 60 s minimum per resume)")
    card["snowflake"] = {"tokens_per_note": tok, "tokens": tot, "credits": round(tot / 1e6 * SNOW_CREDITS_PER_M, 4)}
    json.dump(card, open("vector_card.json", "w"), indent=1)
    print("\nwrote vector_card.json, results_latency.csv, note_store/, notes.duckdb")


if __name__ == "__main__":
    main()
