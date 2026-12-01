# Day 46: chunking choices for long (SIMULATED) discharge summaries, evaluated with recall@k and MRR.
#   python day46_chunking.py                       # every embedder that is installed (tfidf, hash, MiniLM if present)
#   python day46_chunking.py --embedders tfidf     # numpy only, a few seconds
# Sections: 1 data and model windows, 2 chunk stats, 3 chunk metadata, 4 strategy x embedder eval,
#           5 chunk size sweep, 6 section filter, 7 Snowflake Cortex cost estimate (SQL is in snowflake_chunking_note.md, not run here)
import argparse, json, time
import numpy as np
import pandas as pd
import embedders as E
from chunking import chunk_note, est_tokens
from notes_gen import generate
from retrieval_eval import first_hit_ranks, scores

STRATS = [  # (name, strategy, kwargs)
    ("whole note", "whole", {}),
    ("fixed 500", "fixed", {"size": 500}),
    ("fixed 500 + 100 overlap", "fixed", {"size": 500, "overlap": 100}),
    ("sentences <= 500", "sentence", {"max_chars": 500}),
    ("paragraphs", "paragraph", {"max_chars": 1000}),
    ("recursive 500/100", "recursive", {"size": 500, "overlap": 100}),
    ("section-aware <= 800", "section", {"max_chars": 800}),
    ("section-aware + [header]", "section", {"max_chars": 800, "header_prefix": True}),
]
CREDITS_PER_M = 0.03  # AI credits per 1M input tokens, snowflake-arctic-embed-m-v1.5 (consumption table, Nov 2026; check before running)


def chunk_all(notes, strategy, kw):
    out = []
    for r in notes.itertuples():
        out += chunk_note(r.note_id, r.text, strategy, **dict(kw))
    return out


class Cached:
    """Embed each distinct text once (the MiniLM model is the slow part)."""
    def __init__(self, emb):
        self.emb, self.cache, self.name = emb, {}, emb.name

    def embed(self, texts):
        new = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if new:
            for t, v in zip(new, self.emb.embed(new)):
                self.cache[t] = v
        return np.array([self.cache[t] for t in texts])


def run_eval(name, chunks, queries, emb, where=None):
    texts = [c["embed_text"] for c in chunks]
    if name == "tfidf":
        m = E.TfidfEmbedder().fit(texts)  # TF-IDF vocabulary and idf come from this strategy's chunks
        C, Q = m.embed(texts), m.embed([q["query"] for q in queries])
    else:
        C, Q = emb.embed(texts), emb.embed([q["query"] for q in queries])
    ranks = first_hit_ranks(Q @ C.T, chunks, queries, 10, where)
    note_hit = []  # looser check: any chunk from the right note in the top 5
    S = Q @ C.T
    for i, q in enumerate(queries):
        top = np.argsort(-S[i], kind="stable")[:5]
        note_hit.append(any(chunks[t]["note_id"] == q["note_id"] for t in top))
    return ranks, float(np.mean(note_hit))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedders", default="auto", help="comma list of tfidf,hash,st (auto = all installed)")
    a = ap.parse_args()
    notes, qdf = generate()
    queries = qdf.to_dict("records")
    names = ["tfidf", "hash", "st"] if a.embedders == "auto" else a.embedders.split(",")
    embs = {}
    for n in names:
        try:
            embs[n] = Cached(E.make(n, []) if n != "tfidf" else E.TfidfEmbedder())
        except Exception as e:  # sentence-transformers not installed: skip the local model, keep going
            print(f"(skipping {n}: {type(e).__name__}: {str(e)[:80]})")
    best = "st" if "st" in embs else ("tfidf" if "tfidf" in embs else list(embs)[0])
    card = {"embedders": list(embs), "best_embedder": best}

    # 1. data and how much of a note each model can see
    L = notes.text.str.len()
    print(f"== 1. Data: {len(notes)} SIMULATED discharge summaries, {len(queries)} labeled queries ==")
    print(f"  characters per note: mean {L.mean():.0f}, min {L.min()}, max {L.max()}; about {L.mean() / 4:.0f} tokens per note (4 chars per token)")
    tok = None
    if "st" in embs:
        tok = embs["st"].emb.m.tokenizer
        ntok = [len(tok(t)["input_ids"]) for t in notes.text]
        print(f"  MiniLM tokenizer: {np.mean(ntok):.0f} tokens per note on average; the model reads only the first {embs['st'].emb.m.max_seq_length}")
    pos = []
    for q in queries:
        t = notes.set_index("note_id").text[q["note_id"]]
        p = t.find(q["key"])
        pos.append(len(tok(t[:p])["input_ids"]) if tok else est_tokens(t[:p]))
    pos = np.array(pos)
    card["data"] = {"notes": len(notes), "queries": len(queries), "chars_mean": float(L.mean()), "tokens_mean_est": float(L.mean() / 4),
                    "minilm_tokens_mean": float(np.mean(ntok)) if tok else None,
                    "facts_past_256": float(np.mean(pos > 256)), "facts_past_512": float(np.mean(pos > 512)),
                    "token_counter": "MiniLM tokenizer" if tok else "chars/4 estimate"}
    print(f"  facts that start after token 256 (MiniLM window): {np.mean(pos > 256):.0%}; after token 512 "
          f"(arctic-embed-m window): {np.mean(pos > 512):.0%}  [{card['data']['token_counter']}]")
    print("  -> embedding a whole note silently drops everything past the window. That is the first reason to chunk.")
    print(f"  (one query = {1 / len(queries):.3f} of recall here, so differences under about 0.07 are within noise)\n")
    late = pos > (256 if tok else 256)

    # 2. chunk stats
    print("== 2. Chunking strategies: how many chunks, how big, how many facts cut in half ==")
    CH, rows = {}, []
    for sname, st, kw in STRATS:
        ch = chunk_all(notes, st, kw)
        CH[sname] = ch
        split = np.mean([not any(c["note_id"] == q["note_id"] and q["key"] in c["text"] for c in ch) for q in queries])
        n = np.array([c["n_chars"] for c in ch])
        rows.append({"strategy": sname, "chunks": len(ch), "avg_chars": n.mean(), "max_chars": int(n.max()),
                     "avg_tokens": n.mean() / 4, "facts_split": split,
                     "embed_tokens": sum(est_tokens(c["embed_text"]) for c in ch)})
    st_df = pd.DataFrame(rows)
    print(st_df.to_string(index=False, formatters={"avg_chars": "{:.0f}".format, "avg_tokens": "{:.0f}".format,
                                                   "facts_split": "{:.0%}".format}))
    card["chunk_stats"] = rows
    print()

    # 3. metadata
    print("== 3. Metadata per chunk (section-aware, note 1, first 8 chunks) ==")
    md = pd.DataFrame(CH["section-aware + [header]"])
    md1 = md[md.note_id == 1].head(8)
    print(md1[["note_id", "chunk_no", "section", "start", "end", "position", "est_tokens"]].to_string(index=False))
    print("  embed_text of chunk 4:", repr(md1.iloc[4]["embed_text"][:90]) + " ...")
    card["metadata_example"] = md1[["note_id", "chunk_no", "section", "start", "end", "position", "est_tokens"]].to_dict("records")
    print()

    # 4. strategy x embedder
    print(f"== 4. Retrieval quality on {len(queries)} labeled queries (relevant = right note AND whole key phrase in the chunk) ==")
    ev = []
    for en, emb in embs.items():
        t0 = time.perf_counter()
        for sname, _, _ in STRATS:
            ranks, nh = run_eval(en, CH[sname], queries, emb)
            ev.append({"embedder": en, "strategy": sname, **scores(ranks), "note_recall@5": nh})
        print(f"  ({en}: {time.perf_counter() - t0:.1f} s for all strategies)")
    ev_df = pd.DataFrame(ev)
    for en in embs:
        print(f"\n  embedder = {en}")
        print(ev_df[ev_df.embedder == en].drop(columns="embedder").to_string(index=False, float_format="{:.2f}".format))
    card["eval"] = ev
    # does the model's window matter? split queries by where the fact sits in the note
    win = []
    for sname in ["whole note", "section-aware <= 800"]:
        for en in [e for e in ["st", "tfidf"] if e in embs]:
            ranks, _ = run_eval(en, CH[sname], queries, embs[en])
            win.append({"embedder": en, "strategy": sname, "early_recall@5": float(np.mean((ranks[~late] > 0) & (ranks[~late] <= 5))),
                        "late_recall@5": float(np.mean((ranks[late] > 0) & (ranks[late] <= 5)))})
    print(f"\n  Facts in the first 256 tokens ({(~late).sum()} queries) vs later in the note ({late.sum()} queries), recall@5:")
    print(pd.DataFrame(win).to_string(index=False, float_format="{:.2f}".format))
    card["window_split"] = win
    card["late_n"], card["early_n"] = int(late.sum()), int((~late).sum())
    ev_df.to_csv("results_eval.csv", index=False)
    print()

    # 5. chunk size sweep
    print(f"== 5. Chunk size sweep ({best}): small chunks are precise but lose context; big chunks dilute the match ==")
    sw = []
    for size in [150, 250, 400, 600, 900, 1400, 2200]:
        for lab, st, kw in [("fixed + 20% overlap", "fixed", {"size": size, "overlap": size // 5}),
                            ("sentences", "sentence", {"max_chars": size})]:
            ch = chunk_all(notes, st, kw)
            ranks, _ = run_eval(best, ch, queries, embs[best])
            split = np.mean([not any(c["note_id"] == q["note_id"] and q["key"] in c["text"] for c in ch) for q in queries])
            avg = np.mean([c["n_chars"] for c in ch]) / 4
            sw.append({"family": lab, "size": size, "chunks": len(ch), **scores(ranks), "facts_split": split,
                       "context_tokens_top5": 5 * avg})
    sw_df = pd.DataFrame(sw)
    print(sw_df.to_string(index=False, float_format="{:.2f}".format))
    card["size_sweep"] = sw
    sw_df.to_csv("results_size_sweep.csv", index=False)
    print()

    # 6. metadata pre-filter on section
    print(f"== 6. Section pre-filter ({best}, section-aware + [header]): search only chunks from the labeled section ==")
    ch = CH["section-aware + [header]"]
    r0, _ = run_eval(best, ch, queries, embs[best])
    r1, _ = run_eval(best, ch, queries, embs[best], where=lambda c, q: c["section"] == q["section"])
    filt = {"no filter": scores(r0), "section filter": scores(r1)}
    for k, v in filt.items():
        print(f"  {k:15s} " + "  ".join(f"{m} {x:.2f}" for m, x in v.items()))
    print("  (in a real app the section would come from the user, e.g. 'search medications only', or from a query router)")
    card["section_filter"] = filt
    print()

    # 7. Snowflake estimate: keep the Cortex run small (notes 1-30 only, a few hundred chunks)
    sub = [c for c in CH["section-aware <= 800"] if c["note_id"] <= 30]
    toks = sum(est_tokens(c["embed_text"]) for c in sub) + sum(est_tokens(q["query"]) for q in queries)
    r30, _ = run_eval(best, sub, queries, embs[best])
    print("== 7. Snowflake Cortex estimate (NOT run here; SQL in snowflake_chunking_note.md) ==")
    print(f"  notes 1-30 only, section-aware: {len(sub)} chunks + {len(queries)} queries, about {toks:,} tokens "
          f"-> about {toks / 1e6 * CREDITS_PER_M:.4f} AI credits (snowflake-arctic-embed-m-v1.5, {CREDITS_PER_M} per 1M tokens)")
    print("  plus X-Small warehouse time (about 1 credit per hour while running, 60 second minimum per resume, AUTO_SUSPEND = 60)")
    print(f"  local {best} on the same 30-note subset, to compare with your Snowsight result: "
          + "  ".join(f"{m} {x:.2f}" for m, x in scores(r30).items()))
    card["snowflake"] = {"chunks": len(sub), "tokens": toks, "credits": toks / 1e6 * CREDITS_PER_M,
                         "credits_per_m": CREDITS_PER_M, "local_30": scores(r30)}
    json.dump(card, open("chunk_card.json", "w"), indent=1, default=float)
    print("\nwrote chunk_card.json, results_eval.csv, results_size_sweep.csv")


if __name__ == "__main__":
    main()
