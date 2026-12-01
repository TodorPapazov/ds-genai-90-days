# Day 46: Chunking long clinical notes: fixed, overlap, sentence, recursive and section-aware chunks with metadata, recall@k and MRR on simulated discharge summaries, local MiniLM vs Snowflake Cortex

## Concept
Day 45 stored short notes as vectors. Real clinical documents are long: a discharge summary can run 1,000 tokens or more, and an embedding model only reads a fixed window (all-MiniLM-L6-v2: 256 tokens; Snowflake snowflake-arctic-embed-m-v1.5: 512). Text past the window is silently dropped, and one vector for a whole note blends many topics. Chunking cuts each note into pieces that are embedded separately. Common choices: fixed size (every N characters or tokens; simple, but it can cut a fact in half), overlap (each chunk repeats the end of the previous one), sentence or paragraph chunks (cut at natural breaks), recursive splitting (paragraph breaks, then lines, then spaces; this is what Snowflake SPLIT_TEXT_RECURSIVE_CHARACTER does) and section-aware chunks that cut at clinical headers (HPI, Hospital Course, Assessment, Plan, Discharge Medications). Chunk size is a trade-off: small chunks match precisely but carry little context; big chunks dilute the match and cost more tokens when you send the top k to an LLM. Every chunk keeps metadata (note_id, section, position, start/end) for filtering and citing. You choose a strategy by measuring: label a few queries, then compute recall@k (a correct chunk in the top k?) and MRR (1 / rank of the first correct chunk). Lesson-box run (80 simulated notes, 42 labeled queries, MiniLM): 67% of facts sat past token 256; one vector per note found early facts 0.64 vs late facts 0.36 (recall@5). Fixed 500 characters cut 10% of facts in half; overlap fixed it. Strategies scored recall@5 between 0.31 and 0.45 (one query = 0.024, so most gaps are noise); a section pre-filter lifted recall@5 from 0.40 to 0.76. No Snowflake query was run (no connection on the lesson box); the SQL (SPLIT_TEXT_RECURSIVE_CHARACTER, EMBED_TEXT_768 / AI_EMBED, VECTOR_COSINE_SIMILARITY, recall@k and MRR in SQL) is for you to run in Snowsight. Next: Day 47, hybrid search (BM25 keywords plus vectors) and reranking.

## Chunking strategies at a glance
| Strategy | Cuts at | Good for | Watch out for |
| --- | --- | --- | --- |
| Fixed size | every N characters (or tokens) | simple, predictable size | cuts facts and words in half |
| Fixed + overlap | N, stepping N minus overlap | keeps short facts whole | more chunks, more tokens, near-duplicate hits |
| Sentences | sentence ends, packed up to a max | readable chunks | list lines and long run-on lines |
| Paragraphs | blank lines | follows the author's grouping | very uneven sizes |
| Recursive | paragraph, then line, then space, then character | general text; Snowflake SPLIT_TEXT_RECURSIVE_CHARACTER | sizes in characters, not tokens |
| Section-aware | clinical headers (HPI, Assessment, Plan, Medications) | keeps related facts together, gives a section label to filter on | needs consistent headers; long sections still need splitting |

## Local model vs Snowflake Cortex
| | all-MiniLM-L6-v2 (local) | snowflake-arctic-embed-m-v1.5 (Cortex) |
| --- | --- | --- |
| Where it runs | your laptop CPU (sentence-transformers) | inside Snowflake (EMBED_TEXT_768 or AI_EMBED) |
| Vector size | 384 | 768 |
| Window | 256 word pieces | 512 tokens |
| Cost | free after a 90 MB download | billed per input token, plus warehouse time |
| Data | stays on your machine | stays in your Snowflake account, under its access rules |
| Good for | learning, offline tests, small projects | data that already lives in Snowflake, shared pipelines |

## Key numbers
- **Data:** 80 SIMULATED discharge summaries with 11 clinical sections, about 4,461 characters (about 1,020 MiniLM tokens) each; 42 labeled queries, each tied to one planted fact in one note
- **Model windows:** MiniLM reads 256 tokens: 67% of facts start after token 256 (62% after token 512, the arctic-embed-m window; counted with the MiniLM tokenizer)
- **Whole note, one vector (MiniLM):** recall@5 0.45; facts in the first 256 tokens 0.64 vs later 0.36. TF-IDF (no window): 0.71 vs 0.64
- **Facts cut in half:** fixed 500, no overlap: 10%; with 100 overlap, sentences, paragraphs, recursive, section-aware: 0%
- **recall@5 / MRR@10 (MiniLM):** whole note 0.45/0.28, fixed 500 0.38/0.33, fixed 500 + 100 overlap 0.33/0.29, sentences <= 500 0.33/0.27, paragraphs 0.45/0.38, recursive 500/100 0.31/0.30, section-aware <= 800 0.40/0.40, section-aware + [header] 0.40/0.35
- **TF-IDF and hash mock:** TF-IDF best chunked: section + [header] 0.36; whole note 0.67 (no window, but 5,500 tokens per top 5). Hash mock: 0.07 to 0.26
- **Chunk size sweep (MiniLM):** 150 characters: recall@5 0.50, about 185 tokens in the top 5; 2,200 characters: 0.33, about 2,225 tokens
- **Section pre-filter:** recall@5 0.40 to 0.76; MRR 0.35 to 0.72
- **Snowflake estimate (not run):** notes 1-30, section-aware: 427 chunks + 42 queries, about 33,997 tokens, about 0.0010 AI credits (arctic-embed-m-v1.5, 0.03 per 1M tokens) plus X-Small warehouse time

## Why it matters for healthcare data science jobs
Healthcare Gen AI postings often mention RAG, document processing or search over clinical text. Before any language model answers a question, someone has to decide how long documents are cut, what metadata each piece carries, and how to prove the search finds the right piece. Today covers those parts on simulated discharge summaries: why model windows force chunking, how different cuts behave, what a fact cut in half costs you, why section labels are worth keeping, and how to compare options with recall@k and MRR instead of guessing. After you run it, you can honestly say you built and evaluated several chunking strategies for long clinical-style notes with a local embedding model, and wrote the matching Snowflake Cortex SQL. It is a learning project on simulated data, not production experience.

## Docs checked (Dec 1, 2026)
- Snowflake SPLIT_TEXT_RECURSIVE_CHARACTER (text, 'none' or 'markdown', chunk_size in characters, optional overlap, separators; returns ARRAY): https://docs.snowflake.com/en/sql-reference/functions/split_text_recursive_character-snowflake-cortex
- Snowflake AI_EMBED (newer name for EMBED_TEXT_768 / EMBED_TEXT_1024): https://docs.snowflake.com/en/sql-reference/functions/ai_embed
- Snowflake VECTOR_COSINE_SIMILARITY: https://docs.snowflake.com/en/sql-reference/functions/vector_cosine_similarity
- Snowflake Service Consumption Table (snowflake-arctic-embed-m-v1.5: 0.03 AI credits per 1M input tokens): https://www.snowflake.com/legal-files/CreditConsumptionTable.pdf
- sentence-transformers all-MiniLM-L6-v2 (max_seq_length 256, checked on the lesson box): https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- Versions on the lesson box: numpy 2.5.5, pandas 3.0.6, matplotlib 3.11.2, sentence-transformers 6.3.0, torch 2.15.0 (CPU), pytest 9.2.0, Python 3.13.
- Uncertain: the 512 token window for arctic-embed-m-v1.5 comes from its model card; token counts past 512 were measured with the MiniLM tokenizer as a proxy. Credit rates change; check the consumption table before running.

## Hands-on (60-90 min)
- [ ] pip install -r requirements.txt in conda env ds90. Copy the Day 46 exercise files, including tests/ and .gitignore, into day46/. Optional: pip install sentence-transformers.
- [ ] python notes_gen.py. Open discharge_notes.csv and read one note: find the headers. Which sections are lists and which are prose?
- [ ] Read chunking.py (snippet 1): fixed_spans, sentence_spans, recursive_spans, section_spans, chunk_note. Why return spans (start, end) instead of strings?
- [ ] python day46_chunking.py --embedders tfidf (a few seconds). Section 2: which strategy cut facts in half, and how many?
- [ ] Full run: python day46_chunking.py. Section 1: what share of facts sits past token 256? Section 4: whole note recall for early vs late facts?
- [ ] Section 4: write down recall@5 and MRR for each strategy with your best embedder. Is the best one ahead by more than about 0.07 (3 queries)?
- [ ] Section 5: which chunk size gives the best recall@5, and how many tokens would the top 5 send to an LLM?
- [ ] Section 6: recall@5 with and without the section pre-filter. Where would the section come from in a real app?
- [ ] Your turn: add overlap to section_spans (carry the last sentence of a long section into the next part) and rerun. Did it help?
- [ ] pytest -q (15 passed). Add a test: every section-aware chunk of every note is at most max_chars unless a single sentence is longer.
- [ ] Optional, Snowsight: run snowflake_chunking_note.md (snippet 5) on DS90_XS (X-Small, auto-suspend 60), notes 1-30 only. Compare with section 7. Note the credits used.
- [ ] Fill in 'My results' in day46/README.md, check git status (no results_*.csv, no keys), then commit and push (snippet 6).

## Code
Exercise files: `exercise/chunking.py`, `exercise/day46_chunking.py`, `exercise/retrieval_eval.py`, `exercise/notes_gen.py`, `exercise/embedders.py`, `exercise/tests/test_chunking.py`, `exercise/discharge_notes.csv`, `exercise/chunk_queries.csv`, `exercise/pytest.ini`, `exercise/chunk_card.json`, `exercise/requirements.txt`, `exercise/snowflake_chunking_note.md`, `exercise/.gitignore`, `exercise/run_output.txt`, `exercise/README.md`. The notes generator (`notes_gen.py`) and the reused Day 44 embedders are in the exercise folder and the zip.

### 1. Chunking strategies that return spans with metadata (chunking.py)
```python
# Day 46: chunking strategies for long clinical notes. numpy/pandas free, standard library only.
# Every strategy returns SPANS (start, end) into the original text, so each chunk is an exact slice of the note
# and we always know where it came from (metadata: note_id, chunk_no, section, start, end).
#   fixed_spans        every `size` characters, optional overlap (simple, cuts words and facts in half)
#   sentence_spans     pack whole sentences up to max_chars
#   paragraph_spans    split on blank lines; a paragraph that is too long is split by sentences
#   recursive_spans    like Snowflake SPLIT_TEXT_RECURSIVE_CHARACTER / LangChain: try "\n\n", then "\n", then " ", then ""
#   section_spans      split on clinical headers (HPI, ASSESSMENT, PLAN, DISCHARGE MEDICATIONS ...), never cross a header
import re

HEADER = re.compile(r"^([A-Z][A-Z0-9 /()\-]+):[ \t]*$", re.M)  # a line like "HOSPITAL COURSE:" on its own
SHORT = {"CHIEF COMPLAINT": "CC", "HISTORY OF PRESENT ILLNESS (HPI)": "HPI", "PAST MEDICAL HISTORY": "PMH",
         "HOSPITAL COURSE": "COURSE", "PHYSICAL EXAM AT DISCHARGE": "EXAM", "PERTINENT RESULTS": "RESULTS",
         "ASSESSMENT": "ASSESSMENT", "PLAN": "PLAN", "DISCHARGE MEDICATIONS": "MEDICATIONS", "ALLERGIES": "ALLERGIES",
         "FOLLOW-UP": "FOLLOW_UP"}


def est_tokens(text):
    return max(1, round(len(text) / 4))  # rough rule: about 4 characters per token in English


def sections(text):
    """[(label, start, end)] for each header block. Text before the first header is labeled 'HEADER'."""
    hs = list(HEADER.finditer(text))
    out = []
    if not hs or hs[0].start() > 0:
        out.append(("HEADER", 0, hs[0].start() if hs else len(text)))
    for i, m in enumerate(hs):
        end = hs[i + 1].start() if i + 1 < len(hs) else len(text)
        out.append((SHORT.get(m.group(1), m.group(1)), m.start(), end))
    return out


def section_at(secs, pos):
    for lab, s, e in secs:
        if s <= pos < e:
            return lab
    return secs[-1][0]


def _trim(text, spans):
    """Drop leading/trailing whitespace from each span and drop empty spans."""
    out = []
    for s, e in spans:
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            out.append((s, e))
    return out


def fixed_spans(text, size=500, overlap=0):
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")
    step, out = size - overlap, []
    for s in range(0, len(text), step):
        out.append((s, min(s + size, len(text))))
        if s + size >= len(text):
            break
    return out


SENT = re.compile(r"(?<=[.!?])\s+|\n+")  # a sentence ends at . ! ? followed by space, or at a line break


def units(text, start=0, end=None, pattern=SENT):
    """Split text[start:end] into small units (sentences by default), returned as spans."""
    end = len(text) if end is None else end
    out, s = [], start
    for m in pattern.finditer(text, start, end):
        out.append((s, m.start()))
        s = m.end()
    out.append((s, end))
    return _trim(text, out)


def pack(spans, max_chars):
    """Merge consecutive unit spans while the merged chunk stays <= max_chars (a single long unit stays alone)."""
    out = []
    for s, e in spans:
        if out and e - out[-1][0] <= max_chars:
            out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return out


def sentence_spans(text, max_chars=500):
    return pack(units(text), max_chars)


def paragraph_spans(text, max_chars=1000):
    out = []
    for s, e in units(text, pattern=re.compile(r"\n\s*\n")):
        out += [(s, e)] if e - s <= max_chars else sentence_spans_range(text, s, e, max_chars)
    return out


def sentence_spans_range(text, s, e, max_chars):
    return pack(units(text, s, e), max_chars)


def recursive_spans(text, size=500, overlap=100, seps=("\n\n", "\n", " ", "")):
    """Recursive character splitting (the idea behind SPLIT_TEXT_RECURSIVE_CHARACTER): split on the first
    separator; any piece still longer than `size` is split again on the next separator. Then pieces are merged
    up to `size`, and each new chunk starts with up to `overlap` characters of pieces from the previous one."""
    def split(s, e, level):
        if e - s <= size:
            return [(s, e)]
        sep = seps[level]
        if sep == "":
            return [(i, min(i + size, e)) for i in range(s, e, size)]
        pieces, i = [], s
        while True:
            j = text.find(sep, i, e)
            if j == -1:
                pieces.append((i, e)); break
            pieces.append((i, j + len(sep))); i = j + len(sep)
        out = []
        for a, b in pieces:
            out += split(a, b, level + 1) if b - a > size else [(a, b)]
        return out

    pieces = split(0, len(text), 0)
    chunks, cur = [], []
    for p in pieces:
        if cur and p[1] - cur[0][0] > size:
            chunks.append((cur[0][0], cur[-1][1]))
            keep = []  # carry trailing pieces (whole pieces only) that fit in the overlap budget
            for q in reversed(cur):
                if cur[-1][1] - q[0] <= overlap and p[1] - q[0] <= size:
                    keep.insert(0, q)
                else:
                    break
            cur = keep
        cur.append(p)
    if cur:
        chunks.append((cur[0][0], cur[-1][1]))
    return _trim(text, chunks)


def section_spans(text, max_chars=800):
    """One chunk per clinical section; a section longer than max_chars is split by sentences INSIDE the section."""
    out = []
    for lab, s, e in sections(text):
        for a, b in ([(s, e)] if e - s <= max_chars else sentence_spans_range(text, s, e, max_chars)):
            out.append((a, b, lab))
    return [(a, b, lab) for (a, b), lab in zip(_trim(text, [(a, b) for a, b, _ in out]), [x[2] for x in out])]


def chunk_note(note_id, text, strategy, **kw):
    """Chunks with metadata. `embed_text` is what gets embedded; `text` is the exact slice shown to a reader or an LLM.
    header_prefix=True puts the section name in front (helps a chunk that lost its header, e.g. part 2 of a long section)."""
    secs = sections(text)
    header_prefix = kw.pop("header_prefix", False)
    if strategy == "whole":
        spans = [(0, len(text))]
    elif strategy == "fixed":
        spans = fixed_spans(text, **kw)
    elif strategy == "sentence":
        spans = sentence_spans(text, **kw)
    elif strategy == "paragraph":
        spans = paragraph_spans(text, **kw)
    elif strategy == "recursive":
        spans = recursive_spans(text, **kw)
    elif strategy == "section":
        spans = section_spans(text, **kw)
    else:
        raise ValueError(strategy)
    out = []
    for i, sp in enumerate(spans):
        s, e = sp[0], sp[1]
        lab = sp[2] if len(sp) == 3 else section_at(secs, s)
        t = text[s:e]
        out.append({"note_id": note_id, "chunk_no": i, "section": lab, "start": s, "end": e,
                    "position": round(s / len(text), 3), "n_chars": e - s, "est_tokens": est_tokens(t),
                    "text": t, "embed_text": (f"[{lab}] " + t) if header_prefix else t})
    return out
```

### 2. The full experiment: windows, chunk stats, strategy x embedder eval, size sweep, section filter (Python)
```python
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
```

### 3. recall@k and MRR with an optional metadata pre-filter (retrieval_eval.py)
```python
# Day 46: rank chunks for each query and score the ranking. numpy only.
#   relevant chunk = from the labeled note AND contains the labeled key phrase (a fact cut in half does not count)
#   recall@k = share of queries with at least one relevant chunk in the top k
#   MRR@10   = mean of 1 / rank of the first relevant chunk (0 if none in the top 10)
import numpy as np


def is_relevant(chunk, q):
    return chunk["note_id"] == q["note_id"] and " ".join(q["key"].split()) in " ".join(chunk["text"].split())


def first_hit_ranks(S, chunks, queries, k=10, where=None):
    """S: (n_queries, n_chunks) similarity matrix. Returns the 1-based rank of the first relevant chunk per query
    (0 = not in the top k). where(chunk, q) -> bool is an optional PRE-filter on chunk metadata."""
    ranks = []
    for i, q in enumerate(queries):
        s = S[i].astype(float).copy()
        if where is not None:
            s[[not where(c, q) for c in chunks]] = -np.inf
        top = np.argsort(-s, kind="stable")[:k]
        r = next((j + 1 for j, t in enumerate(top) if np.isfinite(s[t]) and is_relevant(chunks[t], q)), 0)
        ranks.append(r)
    return np.array(ranks)


def recall_at(ranks, k):
    ranks = np.asarray(ranks)
    return float(np.mean((ranks > 0) & (ranks <= k)))


def mrr(ranks):
    ranks = np.asarray(ranks, dtype=float)
    return float(np.mean(np.where(ranks > 0, 1.0 / np.maximum(ranks, 1), 0.0)))


def scores(ranks):
    return {"recall@1": recall_at(ranks, 1), "recall@3": recall_at(ranks, 3), "recall@5": recall_at(ranks, 5), "mrr@10": mrr(ranks)}
```

### 4. Unit tests for the chunkers, metrics and simulated data (pytest)
```python
# Day 46: unit tests for the chunkers, the metrics and the simulated data. No network, no model needed.
#   pytest -q
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
from chunking import chunk_note, fixed_spans, recursive_spans, section_spans, sections, sentence_spans
from notes_gen import generate
from retrieval_eval import first_hit_ranks, mrr, recall_at

NOTES, Q = generate()
TEXT = NOTES.text.iloc[0]


def covered(text, spans):
    """Every non-space character of the text is inside at least one span."""
    m = np.zeros(len(text), bool)
    for s, e, *_ in spans:
        m[s:e] = True
    return all(m[i] or text[i].isspace() for i in range(len(text)))


def test_fixed_sizes_and_overlap():
    sp = fixed_spans("x" * 1234, size=500, overlap=100)
    assert sp[0] == (0, 500) and sp[1][0] == 400 and sp[-1][1] == 1234
    assert all(e - s <= 500 for s, e in sp)
    with pytest.raises(ValueError):
        fixed_spans("abc", size=10, overlap=10)


@pytest.mark.parametrize("strategy,kw", [("fixed", {"size": 300}), ("fixed", {"size": 300, "overlap": 60}),
                                         ("sentence", {"max_chars": 300}), ("paragraph", {"max_chars": 600}),
                                         ("recursive", {"size": 300, "overlap": 60}), ("section", {"max_chars": 500})])
def test_every_strategy_covers_the_whole_note_with_exact_slices(strategy, kw):
    ch = chunk_note(1, TEXT, strategy, **kw)
    assert covered(TEXT, [(c["start"], c["end"]) for c in ch])
    assert all(TEXT[c["start"]:c["end"]] == c["text"] for c in ch)


def test_recursive_chunks_never_exceed_size():
    assert all(e - s <= 400 for s, e in recursive_spans(TEXT, 400, 80))


def test_section_chunks_never_cross_a_header():
    bounds = [(s, e, lab) for lab, s, e in sections(TEXT)]
    for s, e, lab in section_spans(TEXT, 500):
        assert any(bs <= s and e <= be and bl == lab for bs, be, bl in bounds)


def test_sentence_chunks_end_at_a_sentence_end():
    for s, e in sentence_spans(TEXT, 400):
        assert TEXT[e - 1] in ".!?:)" or TEXT[e:e + 1] in ("\n", "")


def test_overlap_keeps_short_facts_whole():
    """Any phrase no longer than the overlap is fully inside at least one fixed chunk."""
    sp = fixed_spans(TEXT, 300, 80)
    for start in range(0, len(TEXT) - 80, 37):
        assert any(s <= start and start + 80 <= e for s, e in sp)


def test_metadata_fields_present():
    c = chunk_note(7, TEXT, "section", max_chars=500, header_prefix=True)[3]
    assert {"note_id", "chunk_no", "section", "start", "end", "position"} <= set(c)
    assert c["note_id"] == 7 and c["embed_text"].startswith(f"[{c['section']}] ")


def test_recall_and_mrr_math():
    ranks = [1, 3, 0, 2]
    assert recall_at(ranks, 1) == 0.25 and recall_at(ranks, 3) == 0.75
    assert mrr(ranks) == pytest.approx((1 + 1 / 3 + 0 + 1 / 2) / 4)


def test_first_hit_rank_and_prefilter():
    chunks = [{"note_id": 1, "text": "aaa", "section": "PLAN"}, {"note_id": 2, "text": "key here", "section": "PLAN"},
              {"note_id": 2, "text": "key here too", "section": "MEDICATIONS"}]
    q = [{"note_id": 2, "key": "key here", "section": "MEDICATIONS"}]
    S = np.array([[0.9, 0.5, 0.4]])
    assert first_hit_ranks(S, chunks, q)[0] == 2
    assert first_hit_ranks(S, chunks, q, where=lambda c, qq: c["section"] == qq["section"])[0] == 1


def test_generated_data_is_simulated_deterministic_and_keys_appear_once():
    n2, _ = generate()
    assert (n2.text == NOTES.text).all()
    assert NOTES.text.str.contains("SIMULATED").all()
    for q in Q.itertuples():
        assert sum(t.count(q.key) for t in NOTES.text) == 1
        assert q.key in NOTES.set_index("note_id").text[q.note_id]
```

### 5. The same pipeline in Snowflake: SPLIT_TEXT_RECURSIVE_CHARACTER, EMBED_TEXT_768, VECTOR_COSINE_SIMILARITY, recall@k and MRR in SQL (reference, run in Snowsight)
```sql
CREATE WAREHOUSE IF NOT EXISTS DS90_XS
  WAREHOUSE_SIZE = 'XSMALL' AUTO_SUSPEND = 60 AUTO_RESUME = TRUE INITIALLY_SUSPENDED = TRUE;
USE WAREHOUSE DS90_XS;
CREATE SCHEMA IF NOT EXISTS DS90.DAY46;
USE SCHEMA DS90.DAY46;

-- 1. Simple chunking: recursive, 500 characters, 100 overlap (notes 1-30 only, to keep it small)
CREATE OR REPLACE TABLE CHUNKS_RECURSIVE AS
SELECT n.NOTE_ID, c.INDEX AS CHUNK_NO, c.VALUE::VARCHAR AS CHUNK_TEXT
FROM DISCHARGE_NOTES n,
     LATERAL FLATTEN(input => SNOWFLAKE.CORTEX.SPLIT_TEXT_RECURSIVE_CHARACTER(n.TEXT, 'none', 500, 100)) c
WHERE n.NOTE_ID <= 30;

-- 2. Section-aware chunking: cut the note at each header line ("ASSESSMENT:"), then split long sections
CREATE OR REPLACE TABLE NOTE_SECTIONS AS
SELECT n.NOTE_ID, s.INDEX AS SECTION_NO,
       COALESCE(REGEXP_SUBSTR(s.VALUE, '^([A-Z][A-Z0-9 /()-]+):', 1, 1, 'e', 1), 'HEADER') AS SECTION,
       TRIM(s.VALUE) AS SECTION_TEXT
FROM DISCHARGE_NOTES n,
     LATERAL SPLIT_TO_TABLE(REGEXP_REPLACE(n.TEXT, '\n\n([A-Z][A-Z0-9 /()-]+:\n)', CHAR(30) || '\\1'), CHAR(30)) s
WHERE n.NOTE_ID <= 30;

CREATE OR REPLACE TABLE NOTE_CHUNKS AS
SELECT s.NOTE_ID, s.SECTION, s.SECTION_NO, c.INDEX AS PART_NO,          -- metadata per chunk
       c.VALUE::VARCHAR AS CHUNK_TEXT,
       SNOWFLAKE.CORTEX.EMBED_TEXT_768('snowflake-arctic-embed-m-v1.5',
                                       '[' || s.SECTION || '] ' || c.VALUE::VARCHAR) AS EMB
FROM NOTE_SECTIONS s,
     LATERAL FLATTEN(input => SNOWFLAKE.CORTEX.SPLIT_TEXT_RECURSIVE_CHARACTER(s.SECTION_TEXT, 'none', 800, 0)) c;

SELECT SECTION, COUNT(*) AS CHUNKS, ROUND(AVG(LENGTH(CHUNK_TEXT))) AS AVG_CHARS
FROM NOTE_CHUNKS GROUP BY SECTION ORDER BY CHUNKS DESC;

-- 3. Embed the 42 labeled queries once
CREATE OR REPLACE TABLE Q_EMB AS
SELECT QID, NOTE_ID, SECTION, KEY, QUERY,
       SNOWFLAKE.CORTEX.EMBED_TEXT_768('snowflake-arctic-embed-m-v1.5', QUERY) AS QV
FROM CHUNK_QUERIES;

-- 4. recall@k and MRR@10 in SQL (relevant = right note AND the whole key phrase is in the chunk)
WITH ranked AS (
  SELECT q.QID,
         (c.NOTE_ID = q.NOTE_ID AND CONTAINS(c.CHUNK_TEXT, q.KEY)) AS REL,
         ROW_NUMBER() OVER (PARTITION BY q.QID ORDER BY VECTOR_COSINE_SIMILARITY(c.EMB, q.QV) DESC) AS RNK
  FROM Q_EMB q CROSS JOIN NOTE_CHUNKS c
  QUALIFY RNK <= 10
), first_hit AS (
  SELECT QID, MIN(IFF(REL, RNK, NULL)) AS R FROM ranked GROUP BY QID
)
SELECT ROUND(AVG(IFF(R <= 1, 1, 0)), 2) AS RECALL_AT_1,
       ROUND(AVG(IFF(R <= 5, 1, 0)), 2) AS RECALL_AT_5,
       ROUND(AVG(COALESCE(1 / R, 0)), 2) AS MRR_AT_10
FROM first_hit;

-- 5. One question with a metadata pre-filter on section (search medications only)
WITH q AS (SELECT SNOWFLAKE.CORTEX.EMBED_TEXT_768('snowflake-arctic-embed-m-v1.5',
             'long acting insulin dose at night for the patient admitted with ketoacidosis') AS QV)
SELECT c.NOTE_ID, c.SECTION, c.PART_NO, ROUND(VECTOR_COSINE_SIMILARITY(c.EMB, q.QV), 3) AS COS,
       LEFT(c.CHUNK_TEXT, 120) AS PREVIEW
FROM NOTE_CHUNKS c, q
WHERE c.SECTION = 'DISCHARGE MEDICATIONS'
ORDER BY COS DESC
LIMIT 5;

ALTER WAREHOUSE DS90_XS SUSPEND;    -- optional, it auto-suspends after 60 seconds anyway
```

### 6. Push to GitHub
```bash
cd ~/ds-genai-90-days
mkdir -p day46        # copy the exercise files, including tests/ and .gitignore, into day46/
cd day46 && pip install -r requirements.txt
python notes_gen.py && python day46_chunking.py && pytest -q && cd ..
git status            # check: no results_*.csv, .env or keys
git add day46
git commit -m "Day 46: chunking strategies for long simulated discharge summaries, recall@k and MRR eval, local MiniLM vs Cortex reference SQL"
git push
```

## Local run output (lesson box)
```
(system Python 3.13: numpy, pandas; no sentence-transformers)
$ python3 notes_gen.py
80 notes, 4461 characters on average (min 4008, max 5071); 42 labeled queries

$ python3 day46_chunking.py --embedders tfidf,hash
== 4. Retrieval quality on 42 labeled queries (relevant = right note AND whole key phrase in the chunk) ==
  (tfidf: 0.5 s for all strategies)
  (hash: 2.4 s for all strategies)

  embedder = tfidf
                strategy  recall@1  recall@3  recall@5  mrr@10  note_recall@5
              whole note      0.48      0.55      0.67    0.55           0.67
               fixed 500      0.21      0.31      0.31    0.25           0.52
 fixed 500 + 100 overlap      0.21      0.33      0.36    0.28           0.57
        sentences <= 500      0.24      0.31      0.33    0.29           0.50
              paragraphs      0.26      0.29      0.29    0.27           0.50
       recursive 500/100      0.26      0.31      0.33    0.29           0.45
    section-aware <= 800      0.31      0.33      0.36    0.33           0.64
section-aware + [header]      0.33      0.36      0.36    0.35           0.64

  embedder = hash
                strategy  recall@1  recall@3  recall@5  mrr@10  note_recall@5
              whole note      0.07      0.14      0.26    0.15           0.26
               fixed 500      0.05      0.07      0.07    0.07           0.17
 fixed 500 + 100 overlap      0.07      0.12      0.17    0.11           0.26
        sentences <= 500      0.02      0.07      0.10    0.06           0.14
              paragraphs      0.12      0.14      0.14    0.13           0.26
       recursive 500/100      0.10      0.12      0.12    0.11           0.26
    section-aware <= 800      0.14      0.14      0.14    0.15           0.26
section-aware + [header]      0.14      0.14      0.19    0.15           0.31

  Facts in the first 256 tokens (10 queries) vs later in the note (32 queries), recall@5:
embedder             strategy  early_recall@5  late_recall@5
   tfidf           whole note            0.80           0.62
   tfidf section-aware <= 800            0.40           0.34


(separate venv: + sentence-transformers 6.3.0, torch 2.15.0 CPU, all-MiniLM-L6-v2)
$ python day46_chunking.py
== 1. Data: 80 SIMULATED discharge summaries, 42 labeled queries ==
  characters per note: mean 4461, min 4008, max 5071; about 1115 tokens per note (4 chars per token)
  MiniLM tokenizer: 1020 tokens per note on average; the model reads only the first 256
  facts that start after token 256 (MiniLM window): 67%; after token 512 (arctic-embed-m window): 62%  [MiniLM tokenizer]
  -> embedding a whole note silently drops everything past the window. That is the first reason to chunk.
  (one query = 0.024 of recall here, so differences under about 0.07 are within noise)

== 2. Chunking strategies: how many chunks, how big, how many facts cut in half ==
                strategy  chunks avg_chars  max_chars avg_tokens facts_split  embed_tokens
              whole note      80      4461       5071       1115          0%         89213
               fixed 500     757       471        500        118         10%         89215
 fixed 500 + 100 overlap     915       481        500        120          0%        110088
        sentences <= 500     787       452        500        113          0%         88995
              paragraphs    1822       194        386         48          0%         88381
       recursive 500/100     949       379        499         95          0%         89998
    section-aware <= 800    1144       310        800         78          0%         88743
section-aware + [header]    1144       310        800         78          0%         91291

== 3. Metadata per chunk (section-aware, note 1, first 8 chunks) ==
 note_id  chunk_no section  start  end  position  est_tokens
       1         0  HEADER      0   63     0.000          16
       1         1      CC     65  119     0.015          14
       1         2     HPI    121  648     0.027         132
       1         3     PMH    650  842     0.147          48
       1         4  COURSE    844 1605     0.191         190
       1         5  COURSE   1607 2317     0.363         178
       1         6  COURSE   2319 2792     0.524         118
       1         7    EXAM   2794 3118     0.631          81
  embed_text of chunk 4: '[COURSE] HOSPITAL COURSE:\nNet negative about 4 liters over the stay. The care team met wit' ...

== 4. Retrieval quality on 42 labeled queries (relevant = right note AND whole key phrase in the chunk) ==
  (tfidf: 0.6 s for all strategies)
  (hash: 2.0 s for all strategies)
  (st: 20.4 s for all strategies)

  embedder = tfidf
                strategy  recall@1  recall@3  recall@5  mrr@10  note_recall@5
              whole note      0.48      0.55      0.67    0.55           0.67
               fixed 500      0.21      0.31      0.31    0.25           0.52
 fixed 500 + 100 overlap      0.21      0.33      0.36    0.28           0.57
        sentences <= 500      0.24      0.31      0.33    0.29           0.50
              paragraphs      0.26      0.29      0.29    0.27           0.50
       recursive 500/100      0.26      0.31      0.33    0.29           0.45
    section-aware <= 800      0.31      0.33      0.36    0.33           0.64
section-aware + [header]      0.33      0.36      0.36    0.35           0.64

  embedder = hash
                strategy  recall@1  recall@3  recall@5  mrr@10  note_recall@5
              whole note      0.07      0.14      0.26    0.15           0.26
               fixed 500      0.05      0.07      0.07    0.07           0.17
 fixed 500 + 100 overlap      0.07      0.12      0.17    0.11           0.26
        sentences <= 500      0.02      0.07      0.10    0.06           0.14
              paragraphs      0.12      0.14      0.14    0.13           0.26
       recursive 500/100      0.10      0.12      0.12    0.11           0.26
    section-aware <= 800      0.14      0.14      0.14    0.15           0.26
section-aware + [header]      0.14      0.14      0.19    0.15           0.31

  embedder = st
                strategy  recall@1  recall@3  recall@5  mrr@10  note_recall@5
              whole note      0.12      0.36      0.45    0.28           0.45
               fixed 500      0.29      0.36      0.38    0.33           0.62
 fixed 500 + 100 overlap      0.26      0.31      0.33    0.29           0.64
        sentences <= 500      0.21      0.31      0.33    0.27           0.57
              paragraphs      0.33      0.43      0.45    0.38           0.60
       recursive 500/100      0.26      0.31      0.31    0.30           0.52
    section-aware <= 800      0.38      0.40      0.40    0.40           0.62
section-aware + [header]      0.31      0.38      0.40    0.35           0.60

  Facts in the first 256 tokens (14 queries) vs later in the note (28 queries), recall@5:
embedder             strategy  early_recall@5  late_recall@5
      st           whole note            0.64           0.36
   tfidf           whole note            0.71           0.64
      st section-aware <= 800            0.29           0.46
   tfidf section-aware <= 800            0.36           0.36

== 5. Chunk size sweep (st): small chunks are precise but lose context; big chunks dilute the match ==
             family  size  chunks  recall@1  recall@3  recall@5  mrr@10  facts_split  context_tokens_top5
fixed + 20% overlap   150    2995      0.36      0.48      0.50    0.42         0.02               185.44
          sentences   150    2874      0.36      0.40      0.50    0.40         0.00               153.66
fixed + 20% overlap   250    1803      0.29      0.33      0.36    0.32         0.00               307.13
          sentences   250    1624      0.33      0.43      0.48    0.39         0.00               273.16
fixed + 20% overlap   400    1135      0.29      0.38      0.40    0.34         0.00               485.97
          sentences   400     990      0.29      0.36      0.36    0.32         0.00               449.12
fixed + 20% overlap   600     765      0.21      0.31      0.33    0.28         0.00               717.41
          sentences   600     675      0.26      0.31      0.33    0.30         0.00               659.40
fixed + 20% overlap   900     516      0.21      0.26      0.33    0.25         0.00              1054.60
          sentences   900     452      0.19      0.29      0.36    0.25         0.00               985.55
fixed + 20% overlap  1400     329      0.19      0.31      0.36    0.28         0.00              1620.73
          sentences  1400     305      0.19      0.31      0.33    0.26         0.00              1461.33
fixed + 20% overlap  2200     240      0.17      0.26      0.33    0.24         0.00              2225.30
          sentences  2200     212      0.17      0.24      0.29    0.22         0.00              2103.08

== 6. Section pre-filter (st, section-aware + [header]): search only chunks from the labeled section ==
  no filter       recall@1 0.31  recall@3 0.38  recall@5 0.40  mrr@10 0.35
  section filter  recall@1 0.69  recall@3 0.71  recall@5 0.76  mrr@10 0.72
  (in a real app the section would come from the user, e.g. 'search medications only', or from a query router)

== 7. Snowflake Cortex estimate (NOT run here; SQL in snowflake_chunking_note.md) ==
  notes 1-30 only, section-aware: 427 chunks + 42 queries, about 33,997 tokens -> about 0.0010 AI credits (snowflake-arctic-embed-m-v1.5, 0.03 per 1M tokens)
  plus X-Small warehouse time (about 1 credit per hour while running, 60 second minimum per resume, AUTO_SUSPEND = 60)
  local st on the same 30-note subset, to compare with your Snowsight result: recall@1 0.40  recall@3 0.40  recall@5 0.48  mrr@10 0.45

wrote chunk_card.json, results_eval.csv, results_size_sweep.csv

$ pytest -q
15 passed in 0.29s
```

## What ran, and what did not (note)
Ran on the lesson box: notes_gen.py, then day46_chunking.py twice, first with system Python (numpy and pandas only; TF-IDF and the hash mock), then the full run in a separate venv with all-MiniLM-L6-v2 (sentence-transformers 6.3.0, torch 2.15.0 CPU), plus pytest (15 passed). The notes and queries are simulated, so the scores show the method, not what you will see on real notes. With 42 queries, one query moves recall by 0.024, so treat small gaps as noise. Did not run: any Snowflake query (there is no Snowflake connection or config on the lesson box; running it from the box would need a connection set up first). The Snowflake SQL is reference only.

## Coming up: Days 47-54
Planned outline for Days 47-54 (details may shift):
- Day 47: hybrid search, BM25 keyword scoring plus vector scores, and reranking.
- Days 48-49: cost, latency and safety habits: batching and caching, PHI redaction, prompt injection basics.
- Days 50-53: retrieval metrics in depth, RAG answers with citations, evaluation of answers.
- Day 54: mini project, semantic search over simulated clinical documents with an evaluation and a cost log.

## Tomorrow (Day 47)
Hybrid search: BM25 keyword scoring plus vector scores, blended into one ranking, then a reranking step on the top candidates. Same simulated notes, same recall@k and MRR, so you can see what keywords add.

## Printables
- Cheat sheet: `day46_v1_cheat_sheet.png`
- Infographic: `day46_v2_infographic.png`
- Code worksheet: `day46_v3_worksheet.png`
- Practice quiz: `day46_v4_quiz.png`
- PDF: `day46_lesson.pdf`

## Podcast script
(Audio: `day46_podcast.mp3`)

Welcome to day forty six of the Data Analyst to Data Scientist plan. Yesterday you stored vectors in a table and searched them fast. Today we step back to the text itself. Real clinical documents are long, and how you cut them into pieces decides what your search can find.

Here is the first problem. An embedding model only reads a limited window of text. The small local model we have used, MiniLM, reads about two hundred fifty six tokens. Snowflake's arctic embed model reads about five hundred twelve. A simulated discharge summary in today's exercise runs around one thousand tokens. So if you embed the whole note as one vector, most of it is simply cut off. On the lesson computer, about two thirds of the planted facts sat past the first two hundred fifty six tokens. With one vector per note, MiniLM found the right note for sixty four percent of questions about early facts, but only thirty six percent for later facts. That gap is the window at work.

The fix is chunking. You cut each note into smaller pieces, embed each piece, and keep a little metadata on every chunk: the note id, the section it came from, and its position in the note. That metadata lets you filter, cite the source, and pull in neighbors later.

There are a few common ways to cut. Fixed size chunks take every five hundred characters. Simple, but they can slice a fact in half. In the run, about ten percent of facts were split that way. Adding overlap, so each chunk repeats the end of the previous one, fixed that, at the cost of more chunks and more tokens. Sentence and paragraph chunks cut at natural breaks. Recursive splitting tries paragraph breaks first, then line breaks, then spaces, which is what Snowflake's split text recursive character function does. And section aware chunking cuts at clinical headers like history of present illness, assessment, plan, and discharge medications, so related facts stay together.

How do you choose? You measure. The exercise has forty two labeled questions, each tied to one fact in one note. A chunk counts only if it comes from the right note and holds the whole fact. Recall at five asks, was a correct chunk anywhere in the top five? Mean reciprocal rank rewards finding it near the top. With MiniLM, the strategies landed between about thirty and forty five percent recall at five. Smaller chunks did a bit better, and larger chunks also cost more tokens to send to a language model. Be honest about noise, though. One question is worth about two and a half points, so small gaps do not prove much.

The biggest win came from metadata. When the search was limited to the right section, recall at five jumped from forty percent to seventy six percent. In a real app, that section might come from a dropdown, or from a simple router that spots a medication question.

You will also see the Snowflake version: split text in SQL, embed each chunk with embed text seven sixty eight, and score with vector cosine similarity. That part was not run on the lesson computer, because it has no Snowflake connection. If you try it in Snowsight, use an extra small warehouse with auto suspend at sixty seconds, and keep it to a few hundred chunks, since embedding is billed per token.

Why does this matter for a healthcare data job? Retrieval pipelines over clinical documents live or die on chunking and evaluation, and you can now explain both with numbers from your own run, on simulated data.

Tomorrow, on day forty seven, we combine keyword search with vectors. You will try BM25 keyword scoring, blend it with vector scores into a hybrid search, and add a reranking step. See you then.
