# Day 45: vector search, storing and searching vectors (simulated clinical notes)

Part of the 90-day plan "Data Analyst to Data Scientist + Gen AI". All notes are SIMULATED and the 40,000 vectors are
synthetic. No real patients.

## What is here

| File | What it does |
| --- | --- |
| `clinical_snippets.csv`, `similarity_queries.csv` | the 40 simulated snippets and 8 labeled queries from Day 44 |
| `similarity.py`, `embedders.py` | Day 44 helpers (TF-IDF, hash mock, local all-MiniLM-L6-v2) reused as is |
| `vector_store.py` | numpy only: `VectorStore` (a vector table: ids + metadata + vectors; exact search; pre/post filter; save/load; incremental add), `IVFIndex` (k-means partitions, `nprobe`), `recall_vs_exact` |
| `day45_vector_search.py` | 8 sections: vector table (numpy + DuckDB `FLOAT[384]`), 40k synthetic vectors, exact vs IVF vs FAISS IVF/HNSW, nprobe sweep, latency vs N, pre vs post filter, persistence and incremental adds, Snowflake cost estimate |
| `tests/test_vector_store.py` | 7 pytest checks (no network, no FAISS needed) |
| `snowflake_vector_note.md` | reference SQL: `VECTOR(FLOAT, 768)` table, `AI_EMBED`, `VECTOR_COSINE_SIMILARITY` top k with a WHERE pre-filter, incremental insert (run in Snowsight yourself) |
| `vector_card.json` | the numbers from the lesson-box run (used for the printables) |
| `run_output.txt` | what the lesson-box runs printed |

## Run it (conda env ds90)

```bash
pip install -r requirements.txt
python day45_vector_search.py --n 10000 --no-faiss     # numpy + DuckDB only, about 15 seconds
pip install faiss-cpu                                  # optional: fast IVF and HNSW indexes
pip install sentence-transformers                      # optional: the Day 44 local model (else TF-IDF)
python day45_vector_search.py                          # full run, 40,000 vectors, about a minute
pytest -q
```

The script writes `note_store/` (about 60 MB at 40k), `notes.duckdb` and `results_latency.csv`. They are git-ignored:
rebuild them, do not commit them.

## What the lesson-box run showed (1 CPU thread, timings will differ on your laptop)

- 40 notes in a numpy store and a DuckDB table gave the same query 1 top 5; P@5 stayed 0.85 (MiniLM), as on Day 44.
- 40,000 synthetic vectors: exact brute force 2.10 ms per query. IVF with 200 partitions, nprobe 8 (about 5% of rows
  scanned): numpy 0.52 ms, recall@10 0.90; FAISS 0.16 ms, recall 0.91. FAISS HNSW (M 32, ef 64): 0.22 ms, recall 0.86.
- nprobe 1 to 32 (FAISS): recall 0.45 to 0.97, time 0.05 to 0.48 ms.
- Filter unit = ICU and date >= 2026-09-01 (1.8% of rows): pre-filter returned 10 of 10 every time; post-filter on the
  top 10 returned 0.17 on average, on the top 500 still only 6.17.
- Save/reload of the store and the indexes gave identical results. A new topic added to IVF without retraining:
  recall 0.31 on that topic; after a rebuild 0.87.
- No Snowflake query was run (no connection on the lesson box). Estimate: 40,000 notes x about 30 tokens = 1.2M tokens,
  about 0.036 AI credits, plus X-Small warehouse time.

## My results (fill in)

- Laptop CPU ___ ; brute force at 40k ___ ms ; FAISS IVF nprobe 8 ___ ms, recall ___
- nprobe that first reaches recall 0.95: ___
- N where IVF beats brute force on my laptop: ___
- HNSW efSearch 128: recall ___ , ms ___
- Snowflake (optional): same top 5 as MiniLM? ___ ; credits used ___

## Commit (your own repo)

```bash
cd ~/ds-genai-90-days
mkdir -p day45        # copy the exercise files, including tests/ and .gitignore, into day45/
cd day45 && pip install -r requirements.txt
python day45_vector_search.py && pytest -q && cd ..
git status            # check: no note_store/, notes.duckdb, results_*.csv, .env or keys
git add day45
git commit -m "Day 45: vector search with a vector table, exact vs IVF/HNSW recall and latency, pre vs post filtering on simulated notes"
git push
```
