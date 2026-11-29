# Day 44: embeddings basics (simulated clinical snippets)

Part of the 90-day plan "Data Analyst to Data Scientist + Gen AI". All notes are SIMULATED. No real patients.

## What is here

| File | What it does |
| --- | --- |
| `build_snippets.py` | writes `clinical_snippets.csv` (40 simulated snippets, 8 topics) and `similarity_queries.csv` (8 labeled queries) |
| `similarity.py` | numpy only: `l2_normalize`, cosine, dot, Euclidean, brute-force `top_k`, `precision_at_k`, `recall_at_k`, `pca_2d` |
| `embedders.py` | four embedders with one `.embed(texts)` method: `tfidf` (offline), `hash` (offline MOCK), `st` (local sentence-transformers model, optional), `api` (OpenAI-compatible `/v1/embeddings`, key from env) |
| `day44_embeddings_eval.py` | metric demo, rank check, "find similar notes" eval (P@k, R@k, note-to-note P@4), PCA coordinates, cost estimate |
| `tests/test_similarity.py` | 7 pytest checks of the math and the offline embedders (no network) |
| `snowflake_embed_note.md` | reference SQL: AI_EMBED into a VECTOR column, VECTOR_COSINE_SIMILARITY top 5 (run in Snowsight yourself) |
| `embedding_card.json` | the numbers from the lesson-box run (used for the printables) |
| `run_output.txt` | what the lesson-box run printed |

## Run it (conda env ds90)

```bash
pip install -r requirements.txt
python build_snippets.py
python day44_embeddings_eval.py --embedders tfidf hash      # offline, no key, no cost
pip install sentence-transformers                            # optional, about 90 MB model download on first run
python day44_embeddings_eval.py --show 1                     # adds 'st' automatically when it is installed
pytest -q
```

Real API (optional): set `EMBED_API_KEY` in your shell (never in a file you commit), check the model id and price with
`GET https://api.x.ai/v1/embedding-models`, then `python day44_embeddings_eval.py --embedders api --show 1`.
40 notes plus 8 queries are about 1,300 tokens, a fraction of a cent.

## What the lesson-box run showed (offline only)

- Normalize first: on raw TF-IDF counts, dot and Euclidean top 5 overlap with cosine 0.85 and 0.53; after L2 normalization all three agree 1.00.
- P@5 on 8 queries (random guessing is about 0.125): tfidf 0.60, hash mock 0.33, all-MiniLM-L6-v2 0.85.
- Note-to-note P@4 (the 4 nearest other notes share the topic): tfidf 0.26, hash 0.17, MiniLM 0.74.
- No real embedding API was called and no Snowflake query was run.

## My results (fill in)

- Embedding API model ___ ; dimensions ___ ; tokens used ___ ; cost $ ___
- P@5 ___ , note-to-note P@4 ___ (compare with MiniLM 0.85 / 0.74)
- Snowflake AI_EMBED top 5 for query 1: ___
- A query where every method failed, and why: ___

## Commit (your own repo)

```bash
git status            # no .env, no results_neighbors.csv
git add day44
git commit -m "Day 44: embeddings basics with cosine vs dot vs Euclidean, brute-force nearest neighbors and a precision@k eval on simulated notes"
git push
```
