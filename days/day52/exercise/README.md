# Day 52: cost and latency habits for LLM apps (caching, token budgets, routing, prompt order, batching)

All data is SIMULATED (Day 46 generator, Day 52 request log). No real patients. The small and big models are deterministic MOCKS that play two price roles; their latency is an ASSUMED formula. Tokens, cache lookups, embeddings, retrieval and checks are measured on your machine.

## What is here
| File | What it does |
| --- | --- |
| `cost_schema.py` | Pydantic `ModelCard` (prices + assumed latency), `ServingConfig`, `CostThresholds`, `CostMetrics`, `CostCard` |
| `serving.py` | price cards, small MOCK model, output cap, static-first prompt, `trim_context()`, exact and semantic caches with entity guard and note versions, char n-gram and MiniLM embedders, rule router, escalation signals, concurrency and packing helpers |
| `traffic.py` | 1,000 simulated requests: verbatim, surface, reworded, near miss; Zipf popularity; a note addendum at request 600 |
| `day52_cost_eval.py` | the experiment, 11 sections (see the top of the file) |
| `tests/test_cost.py` | unit tests + regression floors (`cost_thresholds.json`) |
| `export_for_snowflake.py` | writes `day52_requests.csv` (normalized question, guard, route, prompt) for the Snowflake reference |
| `snowflake_cortex_cost_note.md` | cache table, routed AI_COMPLETE, AI_COUNT_TOKENS, usage view (reference, NOT run) |
| Day 41-51 files | generator, chunker, retrieval pipeline, grounded answer step, judge, reused unchanged |

## Run
```bash
pip install -r requirements.txt
python day52_cost_eval.py --fast      # numpy only, a minute or two
python day52_cost_eval.py             # + MiniLM semantic cache and Day 49 MiniLM retrieval, a few minutes on CPU
pytest -q
```

## My results (fill in)
- Baseline vs ship, USD per 1,000 requests: ____ / ____
- Semantic threshold chosen, wrong hit rate with / without guard: ____ / ____ / ____
- Quality baseline vs ship, and which habit cost it: ____ / ____ / ________
- The habit I would add first to my own LLM work, and why: ________
