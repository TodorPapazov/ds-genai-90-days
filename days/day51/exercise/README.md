# Day 51: faithfulness and answer relevance at scale (LLM-as-judge vs rule checks vs labels)

All data is SIMULATED (Day 46 generator). No real patients. The judge is a deterministic MOCK unless you run `--judge real`.

## What is here
| File | What it does |
| --- | --- |
| `judge_schema.py` | Pydantic `JudgeVerdict` (3 scores 1-5, unsupported sentence indices checked against the answer, rationale), `PairwiseVerdict`, judge card and thresholds |
| `judge.py` | rubric prompt (zero-shot / few-shot), MOCK judge with planted biases, `Judge` (validate, repair once, fail closed), Day 50 rule checks per answer, Cohen's kappa, confusion matrix, bootstrap CI |
| `variants.py` | eval set: Day 50 answers + 8 controlled variants with known truth, 2 simulated annotators + adjudication |
| `day51_judge_eval.py` | the experiment, 13 sections (see the top of the file) |
| `tests/test_judge.py` | unit tests + regression floors (`judge_thresholds.json`) |
| `export_for_snowflake.py` | writes `day51_judge_items.csv` (prompts + labels) for the Snowflake reference |
| `snowflake_cortex_judge_note.md` | AI_COMPLETE as the judge, kappa in SQL (reference, NOT run) |
| Day 41-50 files | generator, chunker, retrieval pipeline, grounded answer step, reused unchanged |

## Run
```bash
pip install -r requirements.txt
python queries50.py
python day51_judge_eval.py --fast      # numpy only, about 1 minute
python day51_judge_eval.py             # + MiniLM retrieval and the local NLI rule check (sentence-transformers), a few minutes on CPU
pytest -q
```

## My results (fill in)
- Rules vs labels, overall kappa (overlap only / overlap + NLI): ____ / ____
- Judge zero-shot vs few-shot, overall kappa: ____ / ____
- First-position win on equal pairs (zero / few): ____ / ____
- Cheapest strategy I would ship, and why: ________
