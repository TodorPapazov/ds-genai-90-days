# Day 56: RAG evaluation with Ragas on the Day 55 LangChain / LlamaIndex pipelines, checked against your own evaluation set

Day 55 rebuilt the safe RAG in two frameworks. Today you score those pipelines with Ragas, the evaluation framework
most RAG tutorials use: faithfulness, context precision, context recall and answer relevancy. The real ragas 0.4.4
metric code runs with a MOCK judge (deterministic rules, NOT a language model), so everything works offline on the same
80 SIMULATED discharge summaries and 162 Day 50 questions. No real patients, no API key, no Snowflake connection used.

## The four metrics

| Metric | Asks | Needs | Formula |
| --- | --- | --- | --- |
| faithfulness | are the answer's claims supported by the retrieved chunks? | question, answer, contexts | supported statements / all statements |
| context precision (with reference) | were the useful chunks ranked near the top? | question, contexts, reference | average precision of 0/1 verdicts in rank order |
| context recall | is the labeled answer covered by the chunks? | question, contexts, reference | attributed reference statements / all |
| answer relevancy | does the answer address the question? | question, answer | mean cosine(question, questions generated from the answer); 0 if noncommittal |

## Quick start

```bash
pip install -r requirements.txt
python explain.py "Who was sent to lung rehab several days a week after discharge?"
python explain.py "Who was sent to lung rehab several days a week after discharge?" --perturb invented
python rag_eval.py --fast       # about 1.5 minutes: 4 BM25 pipelines, rules-only de-identification
python rag_eval.py              # about 3.5 minutes: adds the tutorial-defaults pipelines (spaCy NER, MiniLM)
pytest -q
```

Real judge (optional, not run on the lesson box): put the key in `LLM_API_KEY` or `XAI_API_KEY` (environment only,
never in a file), optionally `LLM_BASE_URL` and `JUDGE_MODEL`, then `python rag_eval.py --fast --judge real --limit 10`.
Start small: the full mock run estimates about 8,800 judge input tokens per sample.

## Files

| File | What it does |
| --- | --- |
| `ragas_style.py` | the four Ragas formulas by hand (no ragas import), ID-based precision / recall, and `MockJudgeCore` (the judge steps as rules) |
| `ragas_mock.py` | `MockRagasJudge` (ragas `InstructorBaseRagasLLM` interface), `MiniLMEmbeddings` (ragas embeddings), `get_ragas_llm("real")` via `llm_factory`, scoring helpers |
| `rag_eval.py` | builds Ragas samples from 6 pipelines x 162 questions, scores them with ragas and by hand, compares with your labels, perturbs answers, estimates judge cost; writes `ragas_card.json`, `ragas_scores.csv` |
| `explain.py` | one question through all four metrics with every judge verdict printed |
| `tests/test_ragas_eval.py` | formulas, library == hand, NaN on abstention, sensitivity, agreement with labels, no real call without a key, judge payload PHI, floors |
| `snowflake_ai_observability_note.md` | Snowflake AI Observability (TruLens + Cortex judge) as the in-warehouse version (reference, NOT run) |
| Day 41-55 files | notes, questions, chunker, BM25, de-identification, injection defenses, `rag.py`, `lc_rag.py`, `li_rag.py`, `compare.py`, reused unchanged |

## Notes

- ragas 0.4 "collections" metrics call `llm.agenerate(prompt, PydanticModel)`; any object with that interface works as
  a judge, which is how the mock plugs in. Legacy `ragas.evaluate()` metrics are being deprecated (removal planned for 1.0).
- A sample with no statements (an abstention) gets NaN faithfulness and drops out of the mean. Keep your abstention metric.
- The judge sees the de-identified question, chunks, answer and reference (pseudonymized with the note's vault).

## My results
(fill in after your run: where Ragas agreed with your labels, one judge miss you found, one thing Ragas could not see)
