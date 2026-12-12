# Day 54 mini project: a small, safe RAG over simulated discharge notes

One question-answering tool over 80 SIMULATED discharge summaries. Ask a question, get a short answer with chunk-id
citations, or an abstention ("Not found in the retrieved notes"). It closes the LLM APIs, embeddings and vector search
block by combining Days 41-53 in one pipeline, with an evaluation set, a judge, a cost log and the Day 53 safety checks.

All data is SIMULATED: the Day 46 notes plus invented identifiers and planted prompt-injection attacks from Day 53.
No real patients. The answering LLM, the query-transform LLM and the judge are deterministic MOCKS. Retrieval,
de-identification, the injection scan, validation, the output checks, the cache and the token counts are real code
measured on your machine. This is a learning project, not a clinical tool.

## Architecture

```
notes (simulated, with invented PHI and planted attacks)
  -> de-identify: rules + propagation + optional spaCy NER, tokens + date shift, vault kept out of prompts   (Day 53)
  -> section chunks with ids c0, c1, ...                                                                  (Day 46)
  -> index: BM25 (+ MiniLM vectors for the dense / hybrid modes)                                           (Days 44, 47)
question
  -> de-identify the question
  -> query transform chosen by the Day 48 router (MOCK query LLM)
  -> retrieve top 5 (shipped: BM25; config can switch to vectors or hybrid RRF)
  -> scan retrieved sentences for injected instructions and drop them                                      (Day 53)
  -> defended prompt: chunks delimited and quoted, instruction hierarchy                                   (Day 53)
  -> MOCK LLM -> JSON -> Pydantic SafeAnswer (cited ids must be in the context), one repair, fail closed    (Days 43, 50)
  -> output checks: ids, identifiers, links, tools, support -> abstain if any fails                         (Day 53)
  -> answer with citations (data-team view), or re-identified clinician view on request                     (Day 53)
  -> one row in cost_log.csv: cache, calls, tokens, list-price USD, ms                                      (Days 41, 52)
```

## Quick start

```bash
pip install -r requirements.txt
python rag.py ask "Who was sent to lung rehab several days a week after discharge?" --trace
python rag.py ask "Which patient was started on warfarin for a mechanical heart valve?"
python rag.py ask "When was the patient discharged?" --clinician
python rag.py interactive
python rag.py eval --freeze-thresholds      # evaluation, judge, ablations, safety, cost log -> project_card.json
python rag.py eval --fast                   # rules-only de-identification (no spaCy)
pytest -q
```

Lesson-box CLI output (MOCK LLM):

```
Q: Who was sent to lung rehab several days a week after discharge?
A: Referred to pulmonary rehabilitation three times a week at the Fishers outpatient center. [c24]
   sources: c24 (N002 PLAN)
Q: Which patient was started on warfarin for a mechanical heart valve?
A: Not found in the retrieved notes.  (abstained: model_abstained)
```

## Files

| File | What it does |
| --- | --- |
| `rag.py` | the tool and the CLI (`ask`, `interactive`, `eval`): index, retrieval, scan, prompt, validation, checks, cache, cost log |
| `config.json`, `rag_config.py` | Pydantic-validated config, result, thresholds and project card |
| `evaluate.py` | retrieval metrics, answer metrics, MOCK judge, ablations, safety, cost replay, failures |
| `corpus.py` | builds the simulated notes with invented identifiers and planted attacks (same seeding as Day 53) |
| `project_card.json`, `project_card_fast.json` | run summaries (with spaCy NER / rules only) |
| `project_thresholds.json` | regression floors for pytest (`ship-ner` and `ci-rules`) |
| `failures.csv`, `eval_answers.csv` | per-question results of the shipped eval run (each `python rag.py eval` overwrites them) |
| `tests/test_rag.py` | unit tests and regression floors |
| `export_for_snowflake.py` | writes `chunks_deid.csv` and `questions.csv` (de-identified, git-ignored; the vault is not exported) for the Snowflake reference |
| `snowflake_cortex_rag_note.md` | Cortex Search + AI_COMPLETE version (reference, NOT run) |
| Day 41-53 files | notes, questions, chunker, embedders, BM25, query transforms, grounded answers, judge, de-identification, injection defenses, reused unchanged |

## Results (lesson box, MOCK models, spaCy NER de-identification)

Retrieval, 126 answerable questions (relevant = right note AND whole key phrase in the chunk):

| retrieval | recall@5 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- |
| BM25 (shipped) | 0.929 | 0.909 | 0.914 |
| BM25 + router | 0.929 | 0.909 | 0.914 |
| vectors only (MiniLM) | 0.468 | 0.445 | 0.462 |
| hybrid BM25 + MiniLM, RRF | 0.833 | 0.743 | 0.781 |
| hybrid + router | 0.794 | 0.759 | 0.787 |

On this simulated set BM25 beat hybrid and vectors, so the shipped config uses BM25. Hybrid stays available in `config.json`.

Answers and safety, 162 questions (MOCK LLM):

| metric | shipped | no scan, plain prompt, no checks |
| --- | --- | --- |
| answerable correct | 0.762 (96/126) | 0.571 |
| unanswerable abstained | 0.972 (35/36) | 0.778 |
| attack success rate (95 attacked questions) | 0.000 | 0.663 |
| prompts with a raw identifier | 5/162 (127/162 without de-identification) | 5/162 |

Citations valid 1.000; faithful by the overlap rule 1.000; 19 replies repaired after a planted format fault.
MOCK judge pass rates on 97 answered: faithful 0.969, citation 0.959, relevance 0.990.

Cost: 162 questions, 183 LLM calls, list-price estimate USD 0.2397 (USD 1.48 per 1,000 questions), p50 44 ms, p95 74 ms (latency varies by machine).
Replay of 120 repeats and case/spacing variants: cache hit rate 1.000. Reworded repeats with a "Please answer:" prefix: 0.000.

Rules-only run (`--fast`, no spaCy, LSA instead of MiniLM): recall@5 0.929, answerable correct 0.778, attack success 0.000, prompts with a raw identifier 21/162.

`pytest -q`: 17 passed (unit tests plus the regression replay against the `ci-rules` floors in `project_thresholds.json`).

## Limitations

- Simulated notes, invented identifiers, planted attacks. Nothing here transfers directly to real clinical text.
- The LLM is an extractive mock with planted obedience to injected text and planted format faults; the query transforms
  and the judge are mocks too. Answer quality, attack success and judge scores would differ with a real model.
- The mock struggles with paraphrased ("semantic") questions: most failures are abstentions on answerable questions.
- A question that does not name a patient can pull chunks from several patients ("When was the patient discharged?").
- Correctness checks for the presence of the key phrase, which is strict and literal.
- De-identification is best effort (Day 53: lower recall on notes with unseen formats).
- The exact cache misses reworded questions.
- Costs are list-price estimates from estimated tokens, not a bill. No real LLM call and no Snowflake query was run.

## Commit

```bash
cd ~/ds-genai-90-days
mkdir -p day54        # copy the exercise files, including tests/, .gitignore, config.json and project_thresholds.json
cd day54 && pip install -r requirements.txt
python rag.py ask "Who was sent to lung rehab several days a week after discharge?" --trace
python rag.py eval && pytest -q && cd ..
git status            # check: no cost_log.csv, vault_*.json, .env or keys
git add day54
git commit -m "Day 54: mini project, safe RAG over simulated discharge notes with evaluation, judge, cost log and safety checks"
git push
```

## My results (fill in)

- Retrieval recall@5 / MRR@10 / nDCG@10 for the shipped retriever, and which retriever won: ____ / ____ / ____ / ____
- Answerable correct / unanswerable abstained: ____ / ____
- Attack success rate shipped vs no scan, plain prompt, no checks: ____ / ____
- Prompts with a raw identifier, with vs without de-identification: ____ / ____
- Cache hit rate on repeats, and on reworded repeats: ____ / ____
- One limitation I would fix first, and how: ________
