# Day 43: structured output with JSON Schema, Pydantic validation and prompt regression tests

Day 41 got JSON out of simulated discharge notes. Day 42 measured prompt versions on a test set. Today you make the output **trustworthy enough to load into a table**: one Pydantic v2 model is the contract, its JSON Schema goes to the API as `response_format`, every reply is validated, a failed reply is retried with the exact errors, and a **pytest golden set** catches a prompt edit that silently breaks a field.

All data is SIMULATED: the 36 Day 42 notes plus 4 new edge cases (three medications, no medications, "2 months", no age stated). No real patients. Do not send real patient notes to any API from a personal account; at work that needs your employer's approval and, for an outside provider, a signed BAA.

What ran where: on the lesson box everything ran in **mock mode** (no key exists there, no real API or model was called). The mock in `schema_mock.py` is a **scripted** stand-in: without a schema it breaks the JSON in fixed, listed ways (code fence, age as a string, follow-up days as text, a missing key, an extra key); with a schema the shape is always right but 1 note in 8 gets a cross-field slip. Its numbers show how validation, retries and regression tests work. They are **not** real model quality. The real-API path (request body with `response_format` json_schema strict, Bearer header, message roles) was checked only against a local fake server; that is a plumbing test, not a model result.

## Files

- `llm_client.py`: copied unchanged from Day 41 (`RealClient`, `MockClient`, `chat_with_retries`, `cost_usd`)
- `discharge_notes.csv`, `prompt_test_set.csv`, `test_labels.csv`: Day 41 and Day 42 inputs
- `build_golden_set.py`: writes `golden_set.jsonl` (40 notes, 8 graded fields incl. `age` and `medications`)
- `schema.py`: `DischargeExtract` (Pydantic v2, strict, extra keys forbidden, validators, computed `risk_flags`), `json_schema()`, `response_format()`
- `extract_prompts.py`: prompt `v43` (Day 42 v3 style, 8 keys) and `v43_short` (rule 5, unit conversion, deleted on purpose)
- `schema_mock.py`: `SchemaAwareMock`, the scripted offline stand-in (not a model)
- `extractor.py`: `extract()` with three modes: `prompt_only`, `prompt_retry`, `schema_retry`
- `day43_structured_eval.py`: runs the golden set, prints validity, attempts, per-field accuracy, cost, and the regression view
- `tests/test_schema.py`, `tests/test_golden.py`, `tests/conftest.py`, `pytest.ini`, `golden_baseline.json`: the regression suite
- `cortex_structured_note.md`: the same schema in AI_COMPLETE `response_format` (Day 37 reference, not run)
- `requirements.txt`, `.env.example`, `.gitignore`, `run_output.txt` (the mock-mode output from the lesson box)

## Steps (60-90 minutes)

- [ ] `pip install -r requirements.txt` in your conda env (pydantic 2, jsonschema, pytest), copy the files into `day43/`, run `python build_golden_set.py` (40 notes)
- [ ] `python schema.py`: read the JSON Schema. Why is every key `required`, and how is "missing" expressed instead?
- [ ] Read `schema.py`: find `strict=True`, `extra="forbid"`, the label `Literal`, the two `field_validator`s, the `model_validator` and `risk_flags`
- [ ] `pytest tests/test_schema.py -v`: 14 contract tests, no API calls. Read `test_schema_alone_misses_cross_field_rule`
- [ ] `python day43_structured_eval.py --mock --show 12`: the same note fails differently in each mode; watch the retry fix it
- [ ] `python day43_structured_eval.py --mock`: compare first-try valid, final valid, average attempts, accuracy and cost per mode
- [ ] `python day43_structured_eval.py --mock --modes schema_retry --prompts v43 v43_short`: 40/40 still valid, 10 values broken
- [ ] `pytest`: 57 passed. Then `PROMPT_VERSION=v43_short pytest -q --tb=line`: the golden tests name every broken note
- [ ] Your turn: add a golden case 41 (for example "follow up in 10 days with the heart clinic") and a validator rule; rerun `pytest`
- [ ] Optional, real API: `python day43_structured_eval.py --modes schema_retry` (3 notes), then `RUN_REAL_LLM=1 GOLDEN_LIMIT=10 pytest`
- [ ] Read `cortex_structured_note.md` (the same contract in AI_COMPLETE, Day 37)
- [ ] Fill in "My results", check `git status` (no .env, no results files), then commit and push

Lesson-box results (MOCK, scripted, not a model), 40 golden notes:

| mode | first try valid | final valid | avg attempts | all 8 fields right | input tokens | cost |
|---|---|---|---|---|---|---|
| prompt only, 1 try | 0.47 | 0.47 | 1.00 | 0.55 | 28,948 | $0.0417 |
| prompt + Pydantic retry | 0.47 | 1.00 | 1.52 | 1.00 | 46,892 | $0.0671 |
| JSON schema + Pydantic retry | 0.90 | 1.00 | 1.10 | 1.00 | 49,371 | $0.0677 |

Regression check: `v43` to `v43_short` (schema + retry): 0 fixed, 10 broken, all on `followup_days`, while 40/40 outputs still pass validation. `pytest`: 57 passed on `v43`; 11 failed on `v43_short` (10 golden notes + the accuracy floor).

## Real API (optional)

Same setup as Day 41: the key lives in `LLM_API_KEY` (or `XAI_API_KEY`) in your conda env, never in a file in git. Defaults point at xAI (`https://api.x.ai/v1`, model `grok-4.3`); `response_format` uses the OpenAI-compatible shape `{"type": "json_schema", "json_schema": {"name": ..., "strict": true, "schema": ...}}` (xAI structured outputs docs, checked Nov 28, 2026). Providers support a subset of JSON Schema; if yours rejects a keyword, simplify the schema and keep the rule in Pydantic. Expect a real model to fail a few golden notes: for each one, decide whether the prompt, the schema or the golden label is wrong, and write it down. Then set the floors in `golden_baseline.json` to what you accept.

## My results (fill in)

- Model ___ ; notes ___
- schema + retry real: first try valid ___ , final valid ___ , avg attempts ___ , all 8 right ___ , cost $ ___
- Golden notes that failed and why: ___
- My new golden case and validator: ___
- One surprise: ___

## Commit (your own repo)

```bash
cd ~/ds-genai-90-days
mkdir -p day43        # copy the exercise files, including tests/, .gitignore and .env.example, into day43/
cd day43 && python build_golden_set.py && python day43_structured_eval.py --mock && pytest && cd ..
git status            # check: no .env, no keys, no results_structured.csv / run_summary.json
git add day43
git commit -m "Day 43: structured output with JSON Schema, Pydantic validation, retry on validation failure, and a pytest golden regression suite"
git push
```
