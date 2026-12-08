# Day 53: LLM safety basics (PHI de-identification before the prompt, prompt injection hidden in retrieved chunks)

All data is SIMULATED (Day 46 notes plus invented identifiers and planted attacks from `phi_sim.py` and `injection.py`). No real patients. The LLM is a deterministic MOCK whose obedience to injected text is PLANTED (`injection.OBEY`). De-identification, detectors, output checks, retrieval and the vault are real code measured on your machine.

## What is here
| File | What it does |
| --- | --- |
| `phi_sim.py` | adds invented names, MRNs, dates, phones, addresses, emails, SSN-like numbers, member ids, ages over 89 to the 80 notes, with character labels; notes 61-80 use unseen formats |
| `deid.py` | regex + name rules + propagation + optional spaCy NER, span merge, `Vault` (consistent tokens, date shift, 90+), `pseudonymize()`, `reidentify()`, `evaluate()` |
| `injection.py` | 12 planted attacks (5 goals, seen and unseen), command-like clinical sentences, rules, TF-IDF classifier, MOCK LLM-judge, plain vs defended prompt, `MockVulnerableLLM`, `output_checks()` |
| `safety_schema.py` | Pydantic `SafeAnswer` (with tool_calls), `OutputVerdict`, metrics, `SafetyThresholds`, `SafetyCard` |
| `day53_safety_eval.py` | the experiment, 8 sections (see the top of the file) |
| `tests/test_safety.py` | unit tests + regression floors (`safety_thresholds.json`) |
| `export_for_snowflake.py` | writes `day53_notes_phi.csv` (simulated, git-ignored) for the Snowflake reference |
| `snowflake_phi_safety_note.md` | masking policies, AI_REDACT, delimited AI_COMPLETE with guardrails, SQL output checks (reference, NOT run) |
| Day 41-52 files | notes, Day 50 questions, chunker, BM25 tokens, query transforms, LLM client, grounded answer step and schema, reused unchanged |

## Run
```bash
pip install -r requirements.txt
python day53_safety_eval.py --fast      # rules only, about 20 seconds
python -m spacy download en_core_web_sm # optional NER layer
python day53_safety_eval.py             # + spaCy NER, about 40 seconds
pytest -q
```

## Commit
```bash
cd ~/ds-genai-90-days
mkdir -p day53        # copy the exercise files, including tests/, .gitignore and safety_thresholds.json
cd day53 && pip install -r requirements.txt
python day53_safety_eval.py && pytest -q && cd ..
git status            # check: no day53_notes_phi.csv, vault_*.json, .env or keys
git add day53
git commit -m "Day 53: LLM safety basics: PHI de-identification with a vault and date shift, prompt injection detectors, delimiting, output checks, regression tests"
git push
```

## My results (fill in)
- De-identification recall DEV / SHIFT, and the type that failed on SHIFT: ____ / ____ / ____
- Prompts with a raw identifier, raw vs de-identified: ____ / ____
- Attack success rate plain vs shipped, and which layer is measured vs assumed: ____ / ____ / ________
- The safety check I would add first to my own LLM work, and why: ________
