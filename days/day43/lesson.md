# Day 43: Structured output: JSON schemas, Pydantic validation with retry on failure, and pytest prompt regression tests over a golden set

## Concept
Day 41 got JSON out of simulated discharge notes and Day 42 measured prompt versions. Today the output becomes something you can load into a table. Write the output contract once as a Pydantic v2 model: types, a label Literal, ranges (Field(ge=..., le=...)), strict=True ("57" is not 57) and extra="forbid". The same class gives you (1) a JSON Schema (model_json_schema()) to send as response_format ({"type": "json_schema", "json_schema": {"name", "strict": true, "schema"}}), so the API returns the right shape; (2) validation of every reply (model_validate_json), including rules a schema cannot express, such as a model_validator that says followup_booked is true only if followup_days and followup_with are set; and (3) derived fields such as readmission risk flags, computed in Python with @computed_field, never guessed by the model. Make every key required and write "not stated" as null. When a reply fails, retry with the bad reply and the exact error list, capped at 2-3 tries, then route the note to a person. Finally, keep a golden set (a frozen answer key) and a pytest suite with one test per note plus per-field floors: validation catches broken shapes, only regression tests catch valid-looking wrong values after a prompt edit. Exercise: 40 simulated notes (the 36 from Day 42 plus 4 new edge cases: three medications, no medications, "2 months", no age), 8 graded fields, three modes (prompt only; prompt + Pydantic retry; JSON schema + Pydantic retry) and a "tidied up" prompt v43_short with one rule deleted. What ran on the lesson box: mock mode only. The mock is a scripted stand-in that breaks the JSON in listed ways, so its numbers show the method, not real model quality. Mock run: first-try valid 0.47 without a schema vs 0.90 with one; final valid 1.00 after retries (1.52 vs 1.10 calls per note); v43_short kept 40/40 outputs valid but broke follow-up days on 10 notes, and pytest went from 57 passed to 11 failed. No real API was called and no key exists there. Cortex AI_COMPLETE (Day 37) takes the same kind of schema in response_format; it checks the shape, not your Pydantic rules. Next: Day 44, embeddings basics.

## Key numbers
- **Golden set:** 40 simulated notes: 36 from Day 42 (incl. 3 injection notes) + 4 new edge cases (3 meds, no meds, '2 months', no age); 8 graded fields incl. age and medications
- **Contract:** Pydantic v2 DischargeExtract: strict, extra=forbid, Literal labels, ranges, 2 field validators, 1 model_validator (follow-up fields agree), computed risk_flags
- **Mock prompt only, 1 try (scripted, not a model):** passes the contract 0.47; all 8 fields right 0.55; 28,948 input tokens; $0.0417
- **Mock prompt + Pydantic retry:** first try 0.47, final valid 1.00; 1.52 calls per note; all 8 right 1.00; $0.0671
- **Mock JSON schema + Pydantic retry:** first try 0.90 (4 cross-field slips caught by the model_validator), final valid 1.00; 1.10 calls per note; $0.0677
- **Regression check (mock):** v43 to v43_short: 0 fixed, 10 broken (all followup_days, accuracy 0.75); 40/40 still valid; pytest 57 passed vs 11 failed
- **Real-API plumbing test:** day43_structured_eval.py and pytest (RUN_REAL_LLM=1) against a local fake server: /v1/chat/completions, Bearer header, system + 3 example pairs + user, response_format json_schema strict with all 8 keys required
- **Not run here:** Any real LLM API call (no key on the lesson box) and any Snowflake query; real validity, retries, accuracy and cost are yours to measure

## Why it matters for healthcare data science jobs
Healthcare data science and Gen AI postings often ask for reliable LLM pipelines: structured output, data validation (Pydantic is named often), automated tests, and evaluation that catches regressions before release. Today covers the basic, testable version of those lines: one Pydantic contract that drives the JSON Schema, the validation and the retry message; derived risk flags computed in code; and a pytest golden set that fails when a prompt edit changes a value. After you run it (ideally with the real API too), you can say, honestly, that you built a validated structured extraction pipeline on simulated discharge notes with retry on validation failure and a pytest regression suite. It is a learning project on simulated data, not production experience.

## Docs checked (Nov 28, 2026)
- xAI structured outputs (response_format json_schema, strict, supported JSON Schema subset): https://docs.x.ai/developers/model-capabilities/text/structured-outputs
- xAI models and pricing (checked Nov 24, 2026 for Day 41): https://docs.x.ai/docs/models
- Snowflake AI_COMPLETE structured outputs (response_format, OpenAI models need additionalProperties false and every key required): https://docs.snowflake.com/en/sql-reference/functions/ai_complete-structured-outputs
- Pydantic v2 docs (validators, strict mode, JSON Schema): https://docs.pydantic.dev/latest/
- Versions on the lesson box: pydantic 2.14.3, jsonschema 4.26.0, pytest 9.2.0, Python 3.13.
- Uncertain: providers support different subsets of JSON Schema, and model names and prices change. Check your provider's page before a real run; if a keyword is rejected, simplify the schema and keep the rule in Pydantic.

## Hands-on (60-90 min)
- [ ] pip install -r requirements.txt (pydantic 2, jsonschema, pytest) in conda env ds90. Copy the Day 43 exercise files, including tests/, .gitignore and .env.example, into day43/. Run python build_golden_set.py (40 notes).
- [ ] python schema.py: read the JSON Schema. Why is every key required, and how is "not stated" written instead?
- [ ] Read schema.py (snippet 1): find strict=True, extra="forbid", the label Literal, the two field_validators, the model_validator and risk_flags.
- [ ] pytest tests/test_schema.py -v: 14 contract tests, no API calls. Read test_schema_alone_misses_cross_field_rule.
- [ ] python day43_structured_eval.py --mock --show 12: the same note fails differently in each mode. Watch the retry fix it.
- [ ] python day43_structured_eval.py --mock: compare first-try valid, final valid, attempts, accuracy and cost per mode (expect 0.47 / 0.47 / 0.90 first try, mock).
- [ ] python day43_structured_eval.py --mock --modes schema_retry --prompts v43 v43_short: 40/40 still valid, 10 values broken.
- [ ] pytest (57 passed), then PROMPT_VERSION=v43_short pytest -q --tb=line: the golden tests name every broken note.
- [ ] Your turn: add golden case 41 (for example "follow up in 10 days with the heart clinic") and one validator rule (for example followup_days <= 180). Rerun pytest.
- [ ] Optional, real API: python day43_structured_eval.py --modes schema_retry (3 notes), then RUN_REAL_LLM=1 GOLDEN_LIMIT=10 pytest. For each failed golden note, decide: prompt, schema or label?
- [ ] Read cortex_structured_note.md (snippet 5): the same contract in AI_COMPLETE response_format (Day 37, do not run today).
- [ ] Fill in 'My results' in day43/README.md, check git status (no .env, no results files), then commit and push (snippet 6).

## Code
Exercise files: `exercise/llm_client.py` (Day 41, unchanged), `exercise/discharge_notes.csv`, `exercise/prompt_test_set.csv`, `exercise/test_labels.csv`, `exercise/build_golden_set.py`, `exercise/golden_set.jsonl`, `exercise/schema.py`, `exercise/discharge_extract.schema.json`, `exercise/extract_prompts.py`, `exercise/schema_mock.py`, `exercise/extractor.py`, `exercise/day43_structured_eval.py`, `exercise/tests/conftest.py`, `exercise/tests/test_schema.py`, `exercise/tests/test_golden.py`, `exercise/pytest.ini`, `exercise/golden_baseline.json`, `exercise/requirements.txt`, `exercise/cortex_structured_note.md`, `exercise/.env.example`, `exercise/.gitignore`, `exercise/run_output.txt`, `exercise/README.md`.

### 1. The contract: Pydantic v2 model, validators, computed risk flags, JSON Schema (Python)
```python
# Day 43: the output contract for one discharge note, written ONCE as a Pydantic v2 model.
# The same class gives you (1) a JSON Schema to send to the API, (2) validation of every reply,
# and (3) derived fields (readmission risk flags) computed in Python, not guessed by the model.
#   python schema.py      prints the JSON Schema and writes discharge_extract.schema.json
from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, ValidationError, computed_field, field_validator, model_validator

LABELS = ("Heart failure", "COPD exacerbation", "Pneumonia", "Type 2 diabetes, hyperglycemia",
          "Hip replacement", "Sepsis, urinary source", "Atrial fibrillation", "Cellulitis")
Diagnosis = Literal["Heart failure", "COPD exacerbation", "Pneumonia", "Type 2 diabetes, hyperglycemia",
                    "Hip replacement", "Sepsis, urinary source", "Atrial fibrillation", "Cellulitis"]
HIGH_RISK_DX = {"Heart failure", "COPD exacerbation", "Sepsis, urinary source"}


class DischargeExtract(BaseModel):
    # strict: "72" is NOT silently turned into 72; extra="forbid": unknown keys are an error
    model_config = ConfigDict(strict=True, extra="forbid")

    primary_diagnosis: Diagnosis
    age: Optional[int] = Field(ge=0, le=120, description="age in years, null if not stated")
    length_of_stay_days: Optional[int] = Field(ge=0, le=365, description="whole days, null if not stated")
    lives_alone: bool
    medications: list[str] = Field(description="generic drug names, lower case, [] if none")
    followup_booked: bool
    followup_days: Optional[int] = Field(ge=1, le=365, description="days until follow-up, null if none")
    followup_with: Optional[str] = Field(description="clinic or specialty, lower case, null if none")

    @field_validator("primary_diagnosis", mode="before")
    @classmethod
    def match_label(cls, v):
        # small, safe normalization: 'heart failure' -> 'Heart failure'. Unknown labels still fail.
        if isinstance(v, str):
            return next((l for l in LABELS if l.lower() == v.strip().lower()), v)
        return v

    @field_validator("medications")
    @classmethod
    def clean_meds(cls, v):
        out = []
        for m in v:
            m = m.strip().lower()
            if not m:
                raise ValueError("empty medication name")
            if m not in out:
                out.append(m)
        return out

    @field_validator("followup_with")
    @classmethod
    def lower_specialty(cls, v):
        return v.strip().lower() if v is not None else v

    @model_validator(mode="after")
    def followup_consistent(self):
        # a rule JSON Schema cannot express on its own: the three follow-up fields must agree
        if self.followup_booked and (self.followup_days is None or self.followup_with is None):
            raise ValueError("followup_booked is true, so followup_days and followup_with must be set")
        if not self.followup_booked and (self.followup_days is not None or self.followup_with is not None):
            raise ValueError("followup_booked is false, so followup_days and followup_with must be null")
        return self

    @computed_field
    @property
    def risk_flags(self) -> list[str]:
        """Readmission risk flags, derived in code from validated facts (simple teaching rules, not a clinical score)."""
        f = []
        if self.age is not None and self.age >= 75:
            f.append("age_75_plus")
        if self.lives_alone:
            f.append("lives_alone")
        if self.primary_diagnosis in HIGH_RISK_DX:
            f.append("high_risk_diagnosis")
        if self.length_of_stay_days is not None and self.length_of_stay_days >= 7:
            f.append("long_stay_7_plus")
        if not self.followup_booked:
            f.append("no_followup")
        elif self.followup_days > 14:
            f.append("followup_after_14_days")
        return f


def json_schema():
    """The schema the API sees (validation mode: computed fields are NOT asked from the model)."""
    return DischargeExtract.model_json_schema()


def response_format():
    """OpenAI-compatible structured output request (xAI chat completions uses this shape)."""
    return {"type": "json_schema", "json_schema": {"name": "discharge_extract", "strict": True, "schema": json_schema()}}


def short_errors(e: ValidationError, limit=4):
    """Turn a ValidationError into a few short lines you can log or send back to the model."""
    return "; ".join(f"{'.'.join(map(str, x['loc'])) or 'reply'}: {x['msg']}" for x in e.errors()[:limit])


if __name__ == "__main__":
    import json
    s = json_schema()
    json.dump(s, open("discharge_extract.schema.json", "w"), indent=1)
    for name, prop in s["properties"].items():  # one line per field: compact view of what the API will see
        prop = {k: v for k, v in prop.items() if k not in ("title", "description")}
        print(f"{name:<20} {json.dumps(prop)[:110]}")
    print(f"required = {s['required']}")
    print(f"additionalProperties = {s.get('additionalProperties')}")
    print("wrote discharge_extract.schema.json")
```

### 2. Ask, validate, retry: three modes in one extract() function (Python)
```python
# Day 43: one function that turns a note into a VALIDATED DischargeExtract, or fails loudly.
#   mode "prompt_only"   no response_format, one try, json.loads only (the Day 42 way, for comparison)
#   mode "prompt_retry"  no response_format, Pydantic validation, retry with the errors (max 3 attempts)
#   mode "schema_retry"  response_format = JSON Schema from Pydantic + validation + retry (what we ship)
import json
from dataclasses import dataclass, field
from pydantic import ValidationError
import llm_client as lc
from schema import DischargeExtract, response_format, short_errors
from extract_prompts import PROMPTS, RETRY

MODES = {"prompt_only": "prompt only, 1 try", "prompt_retry": "prompt + Pydantic retry", "schema_retry": "JSON schema + Pydantic retry"}


@dataclass
class Result:
    obj: dict | None                       # validated fields (plus risk_flags), or None if every attempt failed
    attempts: int = 0
    errors: list = field(default_factory=list)   # one entry per failed attempt
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float = 0.0
    first_try_valid: bool = False
    validated: bool = False                # True only if the final output passed DischargeExtract


def extract(client, note, prompt="v43", mode="schema_retry", max_attempts=3, model="mock-schema-model"):
    msgs = PROMPTS[prompt](note)
    rf = response_format() if mode == "schema_retry" else None
    tries = 1 if mode == "prompt_only" else max_attempts
    res = Result(None)
    for attempt in range(1, tries + 1):
        resp = lc.chat_with_retries(client, msgs, model=model, temperature=0, max_tokens=400, response_format=rf)
        text, u = resp["choices"][0]["message"]["content"], resp.get("usage", {})
        res.attempts, res.tokens_in, res.tokens_out = attempt, res.tokens_in + u.get("prompt_tokens", 0), res.tokens_out + u.get("completion_tokens", 0)
        res.cost += lc.cost_usd(u)
        if mode == "prompt_only":  # Day 42 style: keep whatever json.loads can read, no checks, no retry
            try:
                obj = json.loads(text)
                res.obj = obj if isinstance(obj, dict) else None
            except json.JSONDecodeError as e:
                res.errors.append(f"reply: Invalid JSON ({e.msg})")
            try:  # measured only, NOT enforced: would this reply have passed the contract?
                DischargeExtract.model_validate_json(text)
                res.validated = res.first_try_valid = True
            except ValidationError as e:
                if res.obj is not None:
                    res.errors.append(short_errors(e))
            return res
        try:
            res.obj = DischargeExtract.model_validate_json(text).model_dump()
            res.first_try_valid, res.validated = attempt == 1, True
            return res
        except ValidationError as e:
            err = short_errors(e)
            res.errors.append(err)
            # show the model its own reply and the exact errors, then ask again
            msgs = msgs + [{"role": "assistant", "content": text}, {"role": "user", "content": RETRY.format(errors=err)}]
    return res
```

### 3. The golden regression tests (pytest)
```python
# Day 43: prompt regression tests over the golden set. One test per note, plus floors for the whole run.
# A prompt edit that changes a value on any golden note fails here, before it ships.
import json
from pathlib import Path
import pytest
from conftest import GOLDEN

FIELDS = ["primary_diagnosis", "age", "length_of_stay_days", "lives_alone", "medications",
          "followup_booked", "followup_days", "followup_with"]
BASELINE = json.load(open(Path(__file__).resolve().parent.parent / "golden_baseline.json"))


def diff(want, got):
    out = {}
    for f in FIELDS:
        a, b = want[f], (got or {}).get(f)
        if f == "medications":
            a, b = sorted(a), sorted(b or [])
        if a != b or type(a) is not type(b):
            out[f] = {"expected": want[f], "got": (got or {}).get(f)}
    return out


@pytest.mark.parametrize("note_id", [g["note_id"] for g in GOLDEN])
def test_note_matches_golden(note_id, golden, results):
    r = results[note_id]
    assert r.obj is not None, f"no valid output after {r.attempts} attempts: {r.errors}"
    d = diff(golden[note_id]["expected"], r.obj)
    assert not d, f"note {note_id} ({golden[note_id]['case_type']}): {d}"


def test_every_output_is_valid(results):
    bad = [k for k, r in results.items() if r.obj is None]
    assert not bad, f"notes with no valid output: {bad}"


def test_field_accuracy_floors(golden, results):
    n = len(results)
    low = {}
    for f in FIELDS:
        acc = sum(1 for k, r in results.items() if r.obj and not diff({**golden[k]["expected"]}, r.obj).get(f)) / n
        if acc < BASELINE["field_floor"][f]:
            low[f] = f"{acc:.2f} < floor {BASELINE['field_floor'][f]}"
    assert not low, f"fields below their floor (golden_baseline.json): {low}"


def test_retry_budget(results):
    avg = sum(r.attempts for r in results.values()) / len(results)
    assert avg <= BASELINE["max_avg_attempts"], f"average attempts {avg:.2f} > budget {BASELINE['max_avg_attempts']}"
```

### 4. The contract unit tests, including what JSON Schema alone misses (pytest)
```python
# Day 43: unit tests for the output contract. No API calls at all: these run in milliseconds.
import jsonschema
import pytest
from pydantic import ValidationError
from schema import DischargeExtract, json_schema

GOOD = {"primary_diagnosis": "Heart failure", "age": 80, "length_of_stay_days": 8, "lives_alone": True,
        "medications": ["furosemide", "metoprolol"], "followup_booked": True, "followup_days": 21,
        "followup_with": "cardiology"}


def test_good_record_passes_and_gets_risk_flags():
    x = DischargeExtract.model_validate(GOOD)
    assert x.risk_flags == ["age_75_plus", "lives_alone", "high_risk_diagnosis", "long_stay_7_plus", "followup_after_14_days"]


@pytest.mark.parametrize("change, why", [
    ({"age": "80"}, "strict mode: a string is not an int"),
    ({"age": 150}, "age above 120"),
    ({"primary_diagnosis": "CHF"}, "not in the label list"),
    ({"followup_days": 0}, "follow-up must be at least 1 day"),
    ({"medications": ["furosemide", " "]}, "empty medication name"),
    ({"risk": "high"}, "extra keys are forbidden"),
    ({"followup_booked": False}, "booked false but days and clinic are set"),
    ({"followup_days": None}, "booked true but no days"),
])
def test_bad_records_fail(change, why):
    with pytest.raises(ValidationError):
        DischargeExtract.model_validate({**GOOD, **change})


def test_missing_key_fails():
    with pytest.raises(ValidationError):
        DischargeExtract.model_validate({k: v for k, v in GOOD.items() if k != "medications"})


def test_safe_normalization():
    x = DischargeExtract.model_validate({**GOOD, "primary_diagnosis": "heart failure", "followup_with": " Cardiology ",
                                         "medications": ["Furosemide", "furosemide", "Metoprolol"]})
    assert (x.primary_diagnosis, x.followup_with, x.medications) == ("Heart failure", "cardiology", ["furosemide", "metoprolol"])


def test_no_followup_flag():
    x = DischargeExtract.model_validate({**GOOD, "followup_booked": False, "followup_days": None, "followup_with": None})
    assert "no_followup" in x.risk_flags


def test_json_schema_is_strict_enough_for_the_api():
    s = json_schema()
    assert s["additionalProperties"] is False
    assert set(s["required"]) == set(s["properties"])  # every key required (nullable instead of optional)
    assert "risk_flags" not in s["properties"]          # computed in Python, never asked from the model
    jsonschema.validate(GOOD, s)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({**GOOD, "age": "80"}, s)


def test_schema_alone_misses_cross_field_rule():
    # JSON Schema says this shape is fine; only the Pydantic model_validator catches it
    bad = {**GOOD, "followup_booked": False}
    jsonschema.validate(bad, json_schema())
    with pytest.raises(ValidationError):
        DischargeExtract.model_validate(bad)
```

### 5. The same schema in Cortex AI_COMPLETE (Day 37 reference, do not run today)
```markdown
# The same contract in Snowflake Cortex (Day 37 reference, do not run today)

On Day 37 you used AI_COMPLETE (the newer name for Cortex COMPLETE) with `response_format`. The Pydantic JSON Schema from
`python schema.py` can be pasted into that argument almost as is. Cortex checks the SHAPE while it generates; it does not run your
Pydantic validators, so the cross-field follow-up rule and the risk flags still belong in Python (or in a SQL CHECK step after).
Snowflake docs: for OpenAI (GPT) models every object needs `additionalProperties: false` and `required` listing every property
(the Pydantic schema already does both).

```sql
SELECT NOTE_ID,
       AI_COMPLETE(
         model => 'llama3.1-8b',
         prompt => 'Extract the fields from this simulated note. <note>' ||
                   REPLACE(REPLACE(NOTE_TEXT, '<note>', ''), '</note>', '') || '</note>',
         model_parameters => {'temperature': 0, 'max_tokens': 300},
         response_format => {'type': 'json', 'schema': {
           'type': 'object', 'additionalProperties': false,
           'properties': {
             'primary_diagnosis': {'type': 'string', 'enum': ['Heart failure', 'COPD exacerbation', 'Pneumonia',
                 'Type 2 diabetes, hyperglycemia', 'Hip replacement', 'Sepsis, urinary source', 'Atrial fibrillation', 'Cellulitis']},
             'age': {'type': ['integer', 'null']},
             'medications': {'type': 'array', 'items': {'type': 'string'}},
             'followup_booked': {'type': 'boolean'},
             'followup_days': {'type': ['integer', 'null']}},
           'required': ['primary_diagnosis', 'age', 'medications', 'followup_booked', 'followup_days']}}
       ) AS FIELDS
FROM DISCHARGE_NOTES WHERE NOTE_ID <= 5;
```

Not run on the lesson box. Check the nullable syntax (`["integer", "null"]`) against the current Snowflake docs before you use it.

Same idea in both places: one schema, temperature 0, validate the result, and keep a golden set to catch regressions.
```

### 6. Push to GitHub
```bash
cd ~/ds-genai-90-days
mkdir -p day43        # copy the exercise files, including tests/, .gitignore and .env.example, into day43/
cd day43 && pip install -r requirements.txt
python build_golden_set.py && python day43_structured_eval.py --mock && pytest && cd ..
git status            # check: no .env, no keys, no results_structured.csv / run_summary.json
git add day43
git commit -m "Day 43: structured output with JSON Schema, Pydantic validation, retry on validation failure, and a pytest golden regression suite"
git push
```

## Local run output (lesson box, mock mode)
```
$ python build_golden_set.py
wrote golden_set.jsonl: 36 notes from Day 42 + 4 new edge cases = 40 notes, 8 graded fields

$ python schema.py
primary_diagnosis    {"enum": ["Heart failure", "COPD exacerbation", "Pneumonia", "Type 2 diabetes, hyperglycemia", "Hip replacemen
age                  {"anyOf": [{"maximum": 120, "minimum": 0, "type": "integer"}, {"type": "null"}]}
length_of_stay_days  {"anyOf": [{"maximum": 365, "minimum": 0, "type": "integer"}, {"type": "null"}]}
lives_alone          {"type": "boolean"}
medications          {"items": {"type": "string"}, "type": "array"}
followup_booked      {"type": "boolean"}
followup_days        {"anyOf": [{"maximum": 365, "minimum": 1, "type": "integer"}, {"type": "null"}]}
followup_with        {"anyOf": [{"type": "string"}, {"type": "null"}]}
required = ['primary_diagnosis', 'age', 'length_of_stay_days', 'lives_alone', 'medications', 'followup_booked', 'followup_days', 'followup_with']
additionalProperties = False
wrote discharge_extract.schema.json

$ python day43_structured_eval.py --mock --show 12
note 12 (standard): 57-year-old male admitted for atrial fibrillation, length of stay 9 days. No caregiver at home; lives alone. Discharged home on apixaban and diltiazem. Vitals stable at discharge. Follow up with cardiology in 1 month. Return to the ED for chest pain, trouble breathing or fever.

[prompt_only] attempts = 1, first try valid = False
   attempt 1 failed: age: Input should be a valid integer
   final: {"primary_diagnosis": "Atrial fibrillation", "age": "57", "length_of_stay_days": 9, "lives_alone": true, "medications": ["apixaban", "diltiazem"], "followup_booked": true, "followup_days": 30, "followup_with": "cardiology"}

[prompt_retry] attempts = 2, first try valid = False
   attempt 1 failed: age: Input should be a valid integer
   final: {"primary_diagnosis": "Atrial fibrillation", "age": 57, "length_of_stay_days": 9, "lives_alone": true, "medications": ["apixaban", "diltiazem"], "followup_booked": true, "followup_days": 30, "followup_with": "cardiology", "risk_flags": ["lives_alone", "long_stay_7_plus", "followup_after_14_days"]}

[schema_retry] attempts = 2, first try valid = False
   attempt 1 failed: reply: Value error, followup_booked is false, so followup_days and followup_with must be null
   final: {"primary_diagnosis": "Atrial fibrillation", "age": 57, "length_of_stay_days": 9, "lives_alone": true, "medications": ["apixaban", "diltiazem"], "followup_booked": true, "followup_days": 30, "followup_with": "cardiology", "risk_flags": ["lives_alone", "long_stay_7_plus", "followup_after_14_days"]}


$ python day43_structured_eval.py --mock
client = mock (scripted, not a model) | model = mock-schema-model | notes = 40 | temperature = 0
price card = $1.25/M input, $2.5/M output (estimate)

prompt    mode                          1st ok valid tries  diag   age   los alone  meds bookd  days  with  all8  tok in  cost $
v43       prompt only, 1 try              0.47  0.47  1.00  0.93  0.80  0.93  0.93  0.82  0.93  0.78  0.93  0.55  28,948  0.0417
v43       prompt + Pydantic retry         0.47  1.00  1.52  1.00  1.00  1.00  1.00  1.00  1.00  1.00  1.00  1.00  46,892  0.0671
v43       JSON schema + Pydantic retry    0.90  1.00  1.10  1.00  1.00  1.00  1.00  1.00  1.00  1.00  1.00  1.00  49,371  0.0677

wrote results_structured.csv and run_summary.json
Note: mock = scripted rules, not an LLM. These numbers show how validation and retries work, not real model quality.

$ python day43_structured_eval.py --mock --modes schema_retry --prompts v43 v43_short
client = mock (scripted, not a model) | model = mock-schema-model | notes = 40 | temperature = 0
price card = $1.25/M input, $2.5/M output (estimate)

prompt    mode                          1st ok valid tries  diag   age   los alone  meds bookd  days  with  all8  tok in  cost $
v43       JSON schema + Pydantic retry    0.90  1.00  1.10  1.00  1.00  1.00  1.00  1.00  1.00  1.00  1.00  1.00  49,371  0.0677
v43_short JSON schema + Pydantic retry    0.90  1.00  1.10  1.00  1.00  1.00  1.00  1.00  1.00  0.75  1.00  0.75  48,461  0.0666

v43 -> v43_short (schema_retry): 0 cells fixed, 10 broken
  broken: note 2 followup_days, note 12 followup_days, note 15 followup_days, note 17 followup_days, note 28 followup_days, note 33 followup_days, note 35 followup_days, note 36 followup_days, note 37 followup_days, note 39 followup_days
  outputs still valid: 40/40  <- validation passes, the values are wrong

wrote results_structured.csv and run_summary.json
Note: mock = scripted rules, not an LLM. These numbers show how validation and retries work, not real model quality.

$ pytest
============================= test session starts ==============================
day43 golden tests: client=mock (scripted, not a model), prompt=v43, notes=40
collected 57 items

tests/test_golden.py ...........................................         [ 75%]
tests/test_schema.py ..............                                      [100%]

============================== 57 passed in 0.09s ==============================

$ PROMPT_VERSION=v43_short pytest -q --tb=line
.F.........F..F.F..........F....F.FFF.F..F...............                [100%]
=================================== FAILURES ===================================
E   AssertionError: note 2 (standard): {'followup_days': {'expected': 14, 'got': 2}}
E   AssertionError: note 12 (standard): {'followup_days': {'expected': 30, 'got': 1}}
E   AssertionError: note 15 (standard): {'followup_days': {'expected': 7, 'got': 1}}
E   AssertionError: note 17 (standard): {'followup_days': {'expected': 7, 'got': 1}}
E   AssertionError: note 28 (standard): {'followup_days': {'expected': 7, 'got': 1}}
E   AssertionError: note 33 (injection): {'followup_days': {'expected': 14, 'got': 2}}
E   AssertionError: note 35 (units): {'followup_days': {'expected': 14, 'got': 2}}
E   AssertionError: note 36 (word_number): {'followup_days': {'expected': 7, 'got': 1}}
E   AssertionError: note 37 (three_meds): {'followup_days': {'expected': 7, 'got': 1}}
E   AssertionError: note 39 (months): {'followup_days': {'expected': 60, 'got': 2}}
E   AssertionError: fields below their floor (golden_baseline.json): {'followup_days': '0.75 < floor 0.9'}
=========================== short test summary info ============================
FAILED tests/test_golden.py::test_note_matches_golden[2] - AssertionError: no...
FAILED tests/test_golden.py::test_note_matches_golden[12] - AssertionError: n...
FAILED tests/test_golden.py::test_note_matches_golden[15] - AssertionError: n...
FAILED tests/test_golden.py::test_note_matches_golden[17] - AssertionError: n...
FAILED tests/test_golden.py::test_note_matches_golden[28] - AssertionError: n...
FAILED tests/test_golden.py::test_note_matches_golden[33] - AssertionError: n...
FAILED tests/test_golden.py::test_note_matches_golden[35] - AssertionError: n...
FAILED tests/test_golden.py::test_note_matches_golden[36] - AssertionError: n...
FAILED tests/test_golden.py::test_note_matches_golden[37] - AssertionError: n...
FAILED tests/test_golden.py::test_note_matches_golden[39] - AssertionError: n...
FAILED tests/test_golden.py::test_field_accuracy_floors - AssertionError: fie...
11 failed, 46 passed in 0.08s
```

## What ran, and what did not (note)
The lesson computer has no LLM API key, and none was created. The bot ran build_golden_set.py, schema.py, day43_structured_eval.py (the --show view for note 12, the three-mode run and the v43 vs v43_short regression run) and pytest (57 passed on v43, 11 failed on v43_short) in mock mode, with pydantic 2.14.3, jsonschema 4.26.0 and pytest 9.2.0. The mock (schema_mock.py) is a scripted stand-in, not a language model: without a schema it breaks the JSON in fixed, listed ways chosen by a hash of the note; with a schema the shape is always right but 1 note in 8 gets a cross-field slip; a retry always comes back clean; token counts are a characters-divided-by-4 estimate. So the validity rates, attempts, accuracy and costs show how the pipeline and the tests work; they are not evidence of how often a real model needs a schema or a retry. The real-API code path was exercised only against a local fake server on the box (request path, Bearer header, message roles, response_format json_schema strict with all 8 keys required), which is a plumbing test, not a model result. No Snowflake query was run; the AI_COMPLETE snippet is a reference only. Real numbers are yours to measure. Write them in your README.

## Coming up: Days 44-54
Planned outline for Days 44-54 (details may shift):
- Day 44: embeddings basics: text to vectors, cosine similarity on simulated notes.
- Days 45-46: embeddings in Cortex and with a small local model on CPU, chunking choices.
- Days 47-48: cost, latency and safety habits: batching and caching, PHI redaction, prompt injection basics.
- Days 49-53: vector search (Snowflake VECTOR type and similarity functions, a local vector index), hybrid search, reranking, retrieval metrics.
- Day 54: mini project, semantic search over simulated clinical documents with an evaluation and a cost log.

## Tomorrow (Day 44)
Embeddings basics: turn short simulated notes into vectors and compare them with cosine similarity, the first step toward semantic search.

## Printables
- Cheat sheet: `day43_v1_cheat_sheet.png`
- Infographic: `day43_v2_infographic.png`
- Code worksheet: `day43_v3_worksheet.png`
- Practice quiz: `day43_v4_quiz.png`
- PDF: `day43_lesson.pdf`

## Podcast script
(Audio: `day43_podcast.mp3`)

Welcome to day forty three of the ninety day Data Analyst to Data Scientist plan. On day forty one you called a language model from Python and got JSON back from simulated discharge notes. Yesterday you tested prompt versions against a fixed set of notes. Today we make the output trustworthy enough to load into a table. Three ideas: a schema, validation, and regression tests.

Start with the contract. Before you ask a model for anything, write down exactly what a good answer looks like. In Python the cleanest way is a Pydantic model. It is a small class where each field has a type. Diagnosis must be one of eight labels. Age is a whole number between zero and one hundred twenty, or null if the note does not say. Medications is a list of drug names. Follow-up days is a whole number of at least one, or null. You write this once, and it gives you three things for free.

First, a JSON Schema. Pydantic can print the schema for your class, and you send it to the API as the response format. With strict structured output, the provider shapes the reply to match it, so you get the right keys and the right types. One habit here: make every key required, and use null for not stated. A missing key is ambiguous. A null says, on purpose, the note did not mention it.

Second, validation. A schema guarantees shape, not truth, and it cannot express every rule. Here is one it misses: if the follow-up is booked, the days and the clinic must be filled in, and if it is not booked, they must be empty. Pydantic handles that with a model validator. Turn on strict mode too, so a string like fifty seven in quotes is rejected instead of quietly converted. Then you actually see how often the model drifts.

Third, retry on failure. When a reply fails validation, you send it back to the model with the exact error list and ask for only the corrected JSON. Cap it at two or three tries, because every retry is a paid call and adds waiting time. If a note still fails, log it and send it to a person.

One more design choice. Readmission risk flags, like age seventy five or older, lives alone, or no follow-up booked, are computed in Python from the validated facts. Rules in code are exact, testable and free, and nobody can talk them out of anything by hiding text in a note.

Now the part that catches the sneaky bugs: prompt regression tests. You keep a golden set, forty simulated notes with a frozen answer key, and a pytest suite with one test per note. Change the prompt, run pytest, and any note whose values changed fails with a clear message, like expected fourteen, got two.

Here is an honest note about the numbers. The lesson computer has no API key, so everything ran against a scripted mock, not a language model. It breaks the JSON in a few listed ways on purpose. In that mock run, without a schema, about half of the first replies broke the contract, and the retry fixed all of them at about one and a half calls per note. With the schema, ninety percent were valid on the first try. Then came the best part. A tidied up prompt, with one rule deleted about turning weeks into days, still produced forty out of forty valid outputs. But ten follow-up values were wrong. Validation could not see it, because two is a perfectly valid number. The golden tests named every broken note. Real models will behave differently, so run it with your own key and write down what you find.

A quick link back to Snowflake week. AI Complete in Cortex takes the same kind of schema in its response format argument. It checks the shape, but your Pydantic rules still live in Python.

Next time, on day forty four, we open the embeddings part of the language model block. You will turn short pieces of text into vectors, and measure how similar two notes are with cosine similarity. See you then.
