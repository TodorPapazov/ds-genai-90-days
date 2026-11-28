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
