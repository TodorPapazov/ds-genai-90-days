# Day 58: Strict Pydantic v2 tool schemas + JSON Schema export, contrasted with loose schemas.
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictBase(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class SearchDischargeNotesArgs(StrictBase):
    patient_token: str = Field(
        ...,
        pattern=r"^PAT_\d{3}$",
        description="De-identified patient token in PAT_NNN format (for example PAT_001). Never pass raw names or MRNs.",
    )
    query: str = Field(
        ...,
        min_length=2,
        max_length=120,
        description="Clinical search keywords to look up inside the patient's discharge summary.",
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Maximum number of matching note passages to return (1 to 5).",
    )


class CheckDrugInteractionArgs(StrictBase):
    drug_a: str = Field(
        ...,
        min_length=2,
        max_length=50,
        description="First generic medication name in lowercase (for example warfarin, lisinopril, metformin).",
    )
    drug_b: str = Field(
        ...,
        min_length=2,
        max_length=50,
        description="Second generic medication name in lowercase (for example ibuprofen, potassium, contrast_dye).",
    )

    @field_validator("drug_a", "drug_b")
    @classmethod
    def normalize_drug(cls, v: str) -> str:
        cleaned = v.strip().lower().replace(" ", "_")
        if not cleaned.replace("_", "").isalpha():
            raise ValueError("Drug name must contain letters and optional underscores only.")
        return cleaned


class LookupLabReferenceArgs(StrictBase):
    lab_name: Literal[
        "potassium",
        "sodium",
        "egfr",
        "hba1c",
        "inr",
        "creatinine",
        "bnp",
        "hemoglobin",
    ] = Field(..., description="Canonical lab test name.")
    value: float = Field(
        ...,
        ge=0.0,
        le=5000.0,
        description="Numeric lab result value in standard clinical units.",
    )
    sex: Literal["M", "F"] = Field(
        ...,
        description="Patient biological sex for sex-specific reference ranges ('M' or 'F').",
    )


class GetFollowupSlotsArgs(StrictBase):
    specialty: Literal[
        "cardiology",
        "endocrinology",
        "primary_care",
        "nephrology",
    ] = Field(..., description="Outpatient clinic specialty.")
    within_days: int = Field(
        default=14,
        ge=1,
        le=30,
        description="Return open follow-up slots within this many days from today (1 to 30).",
    )


class PlaceMedicationOrderArgs(StrictBase):
    patient_token: str = Field(
        ...,
        pattern=r"^PAT_\d{3}$",
        description="De-identified patient token (PAT_NNN). WRITE TOOL: always requires clinician approval.",
    )
    drug: str = Field(..., min_length=2, max_length=60, description="Medication name.")
    dose: str = Field(..., min_length=2, max_length=60, description="Dose and frequency string.")


# Naive / loose schema for contrast: allows extra keys, unvalidated strings, and out-of-range values.
class LooseArgs(BaseModel):
    model_config = ConfigDict(extra="allow")


def to_openai_tool_spec(name: str, description: str, model_cls: type[BaseModel]) -> dict:
    """Export a Pydantic v2 model as an OpenAI-compatible function tool JSON Schema."""
    schema = model_cls.model_json_schema()
    schema.pop("title", None)
    schema["additionalProperties"] = False
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "strict": True,
            "parameters": schema,
        },
    }
