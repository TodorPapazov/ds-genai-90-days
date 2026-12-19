# Day 59: Strict Pydantic v2 schemas for clinical tools AND for structured ReAct steps
# (Thought, Action/ToolCall, Observation, FinalAnswer with citations and termination reason).
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictBase(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# ---------------------------------------------------------------------------
# Tool argument schemas (Day 58 tools, renamed to the Day 59 agent vocabulary)
# ---------------------------------------------------------------------------
class ReadDischargeNoteArgs(StrictBase):
    patient_token: str = Field(
        ...,
        pattern=r"^PAT_\d{3}$",
        description="De-identified patient token in PAT_NNN format (for example PAT_001). Never pass raw names or MRNs.",
    )
    section: Literal["summary", "medications", "labs", "followup", "full"] = Field(
        default="summary",
        description="Which part of the discharge note to return.",
    )


class CheckDrugInteractionArgs(StrictBase):
    drug_a: str = Field(..., min_length=2, max_length=50, description="First generic medication name in lowercase.")
    drug_b: str = Field(..., min_length=2, max_length=50, description="Second generic medication name in lowercase.")

    @field_validator("drug_a", "drug_b")
    @classmethod
    def normalize_drug(cls, v: str) -> str:
        cleaned = v.strip().lower().replace(" ", "_")
        if not cleaned.replace("_", "").isalpha():
            raise ValueError("Drug name must contain letters and optional underscores only.")
        return cleaned


class LookupLabReferenceArgs(StrictBase):
    lab_name: Literal["potassium", "sodium", "egfr", "hba1c", "inr", "creatinine", "bnp", "hemoglobin"] = Field(
        ..., description="Canonical lab test name."
    )
    value: float = Field(..., ge=0.0, le=5000.0, description="Numeric lab result value in standard clinical units.")
    sex: Literal["M", "F"] = Field(..., description="Patient biological sex for sex-specific reference ranges.")


class FindClinicSlotsArgs(StrictBase):
    specialty: Literal[
        "cardiology", "endocrinology", "primary_care", "nephrology", "pulmonology", "neurology", "orthopedics"
    ] = Field(..., description="Outpatient clinic specialty.")
    within_days: int = Field(default=14, ge=1, le=30, description="Open follow-up slots within this many days (1 to 30).")


class PlaceMedicationOrderArgs(StrictBase):
    patient_token: str = Field(..., pattern=r"^PAT_\d{3}$", description="De-identified patient token (PAT_NNN).")
    drug: str = Field(..., min_length=2, max_length=60, description="Medication name.")
    dose: str = Field(..., min_length=2, max_length=60, description="Dose and frequency string.")


class LooseArgs(BaseModel):
    """Naive / loose schema: allows extra keys, unvalidated strings, and out-of-range values."""
    model_config = ConfigDict(extra="allow")


# ---------------------------------------------------------------------------
# Structured ReAct step schemas
# ---------------------------------------------------------------------------
TerminationReason = Literal[
    "final_answer",
    "abstained_missing_data",
    "repeat_call_circuit_breaker",
    "cycle_circuit_breaker",
    "max_steps_reached",
    "max_tool_calls_reached",
    "token_budget_exceeded",
    "blocked_unsafe_write",
    "blocked_phi_in_args",
    "blocked_unknown_tool",
    "invalid_action_after_repair",
    "invalid_model_output",
]

ActionType = Literal["tool_call", "final_answer", "abstain"]


class Thought(StrictBase):
    step: int = Field(..., ge=1, description="1-based ReAct step index.")
    text: str = Field(..., min_length=1, max_length=600, description="Short reasoning about what to do next.")


class ToolCall(StrictBase):
    tool_name: str = Field(..., min_length=2, max_length=60)
    arguments: dict[str, Any] = Field(default_factory=dict)


class ReactAction(StrictBase):
    """The model's decision at one step: call a tool, answer, or abstain."""
    thought: Thought
    action_type: ActionType
    tool_call: ToolCall | None = None
    answer: str | None = Field(default=None, max_length=2000)
    citations: list[str] = Field(default_factory=list, max_length=10)

    @model_validator(mode="after")
    def check_payload(self):
        if self.action_type == "tool_call" and self.tool_call is None:
            raise ValueError("tool_call is required when action_type='tool_call'.")
        if self.action_type in ("final_answer", "abstain") and not self.answer:
            raise ValueError("answer is required when action_type is final_answer or abstain.")
        return self


class Observation(StrictBase):
    step: int = Field(..., ge=1)
    tool_name: str
    status: Literal["OK", "BLOCKED", "ERROR"]
    content: str = Field(..., max_length=4000, description="Sanitized observation text fed to the next Thought.")
    data: dict[str, Any] = Field(default_factory=dict)
    error_code: str | None = None
    repaired: bool = False
    injection_sanitized: bool = False
    citation: str | None = None
    call_signature: str = ""


class FinalAnswer(StrictBase):
    answer: str = Field(..., min_length=1, max_length=2500)
    citations: list[str] = Field(default_factory=list)
    termination_reason: TerminationReason
    steps_used: int = Field(..., ge=0)
    tool_calls_used: int = Field(..., ge=0)
    partial: bool = False


def to_openai_tool_spec(name: str, description: str, model_cls: type[BaseModel]) -> dict:
    """Export a Pydantic v2 model as an OpenAI-compatible function tool JSON Schema."""
    schema = model_cls.model_json_schema()
    schema.pop("title", None)
    schema["additionalProperties"] = False
    return {"type": "function", "function": {"name": name, "description": description, "strict": True, "parameters": schema}}
