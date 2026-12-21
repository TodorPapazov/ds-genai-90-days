# Day 61: Strict Pydantic v2 handoff contracts for multi-agent clinical orchestration.
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator

SpecialistRole = Literal["triage", "medication_safety", "care_transitions"]
RiskLevel = Literal["low", "moderate", "high", "urgent"]
ReportStatus = Literal[
    "ok",
    "blocked_injection",
    "blocked_scope",
    "budget_exceeded",
    "cycle_broken",
]
SynthesisStatus = Literal[
    "completed",
    "completed_with_guard_blocks",
    "halted_budget",
    "halted_cycle",
]


class EvidenceCitation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_type: Literal["tool", "note", "guideline"]
    source_id: str = Field(min_length=2, max_length=120)
    excerpt: str = Field(min_length=3, max_length=300)


class HandoffRequest(BaseModel):
    """Strict contract passed from Clinical Supervisor to a Specialist agent."""
    model_config = ConfigDict(extra="forbid")

    handoff_id: str = Field(min_length=4, max_length=64)
    supervisor_trace_id: str = Field(min_length=4, max_length=64)
    target_specialist: SpecialistRole
    patient_token: str = Field(pattern=r"^PAT_\d{3}$")
    clinical_question: str = Field(min_length=5, max_length=400)
    minimal_context: dict[str, Any] = Field(default_factory=dict)
    delegation_depth: int = Field(ge=1, le=5)
    max_tool_calls: int = Field(default=2, ge=1, le=4)
    allowed_tools: list[str] = Field(min_length=1, max_length=4)

    @field_validator("minimal_context")
    @classmethod
    def check_context_size(cls, value: dict[str, Any]) -> dict[str, Any]:
        if len(value) > 6:
            raise ValueError("minimal_context exceeds maximum of 6 scoped fields")
        return value


class SpecialistReport(BaseModel):
    """Strict contract returned from a Specialist agent to the Clinical Supervisor."""
    model_config = ConfigDict(extra="forbid")

    handoff_id: str = Field(min_length=4, max_length=64)
    specialist: SpecialistRole
    patient_token: str = Field(pattern=r"^PAT_\d{3}$")
    risk_level: RiskLevel
    summary: str = Field(min_length=5, max_length=600)
    recommendations: list[str] = Field(min_length=1, max_length=6)
    confidence: float = Field(ge=0.0, le=1.0)
    citations: list[EvidenceCitation] = Field(default_factory=list)
    tools_called: list[str] = Field(default_factory=list)
    guard_flags: list[str] = Field(default_factory=list)
    status: ReportStatus = "ok"
    tokens_used: int = Field(ge=0, le=2000)


class ConflictRecord(BaseModel):
    """Explicit record of how the Supervisor reconciled conflicting specialist findings."""
    model_config = ConfigDict(extra="forbid")

    specialists_involved: list[SpecialistRole] = Field(min_length=2)
    conflict_type: str = Field(min_length=4, max_length=120)
    resolution_policy: str = Field(min_length=5, max_length=300)
    resolved_priority: RiskLevel


class FinalClinicalSynthesis(BaseModel):
    """Grounded final output produced by the Clinical Supervisor."""
    model_config = ConfigDict(extra="forbid")

    trace_id: str = Field(min_length=4, max_length=64)
    patient_token: str = Field(pattern=r"^PAT_\d{3}$")
    routed_specialists: list[SpecialistRole]
    overall_risk_level: RiskLevel
    synthesized_plan: str = Field(min_length=10, max_length=3000)
    specialist_reports: list[SpecialistReport]
    conflicts_resolved: list[ConflictRecord] = Field(default_factory=list)
    citations: list[EvidenceCitation] = Field(default_factory=list)
    guard_events: list[str] = Field(default_factory=list)
    handoffs_executed: int = Field(ge=0)
    total_tool_calls: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    status: SynthesisStatus = "completed"
