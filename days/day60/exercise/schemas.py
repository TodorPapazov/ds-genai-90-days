# Day 60: Strict Pydantic v2 schemas for agent state, memory tiers, HITL approval requests, and resume decisions.
from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TurnMessage(StrictModel):
    role: Literal["user", "assistant", "tool"]
    content: str
    token_estimate: int = Field(ge=1)
    timestamp: str


class ClinicalWorkingSummary(StrictModel):
    patient_token: Optional[str] = None
    note_id: Optional[str] = None
    diagnosis: Optional[str] = None
    index_medication: Optional[str] = None
    potassium: Optional[float] = None
    specialty: Optional[str] = None
    baseline_risk: Optional[str] = None
    open_risks: list[str] = Field(default_factory=list)
    evidence_citations: list[str] = Field(default_factory=list)


class ApprovalRequest(StrictModel):
    checkpoint_id: str
    thread_id: str
    action: Literal["queue_followup_outreach", "flag_high_risk_readmission"]
    redacted_args: dict
    clinical_evidence: list[str]
    risk_tier: Literal["medium", "high", "critical"]
    idempotency_key: str
    created_at: str


class AgentState(StrictModel):
    thread_id: str
    checkpoint_id: str
    step: int = Field(ge=0)
    status: Literal["running", "paused_for_approval", "completed", "rejected"]
    clinician_id: str
    turns: list[TurnMessage] = Field(default_factory=list)
    token_budget: int = Field(default=320, ge=64)
    tokens_used: int = Field(default=0, ge=0)
    pruned_turns: int = Field(default=0, ge=0)
    working_summary: ClinicalWorkingSummary = Field(default_factory=ClinicalWorkingSummary)
    pending_approval: Optional[ApprovalRequest] = None
    executed_idempotency_keys: list[str] = Field(default_factory=list)
    final_answer: str = ""


class LongTermMemoryItem(StrictModel):
    memory_id: str
    clinician_id: str
    namespace: Literal["preferences", "department_rules", "followup_checklists"]
    mem_key: str = Field(min_length=2, max_length=64)
    mem_value: str = Field(min_length=2, max_length=300)
    ttl_days: int = Field(default=90, ge=1, le=365)
    created_at: str
    expires_at: str


class ReadDischargeNoteArgs(StrictModel):
    patient_token: str = Field(pattern=r"^PAT_\d{3}$")


class CheckDrugInteractionArgs(StrictModel):
    drug_a: str = Field(min_length=2, max_length=40)
    drug_b: str = Field(min_length=2, max_length=40)


class QueueFollowupOutreachArgs(StrictModel):
    patient_token: str = Field(pattern=r"^PAT_\d{3}$")
    specialty: Literal[
        "cardiology",
        "pulmonology",
        "primary_care",
        "endocrinology",
        "infectious_disease",
        "care_management",
    ]
    channel: Literal["portal", "phone_clinic_line", "care_navigator"]
    urgency: Literal["routine", "urgent_48h", "same_day"]
    checklist_note: str = Field(min_length=5, max_length=240)


class FlagHighRiskReadmissionArgs(StrictModel):
    patient_token: str = Field(pattern=r"^PAT_\d{3}$")
    risk_tier: Literal["moderate", "high", "critical"]
    reason: str = Field(min_length=8, max_length=240)
    recommended_intervention: str = Field(min_length=5, max_length=200)


class ResumeDecision(StrictModel):
    decision: Literal["approve", "edit", "reject"]
    reviewer_id: str = Field(min_length=3, max_length=40)
    edited_args: Optional[dict] = None
    reason: str = Field(default="", max_length=240)


WRITE_ARG_SCHEMAS = {
    "queue_followup_outreach": QueueFollowupOutreachArgs,
    "flag_high_risk_readmission": FlagHighRiskReadmissionArgs,
}
