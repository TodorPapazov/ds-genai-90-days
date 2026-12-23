"""Pydantic v2 request/response contracts for the Day 63 clinical agent API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

FaultMode = Literal["none", "slow", "error"]


class ClinicalQueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    patient_id: str = Field(pattern=r"^PAT_\d{3}$", examples=["PAT_001"])
    question: str = Field(min_length=3, max_length=1500)
    simulate_fault: FaultMode = "none"


class Citation(BaseModel):
    source: str
    patient_id: str


class ClinicalQueryResponse(BaseModel):
    request_id: str
    patient_id: str
    answer: str
    citations: list[Citation]
    tools_called: list[str]
    abstained: bool
    phi_redacted: bool
    idempotent_replay: bool = False
    latency_ms: float
    caller: str


class ErrorBody(BaseModel):
    request_id: str
    error: str
    detail: str
    retry_after_s: float | None = None


class HealthResponse(BaseModel):
    status: str
    mode: str


class ReadyResponse(BaseModel):
    status: str
    mode: str
    dependencies: dict[str, str]
    circuit_breakers: dict[str, str]
    in_flight: int
    max_concurrency: int
