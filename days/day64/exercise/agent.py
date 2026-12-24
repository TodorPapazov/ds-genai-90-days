"""Deterministic simulated clinical agent used behind the Day 63 FastAPI endpoints.

The agent retrieves a simulated discharge note, runs a medication safety check,
and streams a grounded answer token by token. Tool latency is simulated with
asyncio sleeps so load tests stay fast, reproducible, and zero-API-key.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from clinical_data import load_patient_index
from privacy import redact_phi_text

RETRIEVE_DELAY_S = 0.006
MEDCHECK_DELAY_S = 0.005
TOKEN_DELAY_S = 0.002
SLOW_TOOL_DELAY_S = 0.320
TOOL_TIMEOUT_S = 0.060


class DownstreamToolError(RuntimeError):
    pass


class DownstreamTimeout(TimeoutError):
    pass


@dataclass
class AgentEvent:
    event: str
    data: dict[str, Any] = field(default_factory=dict)


class ClinicalAgent:
    def __init__(self) -> None:
        self.patients = load_patient_index()
        self.executions = 0  # counts real agent runs (idempotent replays do not increment)

    async def retrieve_discharge_note(self, patient_id: str, fault: str) -> dict[str, Any]:
        if fault == "slow":
            await asyncio.sleep(SLOW_TOOL_DELAY_S)
        else:
            await asyncio.sleep(RETRIEVE_DELAY_S)
        if fault == "error":
            rec = self.patients.get(patient_id, {})
            # Downstream error text accidentally echoes record details (must be scrubbed upstream).
            raise DownstreamToolError(
                f"EHR replica unavailable while fetching {patient_id} for {rec.get('patient_name', 'unknown')} "
                f"({rec.get('mrn', '')})"
            )
        rec = self.patients.get(patient_id)
        if rec is None:
            raise KeyError(patient_id)
        return rec

    async def check_medication_safety(self, rec: dict[str, Any]) -> str:
        await asyncio.sleep(MEDCHECK_DELAY_S)
        if str(rec["has_med_conflict"]).lower() == "true" or rec["has_med_conflict"] is True:
            return "Potential medication interaction or renal-dose concern flagged; pharmacist review advised."
        return "No medication interaction flagged in the simulated discharge list."

    def compose_answer(self, rec: dict[str, Any], question: str, med_check: str) -> str:
        return (
            f"Simulated summary for {rec['patient_name']} ({rec['patient_id']}, {rec['mrn']}, "
            f"DOB {rec['dob']}, Phone {rec['phone']}). Diagnosis: {rec['diagnosis']}. "
            f"Vitals: {rec['vitals']}. Medications: {rec['medications']}. Labs: {rec['labs']}. "
            f"{med_check} Readmission risk {rec['readmission_risk']}; follow-up within "
            f"{rec['followup_days']} days. Question addressed: {question.strip()} "
            f"This is decision support only; a licensed clinician must confirm."
        )

    async def run(
        self,
        patient_id: str,
        question: str,
        fault: str,
        *,
        hardened: bool,
        breaker: Any,
        on_tool: Any = None,
    ) -> AsyncIterator[AgentEvent]:
        """Yield structured events: status, tool_call, token*, final (or raise)."""
        self.executions += 1
        yield AgentEvent("status", {"stage": "accepted", "patient_id": patient_id})

        tool = "retrieve_discharge_note"
        if hardened and not breaker.allow(tool):
            if on_tool:
                on_tool(tool, "circuit_open", 0.0)
            yield AgentEvent("tool_call", {"tool": tool, "status": "circuit_open"})
            yield AgentEvent("final", self._abstain(patient_id, "circuit_open"))
            return

        yield AgentEvent("tool_call", {"tool": tool, "status": "started"})
        t0 = asyncio.get_running_loop().time()
        try:
            if hardened:
                rec = await asyncio.wait_for(self.retrieve_discharge_note(patient_id, fault), TOOL_TIMEOUT_S)
            else:
                rec = await self.retrieve_discharge_note(patient_id, fault)
        except asyncio.TimeoutError:
            if on_tool:
                on_tool(tool, "timeout", (asyncio.get_running_loop().time() - t0) * 1000)
            breaker.record_failure(tool)
            yield AgentEvent("tool_call", {"tool": tool, "status": "timeout"})
            yield AgentEvent("final", self._abstain(patient_id, "downstream_timeout"))
            return
        except DownstreamToolError:
            if on_tool:
                on_tool(tool, "error", (asyncio.get_running_loop().time() - t0) * 1000)
            if not hardened:
                raise
            breaker.record_failure(tool)
            yield AgentEvent("tool_call", {"tool": tool, "status": "error"})
            yield AgentEvent("final", self._abstain(patient_id, "downstream_error"))
            return
        if hardened:
            breaker.record_success(tool)
        if on_tool:
            on_tool(tool, "ok", (asyncio.get_running_loop().time() - t0) * 1000)
        yield AgentEvent("tool_call", {"tool": tool, "status": "ok"})

        med_tool = "check_medication_safety"
        yield AgentEvent("tool_call", {"tool": med_tool, "status": "started"})
        med_check = await self.check_medication_safety(rec)
        if on_tool:
            on_tool(med_tool, "ok", MEDCHECK_DELAY_S * 1000)
        yield AgentEvent("tool_call", {"tool": med_tool, "status": "ok"})

        answer = self.compose_answer(rec, question, med_check)
        if hardened:
            answer = redact_phi_text(answer)
        words = answer.split(" ")
        pieces = [" ".join(words[i:i + 6]) for i in range(0, len(words), 6)]
        for idx, piece in enumerate(pieces):
            await asyncio.sleep(TOKEN_DELAY_S)
            suffix = " " if idx < len(pieces) - 1 else ""
            yield AgentEvent("token", {"text": piece + suffix})
        yield AgentEvent(
            "final",
            {
                "patient_id": patient_id,
                "answer": answer,
                "citations": [{"source": "simulated_discharge_note", "patient_id": patient_id}],
                "tools_called": [tool, med_tool],
                "abstained": False,
            },
        )

    @staticmethod
    def _abstain(patient_id: str, reason: str) -> dict[str, Any]:
        return {
            "patient_id": patient_id,
            "answer": (
                f"Unable to retrieve the simulated record for {patient_id} safely ({reason}). "
                "No clinical conclusion is provided; please escalate to the covering clinician."
            ),
            "citations": [],
            "tools_called": ["retrieve_discharge_note"],
            "abstained": True,
            "abstain_reason": reason,
        }
