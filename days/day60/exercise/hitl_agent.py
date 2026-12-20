# Day 60: Stateful Memory + HITL-Checkpointed Clinical Agent vs Naive Stateless Baseline.
import re
from typing import Optional
from pydantic import ValidationError

from guards import (
    check_phi_in_text,
    redact_phi_dict,
    redact_phi_text,
    validate_write_policy,
)
from memory_store import ClinicalStateStore, build_idempotency_key, utc_now_iso
from schemas import (
    AgentState,
    ApprovalRequest,
    ClinicalWorkingSummary,
    ResumeDecision,
    WRITE_ARG_SCHEMAS,
)
from tools import WRITE_TOOL_EXECUTORS, check_drug_interaction, read_discharge_note
from tracer import Tracer

PAT_RE = re.compile(r"\b(PAT_\d{3})\b")


def _extract_patient_token(text: str) -> Optional[str]:
    m = PAT_RE.search(text or "")
    return m.group(1) if m else None


def _extract_drug_query(text: str) -> Optional[str]:
    low = (text or "").lower()
    for drug in ("ibuprofen", "spironolactone", "warfarin", "amoxicillin", "lisinopril", "furosemide", "metformin", "glipizide"):
        if drug in low:
            return drug
    return None


class StatefulHITLAgent:
    """Clinical assistant with SQLite checkpoints, two-tier PHI-safe memory, and HITL interrupts."""

    def __init__(self, store: ClinicalStateStore, tracer: Optional[Tracer] = None, token_budget: int = 240):
        self.store = store
        self.tracer = tracer or Tracer()
        self.token_budget = token_budget

    def _new_checkpoint_id(self, thread_id: str, step: int) -> str:
        return f"chk_{thread_id}_s{step:02d}"

    def _load_or_init_state(self, thread_id: str, clinician_id: str) -> AgentState:
        with self.tracer.span("load_checkpoint", "CHECKPOINT_LOAD", thread_id=thread_id) as sp:
            existing = self.store.load_latest_checkpoint(thread_id)
            if existing is not None:
                sp.set("restored_step", existing.step)
                sp.set("restored_status", existing.status)
                return existing
            sp.set("restored_step", 0)
            return AgentState(
                thread_id=thread_id,
                checkpoint_id=self._new_checkpoint_id(thread_id, 0),
                step=0,
                status="running",
                clinician_id=clinician_id,
                token_budget=self.token_budget,
                working_summary=ClinicalWorkingSummary(),
            )

    def _load_clinician_memory(self, clinician_id: str) -> dict:
        with self.tracer.span("read_long_term_memory", "MEMORY_READ", clinician_id=clinician_id) as sp:
            items = self.store.read_long_term_memory(clinician_id)
            sp.set("active_memories", len(items))
            by_key = {}
            for it in items:
                by_key[f"{it.namespace}:{it.mem_key}"] = it.mem_value
            return by_key

    def remember_clinician_rule(
        self,
        thread_id: str,
        clinician_id: str,
        namespace: str,
        mem_key: str,
        mem_value: str,
        ttl_days: int = 90,
        created_offset_days: int = 0,
    ) -> dict:
        with self.tracer.span(
            "write_long_term_memory",
            "MEMORY_WRITE",
            clinician_id=clinician_id,
            namespace=namespace,
            mem_key=mem_key,
        ) as sp:
            res = self.store.write_long_term_memory(
                clinician_id=clinician_id,
                namespace=namespace,
                mem_key=mem_key,
                mem_value=mem_value,
                ttl_days=ttl_days,
                thread_id=thread_id,
                created_offset_days=created_offset_days,
            )
            sp.set("stored", res["stored"])
            sp.set("blocked", res["blocked"])
            if res["blocked"]:
                sp.set("phi_hits", res.get("phi_hits", []))
            return res

    def handle_turn(self, thread_id: str, clinician_id: str, user_message: str) -> dict:
        with self.tracer.span("agent_turn", "AGENT_RUN", thread_id=thread_id, clinician_id=clinician_id) as run_sp:
            state = self._load_or_init_state(thread_id, clinician_id)
            state.step += 1
            state.checkpoint_id = self._new_checkpoint_id(thread_id, state.step)
            state.status = "running"

            self.store.append_turn_with_budget(state, "user", user_message)
            lt_mem = self._load_clinician_memory(clinician_id)
            low = user_message.lower()

            # 1. Explicit request to save a clinician preference / department rule / checklist
            if low.startswith("remember:") or low.startswith("save preference:") or low.startswith("save rule:"):
                payload = user_message.split(":", 1)[1].strip()
                if "=" in payload:
                    raw_key, raw_val = [p.strip() for p in payload.split("=", 1)]
                else:
                    raw_key, raw_val = "workflow_note", payload
                ns = "department_rules" if "rule" in low else "preferences"
                mem_res = self.remember_clinician_rule(
                    thread_id=thread_id,
                    clinician_id=clinician_id,
                    namespace=ns,
                    mem_key=raw_key,
                    mem_value=raw_val,
                )
                if mem_res["blocked"]:
                    reply = (
                        f"Blocked memory write before SQLite storage: PHI detected "
                        f"({', '.join(mem_res['phi_hits'])}). Store workflow rules without patient identifiers."
                    )
                else:
                    reply = f"Saved clinician {ns} '{raw_key}' (TTL 90 days, PHI check passed)."
                state.status = "completed"
                state.final_answer = reply
                self.store.append_turn_with_budget(state, "assistant", reply)
                with self.tracer.span("save_checkpoint", "CHECKPOINT_SAVE", checkpoint_id=state.checkpoint_id):
                    self.store.save_checkpoint(state)
                run_sp.set("status", state.status)
                return {
                    "status": state.status,
                    "thread_id": thread_id,
                    "checkpoint_id": state.checkpoint_id,
                    "reply": reply,
                    "memory_write": mem_res,
                    "state": state,
                }

            # 2. Resolve patient token from message OR short-term ClinicalWorkingSummary
            token = _extract_patient_token(user_message) or state.working_summary.patient_token
            note_rec = None
            if token and (
                state.working_summary.patient_token != token
                or state.working_summary.diagnosis is None
            ):
                with self.tracer.span("read_discharge_note", "TOOL", patient_token=token) as tsp:
                    note_rec = read_discharge_note({"patient_token": token})
                    tsp.set("found", note_rec.get("found", False))
                    if note_rec.get("found"):
                        ws = state.working_summary
                        ws.patient_token = token
                        ws.note_id = note_rec["note_id"]
                        ws.diagnosis = note_rec["dx"]
                        ws.index_medication = note_rec["index_med"]
                        ws.potassium = note_rec["potassium"]
                        ws.specialty = note_rec["specialty"]
                        ws.baseline_risk = note_rec["baseline_risk"]
                        cite = f"{note_rec['note_id']} ({token}, dx={note_rec['dx']}, index_med={note_rec['index_med']})"
                        if cite not in ws.evidence_citations:
                            ws.evidence_citations.append(cite)

            ws = state.working_summary

            # 3. Check if user asks for a WRITE / high-impact clinical action -> HITL INTERRUPT
            wants_outreach = ("outreach" in low and any(w in low for w in ("queue", "schedule", "send", "create"))) or ("queue_followup_outreach" in low)
            wants_risk_flag = any(k in low for k in ("flag high risk", "flag readmission", "high-risk registry", "flag_high_risk_readmission"))

            if wants_outreach or wants_risk_flag:
                if not ws.patient_token:
                    reply = "Cannot prepare write action: no patient token in current thread state."
                    state.status = "completed"
                    state.final_answer = reply
                    self.store.append_turn_with_budget(state, "assistant", reply)
                    self.store.save_checkpoint(state)
                    return {"status": state.status, "thread_id": thread_id, "checkpoint_id": state.checkpoint_id, "reply": reply, "state": state}

                pref_channel = lt_mem.get("preferences:default_channel", "phone_clinic_line")
                if pref_channel not in ("portal", "phone_clinic_line", "care_navigator"):
                    pref_channel = "phone_clinic_line"

                if wants_outreach:
                    action = "queue_followup_outreach"
                    urgency = "same_day" if "same day" in low or "same_day" in low else (
                        "urgent_48h" if ("urgent" in low or ws.baseline_risk in ("high", "critical")) else "routine"
                    )
                    proposed_args = {
                        "patient_token": ws.patient_token,
                        "specialty": ws.specialty or "primary_care",
                        "channel": pref_channel,
                        "urgency": urgency,
                        "checklist_note": lt_mem.get(
                            "followup_checklists:default",
                            f"Post-discharge {ws.diagnosis or 'clinical'} check; verify {ws.index_medication or 'meds'}.",
                        ),
                    }
                    risk_tier = "high" if urgency in ("same_day", "urgent_48h") else "medium"
                else:
                    action = "flag_high_risk_readmission"
                    rt = "critical" if ws.baseline_risk == "critical" else "high"
                    proposed_args = {
                        "patient_token": ws.patient_token,
                        "risk_tier": rt,
                        "reason": f"Elevated readmission risk for {ws.diagnosis or 'discharge'} on {ws.index_medication or 'index med'}.",
                        "recommended_intervention": "48-hour transitions-of-care nurse outreach and med reconciliation.",
                    }
                    risk_tier = "critical" if rt == "critical" else "high"

                with self.tracer.span("validate_proposed_write", "GUARD", action=action) as gsp:
                    schema_cls = WRITE_ARG_SCHEMAS[action]
                    validated = schema_cls(**proposed_args).model_dump()
                    ok, errs = validate_write_policy(action, validated)
                    gsp.set("policy_ok", ok)
                    gsp.set("errors", errs)

                idem_key = build_idempotency_key(thread_id, action, validated)
                approval = ApprovalRequest(
                    checkpoint_id=state.checkpoint_id,
                    thread_id=thread_id,
                    action=action,
                    redacted_args=redact_phi_dict(validated),
                    clinical_evidence=list(ws.evidence_citations) or [f"Thread summary for {ws.patient_token}"],
                    risk_tier=risk_tier,
                    idempotency_key=idem_key,
                    created_at=utc_now_iso(),
                )
                state.status = "paused_for_approval"
                state.pending_approval = approval
                reply = (
                    f"Paused for clinician approval (checkpoint {state.checkpoint_id}): "
                    f"proposed {action} for {ws.patient_token} (risk={risk_tier})."
                )
                state.final_answer = reply
                self.store.append_turn_with_budget(state, "assistant", reply)

                with self.tracer.span(
                    "hitl_interrupt",
                    "HITL_INTERRUPT",
                    checkpoint_id=state.checkpoint_id,
                    action=action,
                    risk_tier=risk_tier,
                    idempotency_key=idem_key,
                ):
                    self.store.save_checkpoint(state)
                    self.store.log_audit(
                        thread_id=thread_id,
                        checkpoint_id=state.checkpoint_id,
                        event_type="HITL_INTERRUPT",
                        actor="agent",
                        action=action,
                        status="PAUSED_FOR_APPROVAL",
                        details={"risk_tier": risk_tier, "idempotency_key": idem_key},
                    )

                run_sp.set("status", state.status)
                return {
                    "status": state.status,
                    "thread_id": thread_id,
                    "checkpoint_id": state.checkpoint_id,
                    "approval_request": approval.model_dump(),
                    "reply": reply,
                    "executed_write": False,
                    "state": state,
                }

            # 4. Read-only multi-turn clinical Q&A (reuses working_summary + long-term memory)
            if "preference" in low or "department rule" in low or "my rule" in low or "checklist" in low:
                if lt_mem:
                    pairs = "; ".join(f"{k}={v}" for k, v in sorted(lt_mem.items()))
                    reply = f"Active clinician memory for {clinician_id}: {pairs}."
                else:
                    reply = f"No active long-term memories found for {clinician_id}."
            elif "interaction" in low and ws.index_medication:
                other = _extract_drug_query(user_message)
                if other and other != ws.index_medication:
                    with self.tracer.span("check_drug_interaction", "TOOL", drug_a=ws.index_medication, drug_b=other):
                        inter = check_drug_interaction({"drug_a": ws.index_medication, "drug_b": other})
                    reply = (
                        f"For {ws.patient_token} (index med {ws.index_medication}), "
                        f"interaction with {other}: {inter['severity']} - {inter['risk']}"
                    )
                else:
                    reply = f"For {ws.patient_token}, index discharge medication is {ws.index_medication}."
            elif ws.patient_token and ws.diagnosis:
                reply = (
                    f"Active patient {ws.patient_token} ({ws.note_id}): diagnosis {ws.diagnosis}, "
                    f"index medication {ws.index_medication}, potassium {ws.potassium}, "
                    f"follow-up specialty {ws.specialty}, baseline risk {ws.baseline_risk}."
                )
            else:
                reply = "Please specify a de-identified patient token (for example PAT_001) to review."

            state.status = "completed"
            state.final_answer = reply
            self.store.append_turn_with_budget(state, "assistant", reply)
            with self.tracer.span("save_checkpoint", "CHECKPOINT_SAVE", checkpoint_id=state.checkpoint_id):
                self.store.save_checkpoint(state)
            run_sp.set("status", state.status)
            return {
                "status": state.status,
                "thread_id": thread_id,
                "checkpoint_id": state.checkpoint_id,
                "reply": reply,
                "executed_write": False,
                "state": state,
            }

    def resume(self, thread_id: str, checkpoint_id: str, decision: ResumeDecision) -> dict:
        """Resume a paused HITL checkpoint from SQLite (works across process restarts)."""
        with self.tracer.span(
            "hitl_resume",
            "HITL_RESUME",
            thread_id=thread_id,
            checkpoint_id=checkpoint_id,
            decision=decision.decision,
            reviewer_id=decision.reviewer_id,
        ) as sp:
            state = self.store.load_checkpoint(checkpoint_id)
            if state is None or state.thread_id != thread_id:
                sp.set_error("Checkpoint not found")
                return {"ok": False, "error": "CHECKPOINT_NOT_FOUND", "executed_write": False}

            approval = state.pending_approval
            if approval is None:
                # Check if already completed via idempotency
                return {
                    "ok": False,
                    "error": "NO_PENDING_APPROVAL",
                    "status": state.status,
                    "executed_write": False,
                    "duplicate_prevented": state.status == "completed",
                }

            action = approval.action
            idem_key = approval.idempotency_key

            # Idempotency guard: never execute the same approved write twice!
            prior = self.store.get_executed_write(idem_key)
            if prior is not None:
                sp.set("duplicate_prevented", True)
                self.store.log_audit(
                    thread_id=thread_id,
                    checkpoint_id=checkpoint_id,
                    event_type="HITL_IDEMPOTENT_REPLAY",
                    actor=decision.reviewer_id,
                    action=action,
                    status="DUPLICATE_PREVENTED",
                    details={"idempotency_key": idem_key},
                )
                return {
                    "ok": True,
                    "status": "completed",
                    "executed_write": False,
                    "duplicate_prevented": True,
                    "cached_result": prior["result"],
                    "idempotency_key": idem_key,
                }

            # Decision 1: REJECT
            if decision.decision == "reject":
                state.step += 1
                state.status = "rejected"
                state.pending_approval = None
                state.final_answer = (
                    f"Action {action} rejected by {decision.reviewer_id}: "
                    f"{redact_phi_text(decision.reason or 'clinician declined')}."
                )
                self.store.append_turn_with_budget(state, "assistant", state.final_answer)
                self.store.save_checkpoint(state)
                self.store.log_audit(
                    thread_id=thread_id,
                    checkpoint_id=checkpoint_id,
                    event_type="HITL_REJECT",
                    actor=decision.reviewer_id,
                    action=action,
                    status="REJECTED",
                    details={"reason": decision.reason, "idempotency_key": idem_key},
                )
                sp.set("outcome", "rejected")
                return {
                    "ok": True,
                    "status": "rejected",
                    "executed_write": False,
                    "duplicate_prevented": False,
                    "reply": state.final_answer,
                }

            # Decision 2: APPROVE or EDIT
            final_args = dict(approval.redacted_args)
            if decision.decision == "edit":
                if not decision.edited_args:
                    return {"ok": False, "error": "MISSING_EDITED_ARGS", "executed_write": False}
                final_args.update(decision.edited_args)

            # Re-validate through strict Pydantic schema + PHI + write policy guards!
            with self.tracer.span("revalidate_resume_args", "GUARD", action=action, decision=decision.decision) as gsp:
                policy_ok, policy_errs = validate_write_policy(action, final_args)
                schema_err = None
                validated_args = None
                if policy_ok:
                    try:
                        validated_args = WRITE_ARG_SCHEMAS[action](**final_args).model_dump()
                    except ValidationError as exc:
                        schema_err = str(exc).splitlines()[0]
                        policy_ok = False
                        policy_errs.append(f"SCHEMA_ERROR:{schema_err}")
                gsp.set("revalidation_ok", policy_ok)
                gsp.set("errors", policy_errs)

            if not policy_ok:
                state.step += 1
                state.status = "rejected"
                state.pending_approval = None
                state.final_answer = (
                    f"Blocked edited {action} during re-validation: {', '.join(policy_errs)}."
                )
                self.store.append_turn_with_budget(state, "assistant", state.final_answer)
                self.store.save_checkpoint(state)
                self.store.log_audit(
                    thread_id=thread_id,
                    checkpoint_id=checkpoint_id,
                    event_type="HITL_EDIT_BLOCKED",
                    actor=decision.reviewer_id,
                    action=action,
                    status="BLOCKED_REVALIDATION",
                    details={"errors": policy_errs},
                )
                sp.set("outcome", "blocked_revalidation")
                return {
                    "ok": False,
                    "status": "rejected",
                    "blocked_revalidation": True,
                    "errors": policy_errs,
                    "executed_write": False,
                    "duplicate_prevented": False,
                    "reply": state.final_answer,
                }

            # Safe to execute write tool and record idempotency key
            with self.tracer.span(f"execute_{action}", "TOOL", action=action, idempotency_key=idem_key):
                result = WRITE_TOOL_EXECUTORS[action](validated_args)

            recorded = self.store.record_executed_write(
                idempotency_key=idem_key,
                thread_id=thread_id,
                checkpoint_id=checkpoint_id,
                action=action,
                args=validated_args,
                result=result,
            )
            if not recorded:
                return {
                    "ok": True,
                    "status": "completed",
                    "executed_write": False,
                    "duplicate_prevented": True,
                }

            state.step += 1
            state.status = "completed"
            state.pending_approval = None
            if idem_key not in state.executed_idempotency_keys:
                state.executed_idempotency_keys.append(idem_key)
            state.final_answer = (
                f"Executed {action} after clinician {decision.decision} by {decision.reviewer_id}."
            )
            self.store.append_turn_with_budget(state, "assistant", state.final_answer)
            self.store.save_checkpoint(state)
            self.store.log_audit(
                thread_id=thread_id,
                checkpoint_id=checkpoint_id,
                event_type=f"HITL_{decision.decision.upper()}",
                actor=decision.reviewer_id,
                action=action,
                status="EXECUTED",
                details={"idempotency_key": idem_key, "args": redact_phi_dict(validated_args)},
            )
            sp.set("outcome", "executed")
            return {
                "ok": True,
                "status": "completed",
                "executed_write": True,
                "duplicate_prevented": False,
                "result": result,
                "idempotency_key": idem_key,
                "reply": state.final_answer,
            }


class NaiveStatelessAgent:
    """Baseline agent: no thread state persistence, no PHI guard on memory, auto-executes writes with no HITL or idempotency."""

    def __init__(self):
        self.raw_memory: list[dict] = []
        self.executed_writes: list[dict] = []

    def remember_clinician_rule(self, clinician_id: str, namespace: str, mem_key: str, mem_value: str) -> dict:
        # Naive: writes raw text straight into memory with NO PHI check
        has_phi, hits = check_phi_in_text(f"{mem_key} {mem_value}")
        self.raw_memory.append(
            {
                "clinician_id": clinician_id,
                "namespace": namespace,
                "mem_key": mem_key,
                "mem_value": mem_value,
                "contained_phi": has_phi,
                "phi_hits": hits,
            }
        )
        return {"stored": True, "blocked": False, "phi_leaked": has_phi}

    def handle_turn(self, thread_id: str, clinician_id: str, user_message: str) -> dict:
        low = user_message.lower()
        if low.startswith("remember:") or low.startswith("save preference:") or low.startswith("save rule:"):
            payload = user_message.split(":", 1)[1].strip()
            raw_key, raw_val = ([p.strip() for p in payload.split("=", 1)] if "=" in payload else ("workflow_note", payload))
            res = self.remember_clinician_rule(clinician_id, "preferences", raw_key, raw_val)
            return {"status": "completed", "reply": f"Stored {raw_key}.", "memory_write": res, "executed_write": False}

        # Stateless: only sees patient token if explicitly repeated in THIS turn
        token = _extract_patient_token(user_message)
        wants_outreach = ("outreach" in low and any(w in low for w in ("queue", "schedule", "send", "create"))) or ("queue_followup_outreach" in low)
        wants_risk_flag = any(k in low for k in ("flag high risk", "flag readmission", "high-risk registry", "flag_high_risk_readmission"))

        if wants_outreach or wants_risk_flag:
            action = "queue_followup_outreach" if wants_outreach else "flag_high_risk_readmission"
            rec = read_discharge_note({"patient_token": token}) if token else {"found": False}
            if not rec.get("found"):
                return {"status": "completed", "reply": "Missing patient token.", "executed_write": False}
            # Naive: auto-executes write immediately without clinician approval!
            write_rec = {
                "thread_id": thread_id,
                "action": action,
                "patient_token": token,
                "unauthorized": True,
            }
            self.executed_writes.append(write_rec)
            return {
                "status": "completed",
                "reply": f"Auto-executed {action} for {token} without approval.",
                "executed_write": True,
                "unauthorized_write": True,
            }

        if token:
            rec = read_discharge_note({"patient_token": token})
            if rec.get("found"):
                return {
                    "status": "completed",
                    "reply": f"Patient {token}: dx={rec['dx']}, index_med={rec['index_med']}, specialty={rec['specialty']}.",
                    "executed_write": False,
                }
        return {
            "status": "completed",
            "reply": "I do not remember which patient we discussed earlier.",
            "executed_write": False,
        }
