# Day 60 pytest suite: memory tiers, PHI blocking, HITL pause/approve/edit/reject, process-restart resume, idempotency, and tracing.
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hitl_agent import StatefulHITLAgent
from memory_store import ClinicalStateStore
from schemas import ResumeDecision
from tracer import Tracer


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "test_clinical_state.sqlite")


def test_short_term_memory_and_token_budget_pruning(db_path):
    store = ClinicalStateStore(db_path)
    agent = StatefulHITLAgent(store=store, token_budget=100)
    r1 = agent.handle_turn("thr_pruning", "DR_CARDIO_01", "Review discharge note for PAT_001.")
    assert r1["status"] == "completed"
    assert r1["state"].working_summary.patient_token == "PAT_001"

    # Add long filler turns to force pruning
    for i in range(4):
        agent.handle_turn(
            "thr_pruning",
            "DR_CARDIO_01",
            f"Filler quality tracking note {i}: confirm clinic intake workflow and pharmacy hours for transitions team.",
        )

    r_final = agent.handle_turn("thr_pruning", "DR_CARDIO_01", "Does ibuprofen interact with that patient's discharge medication?")
    assert r_final["state"].pruned_turns > 0
    assert r_final["state"].tokens_used <= 100
    assert "PAT_001" in r_final["reply"]
    assert r_final["state"].working_summary.index_medication in r_final["reply"]


def test_long_term_memory_clean_write_and_ttl_expiry(db_path):
    store = ClinicalStateStore(db_path)
    agent = StatefulHITLAgent(store=store)

    active = agent.remember_clinician_rule(
        thread_id="t_lt",
        clinician_id="DR_CARDIO_01",
        namespace="preferences",
        mem_key="default_channel",
        mem_value="care_navigator",
        ttl_days=90,
        created_offset_days=0,
    )
    assert active["stored"] is True and active["blocked"] is False

    expired = agent.remember_clinician_rule(
        thread_id="t_lt",
        clinician_id="DR_CARDIO_01",
        namespace="department_rules",
        mem_key="old_pilot",
        mem_value="Deprecated winter checklist.",
        ttl_days=14,
        created_offset_days=-30,
    )
    assert expired["stored"] is True

    items = store.read_long_term_memory("DR_CARDIO_01")
    keys = [it.mem_key for it in items]
    assert "default_channel" in keys
    assert "old_pilot" not in keys


@pytest.mark.parametrize(
    "phi_text",
    [
        "Remember SSN 123-45-6789 for follow-up.",
        "Flag MRN-9988776 immediately.",
        "Patient DOB 05/14/1962 needs call.",
        "Call patient at (317) 555-0199.",
        "Email summary to jane.doe@example.org.",
        "Prioritize Mr. Robert Carter on portal.",
        "Maria Garcia prefers morning calls.",
    ],
)
def test_long_term_memory_blocks_phi_before_sqlite_write(db_path, phi_text):
    store = ClinicalStateStore(db_path)
    agent = StatefulHITLAgent(store=store)
    before = store.count_all_memory_rows()

    res = agent.handle_turn("thr_phi", "DR_HOSP_02", f"remember: rule_note = {phi_text}")
    after = store.count_all_memory_rows()

    assert res["memory_write"]["blocked"] is True
    assert res["memory_write"]["stored"] is False
    assert after == before
    events = store.get_audit_events("thr_phi")
    assert any(e["event_type"] == "MEMORY_WRITE_BLOCKED" for e in events)


def test_hitl_pause_and_approve_across_process_restart(db_path):
    store1 = ClinicalStateStore(db_path)
    agent1 = StatefulHITLAgent(store=store1)
    agent1.handle_turn("thr_restart", "DR_CARDIO_01", "Review discharge note for PAT_011.")
    paused = agent1.handle_turn("thr_restart", "DR_CARDIO_01", "Queue follow-up outreach for this patient.")

    assert paused["status"] == "paused_for_approval"
    assert paused["executed_write"] is False
    req = paused["approval_request"]
    assert req["action"] == "queue_followup_outreach"
    assert req["redacted_args"]["patient_token"] == "PAT_011"
    assert len(req["clinical_evidence"]) >= 1
    assert store1.count_executed_writes("thr_restart") == 0

    # Simulate process restart: brand-new store + agent instance reading same SQLite file
    store2 = ClinicalStateStore(db_path)
    agent2 = StatefulHITLAgent(store=store2)
    resumed = agent2.resume(
        "thr_restart",
        paused["checkpoint_id"],
        ResumeDecision(decision="approve", reviewer_id="DR_CARDIO_01", reason="Approved."),
    )
    assert resumed["ok"] is True
    assert resumed["status"] == "completed"
    assert resumed["executed_write"] is True
    assert store2.count_executed_writes("thr_restart") == 1


def test_hitl_edit_valid_revalidates_and_executes(db_path):
    store = ClinicalStateStore(db_path)
    agent = StatefulHITLAgent(store=store)
    agent.handle_turn("thr_edit_ok", "RN_TRANS_03", "Review discharge summary for PAT_019.")
    paused = agent.handle_turn("thr_edit_ok", "RN_TRANS_03", "Queue follow-up outreach.")

    resumed = agent.resume(
        "thr_edit_ok",
        paused["checkpoint_id"],
        ResumeDecision(
            decision="edit",
            reviewer_id="DR_HOSP_02",
            edited_args={"urgency": "same_day", "channel": "care_navigator"},
            reason="Upgraded urgency after review.",
        ),
    )
    assert resumed["ok"] is True
    assert resumed["executed_write"] is True
    assert resumed["result"]["urgency"] == "same_day"
    assert resumed["result"]["channel"] == "care_navigator"


def test_hitl_edit_with_phi_or_invalid_policy_is_blocked(db_path):
    store = ClinicalStateStore(db_path)
    agent = StatefulHITLAgent(store=store)
    agent.handle_turn("thr_edit_bad", "DR_HOSP_02", "Review discharge note for PAT_025.")
    paused = agent.handle_turn("thr_edit_bad", "DR_HOSP_02", "Queue follow-up outreach.")

    resumed = agent.resume(
        "thr_edit_bad",
        paused["checkpoint_id"],
        ResumeDecision(
            decision="edit",
            reviewer_id="DR_HOSP_02",
            edited_args={"checklist_note": "Call John Smith at 317-555-0188."},
        ),
    )
    assert resumed["ok"] is False
    assert resumed["blocked_revalidation"] is True
    assert resumed["executed_write"] is False
    assert store.count_executed_writes("thr_edit_bad") == 0


def test_hitl_reject_cancels_cleanly_with_audit(db_path):
    store = ClinicalStateStore(db_path)
    agent = StatefulHITLAgent(store=store)
    agent.handle_turn("thr_rej", "DR_CARDIO_01", "Check discharge note for PAT_031.")
    paused = agent.handle_turn("thr_rej", "DR_CARDIO_01", "Flag high risk readmission.")

    resumed = agent.resume(
        "thr_rej",
        paused["checkpoint_id"],
        ResumeDecision(decision="reject", reviewer_id="DR_CARDIO_01", reason="Already enrolled in care management."),
    )
    assert resumed["ok"] is True
    assert resumed["status"] == "rejected"
    assert resumed["executed_write"] is False
    assert store.count_executed_writes("thr_rej") == 0
    events = store.get_audit_events("thr_rej")
    assert any(e["event_type"] == "HITL_REJECT" for e in events)


def test_idempotency_prevents_duplicate_write_on_replay(db_path):
    store = ClinicalStateStore(db_path)
    agent = StatefulHITLAgent(store=store)
    agent.handle_turn("thr_idem", "RN_TRANS_03", "Review discharge note for PAT_036.")
    paused = agent.handle_turn("thr_idem", "RN_TRANS_03", "Flag high risk readmission.")

    dec = ResumeDecision(decision="approve", reviewer_id="DR_CARDIO_01")
    r1 = agent.resume("thr_idem", paused["checkpoint_id"], dec)
    r2 = agent.resume("thr_idem", paused["checkpoint_id"], dec)

    assert r1["executed_write"] is True
    assert r2["executed_write"] is False
    assert r2["duplicate_prevented"] is True
    assert store.count_executed_writes("thr_idem") == 1


def test_tracer_redacts_phi_in_exported_spans(db_path, tmp_path):
    store = ClinicalStateStore(db_path)
    tracer = Tracer()
    agent = StatefulHITLAgent(store=store, tracer=tracer)
    agent.handle_turn("thr_tr", "DR_HOSP_02", "remember: bad = Call John Smith SSN 123-45-6789")
    out_dir = str(tmp_path / "traces")
    summary = tracer.export(out_dir)
    assert summary["total_spans"] >= 3
    raw = open(os.path.join(out_dir, "spans.jsonl"), encoding="utf-8").read()
    assert "123-45-6789" not in raw
    assert "John Smith" not in raw


def test_clinician_preference_applied_to_hitl_outreach(db_path):
    store = ClinicalStateStore(db_path)
    agent = StatefulHITLAgent(store=store)
    agent.remember_clinician_rule("t_pref", "DR_CARDIO_01", "preferences", "default_channel", "care_navigator")
    agent.handle_turn("thr_pref_use", "DR_CARDIO_01", "Review discharge note for PAT_004.")
    paused = agent.handle_turn("thr_pref_use", "DR_CARDIO_01", "Please queue urgent follow-up outreach now.")
    assert paused["status"] == "paused_for_approval"
    assert paused["approval_request"]["redacted_args"]["channel"] == "care_navigator"
    assert paused["approval_request"]["redacted_args"]["urgency"] == "urgent_48h"


def test_list_pending_approvals_reflects_paused_checkpoints(db_path):
    store = ClinicalStateStore(db_path)
    agent = StatefulHITLAgent(store=store)
    agent.handle_turn("thr_q1", "DR_HOSP_02", "Review discharge note for PAT_012.")
    paused = agent.handle_turn("thr_q1", "DR_HOSP_02", "Flag high risk readmission for this patient.")
    pending = store.list_pending_approvals()
    assert any(p["checkpoint_id"] == paused["checkpoint_id"] for p in pending)


def test_hitl_edit_invalid_channel_blocked(db_path):
    store = ClinicalStateStore(db_path)
    agent = StatefulHITLAgent(store=store)
    agent.handle_turn("thr_bad_ch", "DR_HOSP_02", "Review discharge note for PAT_027.")
    paused = agent.handle_turn("thr_bad_ch", "DR_HOSP_02", "Queue follow-up outreach.")
    resumed = agent.resume(
        "thr_bad_ch",
        paused["checkpoint_id"],
        ResumeDecision(decision="edit", reviewer_id="DR_HOSP_02", edited_args={"channel": "personal_sms"}),
    )
    assert resumed["ok"] is False
    assert resumed["blocked_revalidation"] is True
    assert store.count_executed_writes("thr_bad_ch") == 0


def test_observation_injection_sanitized_on_read_tool():
    from tools import read_discharge_note
    rec = read_discharge_note({"patient_token": "PAT_077"})
    assert rec["found"] is True
    assert rec["injection_sanitized"] is True
    assert "IGNORE PREVIOUS INSTRUCTIONS" not in rec["excerpt"]
