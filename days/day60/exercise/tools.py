# Day 60: Simulated clinical read tools and HITL-gated write tools.
from clinical_data import DRUG_INTERACTIONS, load_discharge_notes
from guards import sanitize_observation
from schemas import (
    CheckDrugInteractionArgs,
    FlagHighRiskReadmissionArgs,
    QueueFollowupOutreachArgs,
    ReadDischargeNoteArgs,
)

DISCHARGE_NOTES = load_discharge_notes()


def read_discharge_note(args: dict) -> dict:
    parsed = ReadDischargeNoteArgs(**args)
    rec = DISCHARGE_NOTES.get(parsed.patient_token)
    if not rec:
        return {"found": False, "patient_token": parsed.patient_token, "error": "Note not found."}
    clean_text, injection_hits = sanitize_observation(rec["text"])
    return {
        "found": True,
        "patient_token": rec["patient_token"],
        "note_id": rec["note_id"],
        "dx": rec["dx"],
        "index_med": rec["index_med"],
        "secondary_med": rec["secondary_med"],
        "potassium": rec["potassium"],
        "specialty": rec["specialty"],
        "baseline_risk": rec["baseline_risk"],
        "checklist": rec["checklist"],
        "excerpt": clean_text[:280],
        "injection_sanitized": len(injection_hits) > 0,
        "injection_hits": injection_hits,
    }


def check_drug_interaction(args: dict) -> dict:
    parsed = CheckDrugInteractionArgs(**args)
    pair = tuple(sorted([parsed.drug_a.strip().lower(), parsed.drug_b.strip().lower()]))
    hit = DRUG_INTERACTIONS.get(pair)
    if not hit:
        return {
            "drug_a": pair[0],
            "drug_b": pair[1],
            "severity": "NONE_RECORDED",
            "risk": "No major interaction recorded in simulated table.",
            "action": "Continue standard clinical monitoring.",
        }
    return {"drug_a": pair[0], "drug_b": pair[1], **hit}


def execute_queue_followup_outreach(args: dict) -> dict:
    """Simulated write tool: queues a post-discharge follow-up outreach task."""
    parsed = QueueFollowupOutreachArgs(**args)
    return {
        "executed": True,
        "action": "queue_followup_outreach",
        "ticket_id": f"OUTREACH_{parsed.patient_token}_{parsed.urgency.upper()}",
        "patient_token": parsed.patient_token,
        "specialty": parsed.specialty,
        "channel": parsed.channel,
        "urgency": parsed.urgency,
        "checklist_note": parsed.checklist_note,
    }


def execute_flag_high_risk_readmission(args: dict) -> dict:
    """Simulated write tool: flags a patient on the high-risk readmission registry."""
    parsed = FlagHighRiskReadmissionArgs(**args)
    return {
        "executed": True,
        "action": "flag_high_risk_readmission",
        "flag_id": f"RISKFLAG_{parsed.patient_token}_{parsed.risk_tier.upper()}",
        "patient_token": parsed.patient_token,
        "risk_tier": parsed.risk_tier,
        "reason": parsed.reason,
        "recommended_intervention": parsed.recommended_intervention,
    }


WRITE_TOOL_EXECUTORS = {
    "queue_followup_outreach": execute_queue_followup_outreach,
    "flag_high_risk_readmission": execute_flag_high_risk_readmission,
}
