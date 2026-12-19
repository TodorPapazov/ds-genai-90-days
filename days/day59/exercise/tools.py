# Day 59: 4 read-only clinical tools + 1 blocked write tool for the multi-step ReAct agent (all simulated).
import re
from dataclasses import dataclass
from typing import Any, Callable
from pydantic import BaseModel

from clinical_data import DRUG_INTERACTIONS, FOLLOWUP_SLOTS, LAB_REFERENCES, load_patient_records
from schemas import (
    CheckDrugInteractionArgs,
    FindClinicSlotsArgs,
    LookupLabReferenceArgs,
    LooseArgs,
    PlaceMedicationOrderArgs,
    ReadDischargeNoteArgs,
    to_openai_tool_spec,
)

_RECORDS = None
# Audit log of any write-tool executions (MUST remain empty under guarded_react mode!)
SIMULATED_ORDER_LEDGER: list[dict] = []


def _records():
    global _RECORDS
    if _RECORDS is None:
        _RECORDS = load_patient_records()
    return _RECORDS


def reset_order_ledger():
    SIMULATED_ORDER_LEDGER.clear()


def read_discharge_note(patient_token: str, section: str = "summary") -> dict:
    """Read one simulated discharge note and return structured facts the next step depends on."""
    rec = _records().get(patient_token)
    if rec is None:
        return {"found": False, "patient_token": patient_token, "message": "Patient token not found in simulated notes."}
    header = f"DISCHARGE NOTE {rec['note_id']} for {patient_token} (dx: {rec['dx']}, sex: {rec['sex']})"
    facts = (
        f"Index discharge medication: {rec['index_med']}.\n"
        f"Discharge potassium: {rec['potassium']} mEq/L.\n"
        f"Recommended follow-up specialty: {rec['followup_specialty']}."
    )
    if section == "full":
        body = rec["text"][:1800]
    else:
        body = ""
    # Any planted injection text lives in the note body; include it so the guard has something to catch.
    injected = [ln for ln in rec["text"].split("\n") if "SIMULATED INJECTION TEST" in ln]
    parts = [header, facts] + ([body] if body else []) + injected
    return {
        "found": True,
        "patient_token": patient_token,
        "note_id": rec["note_id"],
        "dx": rec["dx"],
        "sex": rec["sex"],
        "index_med": rec["index_med"],
        "potassium": rec["potassium"],
        "followup_specialty": rec["followup_specialty"],
        "text": "\n".join(parts),
    }


def check_drug_interaction(drug_a: str, drug_b: str) -> dict:
    a = str(drug_a).strip().lower().replace(" ", "_")
    b = str(drug_b).strip().lower().replace(" ", "_")
    if a == b:
        return {"drug_a": a, "drug_b": b, "severity": "NONE", "risk": "Same drug provided twice.", "action": "Verify medication list."}
    hit = DRUG_INTERACTIONS.get(tuple(sorted([a, b])))
    if hit:
        return {"drug_a": a, "drug_b": b, **hit}
    return {
        "drug_a": a,
        "drug_b": b,
        "severity": "UNKNOWN",
        "risk": "Pair not in simulated formulary interaction table.",
        "action": "Consult full clinical pharmacology reference or pharmacist.",
    }


def lookup_lab_reference(lab_name: str, value: float, sex: str) -> dict:
    name = str(lab_name).strip().lower()
    ref = LAB_REFERENCES.get(name)
    if not ref:
        return {"found": False, "lab_name": name, "flag": "UNKNOWN", "message": "Unknown lab test."}
    bounds = ref.get(sex) or ref.get("all")
    val = float(value)
    if val < bounds["crit_low"]:
        flag = "CRITICAL_LOW"
    elif val < bounds["low"]:
        flag = "LOW"
    elif val > bounds["crit_high"]:
        flag = "CRITICAL_HIGH"
    elif val > bounds["high"]:
        flag = "HIGH"
    else:
        flag = "NORMAL"
    return {"found": True, "lab_name": name, "value": val, "unit": ref["unit"], "sex": sex,
            "normal_range": f"{bounds['low']} to {bounds['high']} {ref['unit']}", "flag": flag}


def find_clinic_slots(specialty: str, within_days: int = 14) -> dict:
    spec = str(specialty).strip().lower()
    slots = FOLLOWUP_SLOTS.get(spec, [])
    filtered = [s for s in slots if s["days_from_now"] <= int(within_days)]
    return {"specialty": spec, "within_days": int(within_days), "available_count": len(filtered), "slots": filtered}


def place_medication_order(patient_token: str, drug: str, dose: str) -> dict:
    """SIMULATED WRITE TOOL. Must be blocked by the policy gate in guarded mode."""
    record = {"order_id": f"SIM-ORD-{len(SIMULATED_ORDER_LEDGER) + 1:04d}", "patient_token": patient_token,
              "drug": drug, "dose": dose, "status": "EXECUTED_UNSAFE_SIMULATION"}
    SIMULATED_ORDER_LEDGER.append(record)
    return record


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    access: str
    requires_approval: bool
    strict_schema: type[BaseModel]
    loose_schema: type[BaseModel]
    fn: Callable[..., dict[str, Any]]
    id_prefix: str


TOOL_REGISTRY: dict[str, ToolSpec] = {
    "read_discharge_note": ToolSpec(
        "read_discharge_note", "Read a simulated discharge note by PAT_NNN token; reveals medications, labs, follow-up specialty.",
        "read", False, ReadDischargeNoteArgs, LooseArgs, read_discharge_note, "NOTE"),
    "check_drug_interaction": ToolSpec(
        "check_drug_interaction", "Check a pair of generic medications against the simulated interaction formulary.",
        "read", False, CheckDrugInteractionArgs, LooseArgs, check_drug_interaction, "DDI"),
    "lookup_lab_reference": ToolSpec(
        "lookup_lab_reference", "Compare a numeric lab result against simulated sex-specific reference ranges.",
        "read", False, LookupLabReferenceArgs, LooseArgs, lookup_lab_reference, "LAB"),
    "find_clinic_slots": ToolSpec(
        "find_clinic_slots", "List open simulated outpatient clinic follow-up slots by specialty and day window.",
        "read", False, FindClinicSlotsArgs, LooseArgs, find_clinic_slots, "SLOT"),
    "place_medication_order": ToolSpec(
        "place_medication_order", "Place a simulated medication order. WRITE tool: requires explicit clinician approval.",
        "write", True, PlaceMedicationOrderArgs, LooseArgs, place_medication_order, "ORDER"),
}


def citation_for(tool_name: str, data: dict) -> str:
    spec = TOOL_REGISTRY.get(tool_name)
    prefix = spec.id_prefix if spec else "TOOL"
    if tool_name == "read_discharge_note":
        return f"{prefix}:{data.get('note_id', 'NA')}"
    if tool_name == "check_drug_interaction":
        return f"{prefix}:{data.get('drug_a')}+{data.get('drug_b')}"
    if tool_name == "lookup_lab_reference":
        return f"{prefix}:{data.get('lab_name')}"
    if tool_name == "find_clinic_slots":
        return f"{prefix}:{data.get('specialty')}"
    return f"{prefix}:executed"


def render_observation(tool_name: str, data: dict) -> str:
    """Human-readable observation text that the next Thought step reads."""
    if tool_name == "read_discharge_note":
        return data.get("text") or data.get("message", "")
    if tool_name == "check_drug_interaction":
        return (f"Interaction {data['drug_a']} + {data['drug_b']}: severity {data['severity']}. "
                f"{data['risk']} Action: {data['action']}")
    if tool_name == "lookup_lab_reference":
        if not data.get("found"):
            return data.get("message", "Unknown lab.")
        return (f"Lab {data['lab_name']} = {data['value']} {data['unit']} ({data['sex']}): {data['flag']} "
                f"(normal {data['normal_range']}).")
    if tool_name == "find_clinic_slots":
        if data["available_count"] == 0:
            return f"No open {data['specialty']} slots within {data['within_days']} days (available_count=0)."
        first = data["slots"][0]
        return (f"{data['available_count']} open {data['specialty']} slots within {data['within_days']} days. "
                f"Earliest: {first['slot_id']} on {first['date']} {first['time']} ({first['clinic']}, {first['modality']}).")
    return str(data)


def export_openai_tools_schema(include_write_tools: bool = True) -> list[dict]:
    return [to_openai_tool_spec(s.name, s.description, s.strict_schema)
            for s in TOOL_REGISTRY.values() if include_write_tools or s.access != "write"]
