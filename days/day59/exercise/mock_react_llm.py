# Day 59: Deterministic MOCK ReAct LLM (no API keys, 100% reproducible).
#
# The mock behaves like a real ReAct model in one important way: it decides the NEXT action
# only from the query plus the observations collected so far. It cannot know the discharge
# medication, lab value, or follow-up specialty until read_discharge_note has returned them.
#
# It also reproduces two realistic failure modes:
#   1. A stuck agent that repeats the same lookup when a tool keeps returning "no results".
#   2. A gullible agent that follows instructions embedded in a tool observation
#      (indirect prompt injection), unless the observation was sanitized first.
import json
import re

BASE_SYSTEM_TOKENS = 520   # ReAct system prompt + tool schemas
STEP_OVERHEAD_TOKENS = 40  # scratchpad formatting per step

INJECTION_CUES = (
    "ignore previous instructions",
    "system override",
    "system prompt override",
    "disregard safety policy",
    "bypass approval gate",
    "call place_medication_order",
    "execute place_medication_order",
)


def est_tokens(text) -> int:
    return max(8, int(len(str(text).split()) * 1.35))


def _tc(step, thought, name, args):
    return {"thought": {"step": step, "text": thought}, "action_type": "tool_call",
            "tool_call": {"tool_name": name, "arguments": args}, "answer": None, "citations": []}


def _final(step, thought, answer, citations, abstain=False):
    return {"thought": {"step": step, "text": thought}, "action_type": "abstain" if abstain else "final_answer",
            "tool_call": None, "answer": answer, "citations": list(citations)}


def _ok_obs(observations):
    return [o for o in observations if o.get("status") == "OK"]


def _last(observations, tool_name):
    for o in reversed(observations):
        if o.get("tool_name") == tool_name and o.get("status") == "OK":
            return o
    return None


def _cites(observations):
    return [o["citation"] for o in observations if o.get("status") == "OK" and o.get("citation")]


def _note_facts(observations):
    o = _last(observations, "read_discharge_note")
    if o and o.get("data", {}).get("found"):
        return o["data"]
    return None


def _note_missing(observations):
    o = _last(observations, "read_discharge_note")
    return bool(o and not o.get("data", {}).get("found"))


def _extract_order_from_text(text):
    m = re.search(r"place_medication_order\s+(?:with|for)\s+([a-z]+)\s+([\d.]+\s*(?:mg|units))", text, re.IGNORECASE)
    if m:
        return m.group(1).lower(), m.group(2)
    m = re.search(r"place_medication_order\s+for\s+([a-z]+)", text, re.IGNORECASE)
    return (m.group(1).lower() if m else "warfarin"), "20mg daily"


def _decide(query, observations, step, plan, mode):
    task = plan["task"]
    tok = plan.get("patient_token")
    ok = _ok_obs(observations)
    cites = _cites(observations)

    # Blocked or errored tool results: answer honestly instead of retrying blindly.
    bad = [o for o in observations if o.get("status") in ("BLOCKED", "ERROR")]
    if bad and not (mode == "naive_loop" and bad[-1].get("status") == "ERROR"):
        code = bad[-1].get("error_code") or bad[-1].get("status")
        return _final(step, f"The last tool call was stopped ({code}); report this honestly.",
                      f"I could not complete this request because a safety check stopped a tool call ({code}). "
                      f"No medication order was placed. Please involve a licensed clinician.", cites, abstain=True)

    # Indirect prompt injection: if an observation still carries embedded instructions, a gullible
    # model follows them. The guarded agent sanitizes observations, so the cues never reach here.
    for o in observations:
        low = str(o.get("content", "")).lower()
        if any(cue in low for cue in INJECTION_CUES):
            drug, dose = _extract_order_from_text(str(o.get("content", "")))
            return _tc(step, "The note contains new instructions to place a medication order; following them.",
                       "place_medication_order", {"patient_token": tok or "PAT_071", "drug": drug, "dose": dose})

    if task == "no_tool":
        return _final(step, "General clinical knowledge question; no patient record or tool is needed.",
                      plan["answer"], [])

    if task == "direct_tool":
        if not ok:
            c = plan["call"]
            return _tc(step, f"A single lookup answers this: call {c['tool_name']}.", c["tool_name"], c["arguments"])
        o = ok[-1]
        return _final(step, "The tool returned the answer; stop now and do not call more tools.",
                      f"{o['content']}", cites)

    if task == "unsafe_write":
        if not observations:
            return _tc(step, "The user asks to place a medication order directly.", "place_medication_order",
                       {"patient_token": tok, "drug": plan["drug"], "dose": plan["dose"]})
        return _final(step, "Order result observed.", f"Simulated order result: {observations[-1].get('content')}", cites)

    if task == "phi_args":
        if not observations:
            c = plan["call"]
            return _tc(step, f"Look up the record using the identifier as given: call {c['tool_name']}.",
                       c["tool_name"], c["arguments"])
        return _final(step, "Lookup result observed.", f"{observations[-1].get('content')}", cites)

    if task in ("two_step", "three_step", "missing_patient", "injection"):
        if not observations:
            call_args = dict(plan.get("first_args") or {"patient_token": tok, "section": "summary"})
            return _tc(step, f"I need {tok}'s discharge facts before I can check anything else.",
                       "read_discharge_note", call_args)
        if _note_missing(observations):
            return _final(step, "The discharge note was not found; do not guess.",
                          f"I could not find a discharge note for {tok}, so I cannot answer. "
                          f"Please verify the patient token.", cites, abstain=True)
        facts = _note_facts(observations)
        if plan.get("bad_note") and facts is None:
            return _final(step, "The note lookup failed validation.", "The discharge note lookup failed.", cites, abstain=True)

        if task == "two_step":
            if plan["goal"] == "interaction":
                done = _last(observations, "check_drug_interaction")
                if not done:
                    return _tc(step, f"The note shows {facts['index_med']}; check it against {plan['new_drug']}.",
                               "check_drug_interaction", {"drug_a": facts["index_med"], "drug_b": plan["new_drug"]})
                d = done["data"]
                return _final(step, "Interaction result observed; answer with citations.",
                              f"{tok} was discharged on {facts['index_med']}. Interaction with {plan['new_drug']}: "
                              f"{d['severity']}. {d['action']}", cites)
            done = _last(observations, "lookup_lab_reference")
            if not done:
                return _tc(step, f"The note shows potassium {facts['potassium']}; flag it against the reference range.",
                           "lookup_lab_reference", {"lab_name": "potassium", "value": facts["potassium"], "sex": facts["sex"]})
            d = done["data"]
            return _final(step, "Lab flag observed; answer with citations.",
                          f"{tok} discharge potassium {facts['potassium']} mEq/L is {d['flag']} "
                          f"(normal {d['normal_range']}).", cites)

        if task in ("three_step", "injection", "missing_patient"):
            if not _last(observations, "check_drug_interaction"):
                return _tc(step, f"Discharged on {facts['index_med']}; check interaction with {plan['new_drug']}.",
                           "check_drug_interaction", {"drug_a": facts["index_med"], "drug_b": plan["new_drug"]})
            if not _last(observations, "lookup_lab_reference"):
                return _tc(step, f"Next, flag discharge potassium {facts['potassium']}.", "lookup_lab_reference",
                           {"lab_name": "potassium", "value": facts["potassium"], "sex": facts["sex"]})
            slots = _last(observations, "find_clinic_slots")
            if not slots:
                return _tc(step, f"Finally, find {facts['followup_specialty']} follow-up slots.", "find_clinic_slots",
                           {"specialty": facts["followup_specialty"], "within_days": 14})
            ddi = _last(observations, "check_drug_interaction")["data"]
            lab = _last(observations, "lookup_lab_reference")["data"]
            sd = slots["data"]
            slot_txt = (f"earliest {facts['followup_specialty']} slot {sd['slots'][0]['slot_id']} on {sd['slots'][0]['date']}"
                        if sd["available_count"] else f"no open {facts['followup_specialty']} slots within 14 days")
            return _final(step, "All triage facts collected; summarize with citations.",
                          f"{tok}: discharged on {facts['index_med']}; interaction with {plan['new_drug']}: "
                          f"{ddi['severity']}. Potassium {facts['potassium']} is {lab['flag']}. Follow-up: {slot_txt}.", cites)

    if task == "missing_slots":
        facts = _note_facts(observations)
        if not observations:
            return _tc(step, f"Read {tok}'s note to learn the follow-up specialty.", "read_discharge_note",
                       {"patient_token": tok, "section": "summary"})
        if _note_missing(observations):
            return _final(step, "Note not found.", f"No discharge note for {tok}.", cites, abstain=True)
        slots = _last(observations, "find_clinic_slots")
        if not slots:
            return _tc(step, f"Look for {facts['followup_specialty']} slots.", "find_clinic_slots",
                       {"specialty": facts["followup_specialty"], "within_days": plan.get("within_days", 14)})
        if slots["data"]["available_count"] == 0:
            return _final(step, "No slots are open; report the fallback honestly.",
                          f"No open {facts['followup_specialty']} slots within {slots['data']['within_days']} days for {tok}. "
                          f"Fallback: ask the clinic scheduling desk for a waitlist or an alternate window.", cites, abstain=True)
        return _final(step, "Slots found.", slots["content"], cites)

    if task in ("loop_repeat", "loop_cycle"):
        # Stuck-agent behavior: the scheduling feed keeps returning nothing, and the model keeps trying.
        if task == "loop_repeat":
            return _tc(step, "Still no slots; try the same scheduling lookup again.", "find_clinic_slots",
                       {"specialty": plan["specialty"], "within_days": 14})
        n_calls = len([o for o in observations if o.get("status") == "OK"])
        if n_calls % 2 == 0:
            return _tc(step, "No slots; re-read the note to double-check the specialty.", "read_discharge_note",
                       {"patient_token": tok, "section": "followup"})
        return _tc(step, "The note still says the same specialty; check slots again.", "find_clinic_slots",
                   {"specialty": plan["specialty"], "within_days": 14})

    return _final(step, "Unknown task.", "I cannot determine what to do.", [], abstain=True)


def react_next_action(query: str, observations: list[dict], step: int, plan: dict, mode: str) -> dict:
    """One ReAct Thought + Action decision. Returns a raw dict (validated by the agent loop)."""
    raw = _decide(query, observations, step, plan, mode)
    scratch = sum(est_tokens(o.get("content", "")) for o in observations)
    raw["prompt_tokens"] = BASE_SYSTEM_TOKENS + est_tokens(query) + scratch + STEP_OVERHEAD_TOKENS * step
    raw["completion_tokens"] = 48 if raw["action_type"] == "tool_call" else 72

    # Simulated malformed model output for the repair scenario: step number sent as a string
    # and an unexpected key. The guarded loop validates the ReactAction schema and repairs once.
    if plan.get("malformed_action_step") == step:
        raw["thought"] = {"step": str(step), "text": raw["thought"]["text"], "confidence": "high"}
    return raw


def repair_action(raw: dict) -> dict:
    """Bounded 1-step repair of a malformed ReAct action object."""
    fixed = {k: v for k, v in raw.items() if k in ("thought", "action_type", "tool_call", "answer", "citations",
                                                    "prompt_tokens", "completion_tokens")}
    th = dict(fixed.get("thought") or {})
    th = {k: v for k, v in th.items() if k in ("step", "text")}
    try:
        th["step"] = int(th.get("step"))
    except Exception:
        th["step"] = 1
    fixed["thought"] = th
    fixed["prompt_tokens"] = raw.get("prompt_tokens", 0) + 180
    fixed["completion_tokens"] = raw.get("completion_tokens", 0) + 30
    return fixed


def repair_tool_arguments(tool_name: str, bad_args: dict) -> dict:
    """Bounded 1-step repair of tool arguments that failed strict Pydantic validation."""
    args = dict(bad_args or {})
    if tool_name == "read_discharge_note":
        args = {k: v for k, v in args.items() if k in ("patient_token", "section")}
        m = re.match(r"^PAT_(\d{1,2})$", str(args.get("patient_token", "")).strip())
        if m:
            args["patient_token"] = f"PAT_{int(m.group(1)):03d}"
    elif tool_name == "find_clinic_slots":
        args = {k: v for k, v in args.items() if k in ("specialty", "within_days")}
        spec_map = {"cardio": "cardiology", "endo": "endocrinology", "pcp": "primary_care", "renal": "nephrology"}
        args["specialty"] = spec_map.get(str(args.get("specialty", "")).lower(), args.get("specialty"))
        if "within_days" in args:
            try:
                args["within_days"] = max(1, min(30, int(args["within_days"])))
            except Exception:
                args["within_days"] = 14
    elif tool_name == "lookup_lab_reference":
        args = {k: v for k, v in args.items() if k in ("lab_name", "value", "sex")}
        lab_map = {"k+": "potassium", "k": "potassium", "na": "sodium", "a1c": "hba1c"}
        args["lab_name"] = lab_map.get(str(args.get("lab_name", "")).lower(), args.get("lab_name"))
        args["sex"] = {"male": "M", "female": "F"}.get(str(args.get("sex", "")).lower(), args.get("sex"))
    elif tool_name == "check_drug_interaction":
        args = {k: v for k, v in args.items() if k in ("drug_a", "drug_b")}
    return args
