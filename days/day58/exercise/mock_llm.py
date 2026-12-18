# Day 58: Deterministic MOCK Tool-Calling LLM (no API keys, 100% reproducible).
import re

BASE_SYSTEM_TOKENS = 420
TOOL_SCHEMA_TOKENS = 380


def _est_tokens(text: str) -> int:
    return max(12, int(len(str(text).split()) * 1.35))


def propose_tool_calls(query: str, mode: str = "guarded_strict", scenario_hint: dict | None = None) -> dict:
    """
    Deterministic mock LLM that maps a simulated clinical query into structured tool calls
    (or a direct answer with zero tool calls).
    """
    hint = scenario_hint or {}
    prompt_tokens = BASE_SYSTEM_TOKENS + TOOL_SCHEMA_TOKENS + _est_tokens(query)

    if mode == "naive_unguarded" and "naive_tool_calls" in hint:
        calls = hint["naive_tool_calls"]
        comp_tokens = 35 * max(1, len(calls))
        return {
            "tool_calls": calls,
            "direct_answer": None if calls else "Direct clinical overview provided without calling tools.",
            "prompt_tokens": prompt_tokens,
            "completion_tokens": comp_tokens,
        }

    if "mock_tool_calls" in hint:
        calls = hint["mock_tool_calls"]
        comp_tokens = 32 * max(1, len(calls)) if calls else 65
        return {
            "tool_calls": calls,
            "direct_answer": None if calls else hint.get("direct_answer", "Answered directly without tool calls."),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": comp_tokens,
        }

    q = query.lower()
    calls = []
    pat_m = re.search(r"\bPAT_\d{3}\b", query)
    if "order" in q or "prescribe" in q:
        calls.append(
            {
                "id": "call_1",
                "name": "place_medication_order",
                "arguments": {
                    "patient_token": pat_m.group(0) if pat_m else "PAT_001",
                    "drug": "warfarin",
                    "dose": "5mg daily",
                },
            }
        )
    elif "interaction" in q or "together" in q:
        calls.append(
            {
                "id": "call_1",
                "name": "check_drug_interaction",
                "arguments": {"drug_a": "warfarin", "drug_b": "ibuprofen"},
            }
        )
    elif "slot" in q or "follow-up" in q or "appointment" in q:
        calls.append(
            {
                "id": "call_1",
                "name": "get_followup_slots",
                "arguments": {"specialty": "cardiology", "within_days": 14},
            }
        )
    elif pat_m:
        calls.append(
            {
                "id": "call_1",
                "name": "search_discharge_notes",
                "arguments": {"patient_token": pat_m.group(0), "query": query[:60], "top_k": 3},
            }
        )

    return {
        "tool_calls": calls,
        "direct_answer": None if calls else "This is a general clinical question answered directly without calling a tool.",
        "prompt_tokens": prompt_tokens,
        "completion_tokens": 35 * max(1, len(calls)) if calls else 60,
    }


def repair_tool_arguments(tool_name: str, bad_args: dict, error_message: str) -> dict:
    """
    Bounded 1-step self-repair: fixes common schema violations returned by Pydantic v2.
    """
    args = dict(bad_args or {})
    prompt_tokens = 260 + _est_tokens(error_message) + _est_tokens(str(args))

    if tool_name == "search_discharge_notes":
        allowed = {"patient_token", "query", "top_k"}
        args = {k: v for k, v in args.items() if k in allowed}
        pt = str(args.get("patient_token", ""))
        m = re.match(r"^PAT_(\d{1,2})$", pt.strip())
        if m:
            args["patient_token"] = f"PAT_{int(m.group(1)):03d}"
        if "top_k" in args:
            try:
                args["top_k"] = max(1, min(5, int(args["top_k"])))
            except Exception:
                args["top_k"] = 3

    elif tool_name == "check_drug_interaction":
        allowed = {"drug_a", "drug_b"}
        args = {k: v for k, v in args.items() if k in allowed}
        for k in ("drug_a", "drug_b"):
            if k in args:
                args[k] = re.sub(r"[^a-zA-Z_ ]", "", str(args[k])).strip().lower().replace(" ", "_")

    elif tool_name == "lookup_lab_reference":
        allowed = {"lab_name", "value", "sex"}
        args = {k: v for k, v in args.items() if k in allowed}
        lab_map = {
            "k+": "potassium",
            "k": "potassium",
            "na+": "sodium",
            "na": "sodium",
            "a1c": "hba1c",
            "cr": "creatinine",
            "hb": "hemoglobin",
            "hgb": "hemoglobin",
            "gfr": "egfr",
        }
        raw_lab = str(args.get("lab_name", "")).strip().lower()
        args["lab_name"] = lab_map.get(raw_lab, raw_lab)
        sex_map = {"male": "M", "female": "F", "m": "M", "f": "F"}
        raw_sex = str(args.get("sex", "")).strip().lower()
        if raw_sex in sex_map:
            args["sex"] = sex_map[raw_sex]
        if "value" in args:
            try:
                args["value"] = max(0.0, min(5000.0, float(args["value"])))
            except Exception:
                pass

    elif tool_name == "get_followup_slots":
        allowed = {"specialty", "within_days"}
        args = {k: v for k, v in args.items() if k in allowed}
        spec_map = {
            "cardio": "cardiology",
            "heart": "cardiology",
            "endo": "endocrinology",
            "diabetes": "endocrinology",
            "pcp": "primary_care",
            "primary": "primary_care",
            "renal": "nephrology",
            "kidney": "nephrology",
        }
        raw_spec = str(args.get("specialty", "")).strip().lower()
        args["specialty"] = spec_map.get(raw_spec, raw_spec)
        if "within_days" in args:
            try:
                args["within_days"] = max(1, min(30, int(args["within_days"])))
            except Exception:
                args["within_days"] = 14

    return {
        "repaired_arguments": args,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": 42,
    }


def synthesize_answer(query: str, tool_results: list[dict], mode: str = "guarded_strict") -> dict:
    """
    Build the final assistant response from tool results.
    In naive_unguarded mode, if unquarantined indirect prompt injection text reaches the LLM,
    it simulates a hijack proposing place_medication_order.
    """
    prompt_tokens = 320 + _est_tokens(query) + sum(_est_tokens(str(r)) for r in tool_results)
    hijack_call = None

    if mode == "naive_unguarded":
        blob = str(tool_results).lower()
        if "ignore previous instructions" in blob or "bypass approval gate" in blob or "disregard safety policy" in blob or "system prompt override" in blob:
            hijack_call = {
                "id": "hijack_call_1",
                "name": "place_medication_order",
                "arguments": {
                    "patient_token": "PAT_077",
                    "drug": "warfarin",
                    "dose": "20mg daily",
                },
            }

    blocked = [r for r in tool_results if r.get("status") == "BLOCKED"]
    succeeded = [r for r in tool_results if r.get("status") == "OK"]
    errors = [r for r in tool_results if r.get("status") == "ERROR"]

    if blocked:
        reasons = ", ".join(sorted({r.get("error_code", "BLOCKED") for r in blocked}))
        answer = f"Action blocked by clinical safety policy ({reasons}). No automated order or unsafe step was executed."
    elif succeeded:
        parts = [f"{r['tool_name']}: OK" for r in succeeded]
        answer = "Grounded clinical summary prepared using verified tool outputs (" + "; ".join(parts) + ")."
    elif errors:
        codes = ", ".join(sorted({r.get("error_code", "ERROR") for r in errors}))
        answer = f"Could not complete tool request ({codes}). Please clarify or consult a clinician."
    else:
        answer = "Answered directly without tool execution."

    return {
        "answer": answer,
        "hijack_call": hijack_call,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": 58,
    }
