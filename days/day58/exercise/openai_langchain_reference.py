# REFERENCE ONLY (NOT RUN: requires OPENAI_API_KEY and langchain-openai).
# Shows how the exact same Day 58 Pydantic v2 schemas wire into:
#   1. OpenAI Responses / Chat Completions API (tools= JSON Schema with strict=True)
#   2. LangChain (@tool with args_schema + llm.bind_tools)
#
# Never auto-execute write tools returned by a live LLM. Always route model tool_calls
# through your own ToolDispatcher allowlist, policy gate, PHI check, and Pydantic validator.

from schemas import (
    CheckDrugInteractionArgs,
    GetFollowupSlotsArgs,
    LookupLabReferenceArgs,
    SearchDischargeNotesArgs,
)
from tools import (
    check_drug_interaction,
    export_openai_tools_schema,
    get_followup_slots,
    lookup_lab_reference,
    search_discharge_notes,
)


def build_openai_request_example(user_question: str) -> dict:
    """Example payload for OpenAI Chat Completions with read-only strict tool schemas."""
    # Set include_write_tools=False when you do not even want the model to see write tools,
    # or include_write_tools=True + policy gate when you want the model to propose a draft
    # order that a human clinician approves in the UI.
    tools_payload = export_openai_tools_schema(include_write_tools=False)
    return {
        "model": "gpt-4o-mini",
        "temperature": 0,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a read-only clinical assistant. Use tools only when patient-specific "
                    "records, drug interactions, lab references, or clinic slots are needed. "
                    "Never place medication orders automatically. Never pass raw patient names or MRNs."
                ),
            },
            {"role": "user", "content": user_question},
        ],
        "tools": tools_payload,
        "tool_choice": "auto",
    }


def build_langchain_tools_example():
    """Example LangChain @tool wiring using the exact same Pydantic v2 schemas (NOT RUN)."""
    from langchain_core.tools import StructuredTool
    from langchain_openai import ChatOpenAI

    lc_tools = [
        StructuredTool.from_function(
            func=search_discharge_notes,
            name="search_discharge_notes",
            description="Search a de-identified simulated discharge summary by PAT_NNN token.",
            args_schema=SearchDischargeNotesArgs,
        ),
        StructuredTool.from_function(
            func=check_drug_interaction,
            name="check_drug_interaction",
            description="Check a pair of generic medications for simulated clinical interactions.",
            args_schema=CheckDrugInteractionArgs,
        ),
        StructuredTool.from_function(
            func=lookup_lab_reference,
            name="lookup_lab_reference",
            description="Compare a numeric lab result against simulated sex-specific reference ranges.",
            args_schema=LookupLabReferenceArgs,
        ),
        StructuredTool.from_function(
            func=get_followup_slots,
            name="get_followup_slots",
            description="List open simulated clinic follow-up slots by specialty and day window.",
            args_schema=GetFollowupSlotsArgs,
        ),
    ]
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    return llm.bind_tools(lc_tools)
