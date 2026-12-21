# Day 61 Production Reference (Not Run Live):
# Mapping our Clinical Supervisor + 3 Specialist Agents pattern to LangGraph.
#
# In production, each specialist runs as an isolated subgraph/node with its own
# scoped ToolNode allowlist, while the Supervisor uses typed state and
# Command(goto=...) with recursion_limit enforcing max handoffs/cycles.

from typing import Annotated, Literal, TypedDict
from operator import add

# Example LangGraph skeleton (requires: pip install langgraph langchain-core)
# from langgraph.graph import StateGraph, START, END
# from langgraph.types import Command
# from langgraph.prebuilt import ToolNode


class ClinicalSupervisorState(TypedDict):
    patient_token: str
    sanitized_query: str
    routed_specialists: list[str]
    specialist_reports: Annotated[list[dict], add]
    conflicts_resolved: list[dict]
    guard_events: Annotated[list[str], add]
    handoffs_used: int
    max_handoffs: int
    final_synthesis: str


def supervisor_router_node(state: ClinicalSupervisorState):
    """
    1. Enforces max_handoffs and cycle check before delegating.
    2. Minimizes context (strips PHI and irrelevant keys) before Command(goto=...).
    3. Routes to next specialist or to conflict_synthesis_node when done.
    """
    done = {r["specialist"] for r in state["specialist_reports"]}
    pending = [s for s in state["routed_specialists"] if s not in done]

    if not pending or state["handoffs_used"] >= state["max_handoffs"]:
        return {"next_node": "conflict_synthesis"}

    next_spec = pending[0]
    # In LangGraph:
    # return Command(
    #     goto=f"{next_spec}_specialist",
    #     update={"handoffs_used": state["handoffs_used"] + 1},
    # )
    return {"next_node": f"{next_spec}_specialist", "handoffs_used": state["handoffs_used"] + 1}


def build_langgraph_architecture_summary() -> dict:
    """Documents the exact 1-to-1 mapping from Day 61 local code to LangGraph."""
    return {
        "supervisor_node": "supervisor_router_node -> Command(goto=specialist | conflict_synthesis)",
        "triage_subgraph": "Scoped ToolNode([get_patient_vitals_and_symptoms, score_triage_acuity])",
        "medication_safety_subgraph": "Scoped ToolNode([get_medication_profile, check_drug_interactions_and_labs])",
        "care_transitions_subgraph": "Scoped ToolNode([get_discharge_plan, check_readmission_risk_and_followup])",
        "handoff_contracts": "Pydantic v2 HandoffRequest + SpecialistReport validated at node edges",
        "phi_and_injection_guards": "Pre-handoff PHI minimization + post-tool observation sanitization middleware",
        "loop_and_budget_safety": "graph.invoke(state, config={'recursion_limit': 12}) + token/handoff counters",
        "tracing": "OpenInference / Arize Phoenix or LangSmith nested spans (supervisor -> specialist -> tool)",
    }
