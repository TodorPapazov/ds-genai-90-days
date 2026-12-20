# Day 60 Reference ONLY (not run live): LangGraph SqliteSaver + interrupt() + Command(resume=...) pattern.
# This file shows how our Day 60 SQLite checkpointer and HITL pause/resume map directly to LangGraph in production.
# Requires: pip install langgraph langgraph-checkpoint-sqlite

from typing import TypedDict, Optional
# from langgraph.checkpoint.sqlite import SqliteSaver
# from langgraph.graph import StateGraph, START, END
# from langgraph.types import Command, interrupt


class ClinicalGraphState(TypedDict):
    thread_id: str
    patient_token: str
    clinical_evidence: list[str]
    proposed_action: Optional[str]
    proposed_args: Optional[dict]
    idempotency_key: Optional[str]
    final_status: str


def propose_write_node(state: ClinicalGraphState) -> dict:
    """Prepare a validated write action and evidence before interrupting."""
    return {
        "proposed_action": "queue_followup_outreach",
        "proposed_args": {
            "patient_token": state["patient_token"],
            "specialty": "cardiology",
            "channel": "phone_clinic_line",
            "urgency": "urgent_48h",
        },
    }


def human_approval_node(state: ClinicalGraphState) -> dict:
    """
    Pause graph execution and persist checkpoint to SqliteSaver.
    The interrupt() payload is returned to the clinician review UI.
    """
    # decision = interrupt({
    #     "action": state["proposed_action"],
    #     "redacted_args": state["proposed_args"],
    #     "clinical_evidence": state["clinical_evidence"],
    #     "idempotency_key": state["idempotency_key"],
    # })
    decision = {"decision": "approve", "edited_args": None}

    if decision["decision"] == "reject":
        return {"final_status": "rejected"}

    final_args = dict(state["proposed_args"] or {})
    if decision["decision"] == "edit" and decision.get("edited_args"):
        final_args.update(decision["edited_args"])
        # Always re-validate edited_args through Pydantic + PHI/policy guards here!

    # Execute write tool once (guarded by idempotency_key in SQLite / database)
    return {"proposed_args": final_args, "final_status": "completed"}


# Production wiring (reference only):
# with SqliteSaver.from_conn_string("clinical_checkpoints.sqlite") as checkpointer:
#     builder = StateGraph(ClinicalGraphState)
#     builder.add_node("propose", propose_write_node)
#     builder.add_node("approve", human_approval_node)
#     builder.add_edge(START, "propose")
#     builder.add_edge("propose", "approve")
#     builder.add_edge("approve", END)
#     graph = builder.compile(checkpointer=checkpointer)
#
#     config = {"configurable": {"thread_id": "thr_pat_011"}}
#     paused = graph.invoke({"thread_id": "thr_pat_011", "patient_token": "PAT_011", "clinical_evidence": []}, config)
#     # Later, even after a process restart:
#     resumed = graph.invoke(Command(resume={"decision": "approve"}), config)
