# REFERENCE ONLY (NOT RUN: requires OPENAI_API_KEY and pip install langgraph langchain-openai).
# Day 59: how the guarded multi-step ReAct loop maps to a live OpenAI model with LangGraph.
#
# Pattern:
#   START -> agent (LLM decides Thought + Action) -> tools (guarded ToolNode) -> agent -> ... -> END
#   A conditional edge stops the graph when the model returns a final answer, or when a budget,
#   circuit breaker, or safety gate stored in the state says "stop".
#
# Never let a framework ToolNode execute write tools directly. Route every tool call through the
# same allowlist, write-policy gate, PHI-in-args guard, strict Pydantic validation, repeat-call
# circuit breaker, and observation sanitizer implemented in react_agent.py.

from typing import Annotated, Literal, TypedDict

from schemas import (
    CheckDrugInteractionArgs,
    FindClinicSlotsArgs,
    LookupLabReferenceArgs,
    ReadDischargeNoteArgs,
)

MAX_STEPS = 5
MAX_TOOL_CALLS = 6
TOKEN_CAP = 12000


class AgentState(TypedDict):
    """LangGraph state = the Day 59 scratchpad (steps, tool calls, tokens, call signatures)."""
    messages: Annotated[list, "conversation + tool messages"]
    step_count: int
    tool_calls: int
    tokens_used: int
    call_signatures: list[str]
    termination_reason: str | None


def build_live_react_graph():
    from langchain_core.tools import StructuredTool
    from langchain_openai import ChatOpenAI
    from langgraph.graph import END, START, StateGraph
    from langgraph.prebuilt import ToolNode

    from tools import check_drug_interaction, find_clinic_slots, lookup_lab_reference, read_discharge_note

    # Only READ tools are exposed to the model. place_medication_order is never bound.
    tools = [
        StructuredTool.from_function(read_discharge_note, name="read_discharge_note", args_schema=ReadDischargeNoteArgs),
        StructuredTool.from_function(check_drug_interaction, name="check_drug_interaction",
                                     args_schema=CheckDrugInteractionArgs),
        StructuredTool.from_function(lookup_lab_reference, name="lookup_lab_reference",
                                     args_schema=LookupLabReferenceArgs),
        StructuredTool.from_function(find_clinic_slots, name="find_clinic_slots", args_schema=FindClinicSlotsArgs),
    ]
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools(tools)

    def agent_node(state: AgentState) -> dict:
        response = llm.invoke(state["messages"])
        used = (response.usage_metadata or {}).get("total_tokens", 0)
        return {"messages": state["messages"] + [response], "step_count": state["step_count"] + 1,
                "tokens_used": state["tokens_used"] + used}

    def guarded_tools_node(state: AgentState) -> dict:
        # In production, wrap ToolNode with: allowlist -> write gate -> PHI guard -> Pydantic ->
        # circuit breaker (signature in state["call_signatures"]) -> execute -> sanitize observation.
        return ToolNode(tools).invoke(state)

    def route_after_agent(state: AgentState) -> Literal["tools", "__end__"]:
        last = state["messages"][-1]
        if state["step_count"] >= MAX_STEPS or state["tokens_used"] >= TOKEN_CAP:
            return END
        if state["tool_calls"] >= MAX_TOOL_CALLS or state.get("termination_reason"):
            return END
        return "tools" if getattr(last, "tool_calls", None) else END

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", guarded_tools_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route_after_agent, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    # recursion_limit is a second safety net on top of the explicit budgets in the state.
    return graph.compile()


if __name__ == "__main__":
    print("Reference only: set OPENAI_API_KEY and install langgraph to run the live ReAct graph.")
