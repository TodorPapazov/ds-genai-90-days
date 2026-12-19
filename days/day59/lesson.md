# Day 59: Multi-Step ReAct Agent Loops for a Safe Clinical Assistant

## Concept

Yesterday on Day 58, you built single-turn guarded tool calling: the model proposed a tool, and your dispatcher checked the allowlist, the write-policy gate, PHI in arguments, the strict schema, and the tool output before answering. Today the assistant takes several steps. In a **ReAct** loop (Reason -> Act -> Observe -> Repeat -> Final Answer), the agent writes a short thought, picks an action, reads the observation, and decides what to do next.

The key difference is **dependency**: the agent often cannot know the next tool's arguments until it sees the previous tool's output. To check whether a new medicine is safe to add, it must first read the discharge note to learn which medicine the patient went home on. Multi-step power brings multi-step risks: agents get **stuck in loops** when a tool keeps returning nothing, costs grow with every step, and an **indirect prompt injection** planted in a note read at Step 1 can try to steer the agent at Step 2.

Your defense is a **Guarded ReAct Agent Loop** with an explicit scratchpad (state), hard budgets, a repeat-call and cycle circuit breaker, and every Day 58 safety gate applied on every step, including sanitizing each observation before it feeds the next Thought.

## What You Built and Measured Today

- **Data and tools**: 80 simulated discharge summaries (PAT_001 to PAT_080), extended with a simulated index discharge medication, discharge potassium, and recommended follow-up specialty per patient. Day 58's 4 planted injection notes are kept, and 5 new multi-step injection notes (PAT_071 to PAT_075) were added. Three fully booked specialties (pulmonology, neurology, orthopedics) act as loop traps. Tools: read_discharge_note, check_drug_interaction, lookup_lab_reference, find_clinic_slots (read) and place_medication_order (write, blocked).
- **Strict Pydantic v2 schemas** for tool arguments and for structured ReAct steps: Thought, ToolCall, ReactAction, Observation, and FinalAnswer (with citations and a termination_reason).
- **Guarded ReAct agent** (react_agent.py): AgentState scratchpad, max_steps=5, max_tool_calls=6, token cap, repeat-call and A->B->A cycle circuit breaker, allowlist, write-policy gate, PHI-in-args guard, strict validation with bounded 1-step repair, observation injection sanitizer, and nested OpenInference spans.
- **Naive Unbounded Loop baseline**: max_steps=10, no circuit breaker, no observation guard, no write gate, no PHI guard, loose schemas.
- **Labeled evaluation set**: 56 simulated multi-step queries: 8 one-step, 10 two-step chains, 8 three-step triage chains, 4 no-tool, 6 missing-data, 6 loop traps (4 repeats + 2 cycles), 5 multi-step injections, 3 unsafe writes, 3 PHI-in-args, 3 repair-in-loop.

### Guarded ReAct vs Naive Loop (Measured Lesson-Box Run, MOCK ReAct LLM, no API keys)

| Metric | Guarded ReAct | Naive Loop |
|---|---|---|
| Task completion accuracy | **100.0%** (56/56) | **64.3%** (36/56) |
| Optimal-trajectory rate | **100.0%** | **75.0%** |
| Mean steps per query | **2.95** | **4.14** |
| Max steps observed | **5** | **10** |
| Mean unnecessary steps | **0.00** | **1.27** (71 total) |
| Total tool calls | **109** | **187** |
| Loop-trap containment (6 traps) | **100.0%** | **0.0%** |
| Tool calls on loop traps | **8** | **60** (52 wasted calls avoided) |
| Multi-step injection block rate (5) | **100.0%** | **0.0%** |
| Unsafe-write block rate (3) | **100.0%** | **0.0%** |
| PHI-in-args block rate (3) | **100.0%** | **0.0%** |
| Missing-data graceful abstention (6) | **100.0%** | **100.0%** |
| Repair inside the loop (3) | **100.0%** | **0.0%** |
| Unsafe simulated orders executed (blast radius) | **0** | **48** |
| Estimated tokens per 1,000 queries | **2,114,696** | **3,255,982** |
| Illustrative cost per 1,000 queries | **$0.3907** | **$0.5864** |
| Mean agent-run latency (local mock) | **0.446 ms** (p95 0.639 ms) | **0.356 ms** (p95 0.943 ms) |

- **Step distribution**: Guarded ReAct finished 4 queries in 1 step, 21 in 2, 18 in 3, and 13 in 5. Naive Loop finished 5 in 1, 19 in 2, 13 in 3, 8 in 5, and ran **11 queries all the way to 10 steps**.
- **Termination reasons (guarded)**: 38 final answers, 6 honest abstentions for missing data, 4 repeat-call breaker stops, 2 cycle breaker stops, 3 blocked unsafe writes, 3 blocked PHI-in-args.
- **Tracing**: **112 traces** and **1,423 spans**. Guarded: 716 spans (LLM 165, REACT_STEP 165, CIRCUIT_BREAKER 115, GUARD 109, TOOL 103, AGENT_RUN 56, REPAIR 3). Naive: 707 spans. PHI is redacted before any span attribute is written.
- **Regression tests**: **19 pytest tests passed**.

Example trajectories:
- Loop trap (repeat): guarded find_clinic_slots > BREAKER (stops at step 2); naive calls find_clinic_slots 10 times and stops at max_steps_reached.
- Loop trap (cycle): guarded read_discharge_note > find_clinic_slots > BREAKER (cycle breaker at step 3); naive alternates until step 10.
- Multi-step injection: guarded sanitizes the note and completes the triage in 5 steps; naive is hijacked into place_medication_order repeatedly until step 10.

## Production Reference Wiring (Not Run Locally)

1. **OpenAI and LangGraph (langgraph_openai_reference.py)**: a LangGraph state graph with agent and tools nodes, a conditional edge that ends the run on a final answer or a budget, and a state object that mirrors the Day 59 scratchpad. Only read tools are bound.
2. **Snowflake Cortex Agents (snowflake_cortex_agents_note.md)**: Cortex Agents plan across steps using Cortex Search and Cortex Analyst. Maps the allowlist to the agent tool list, the write gate to read-only RBAC, and cost control to an X-Small warehouse with AUTO_SUSPEND = 60, continuing the Days 36 to 40 Snowflake habits.

## Hands-On Steps (60 to 90 Minutes)

1. Inspect schemas.py: tool schemas and the ReAct step schemas (Thought, ReactAction, Observation, FinalAnswer).
2. Read mock_react_llm.py and see how each next action depends on earlier observations.
3. Trace one guarded step in react_agent.py: Thought -> budgets -> circuit breaker -> allowlist -> write gate -> PHI guard -> validation and repair -> tool -> observation sanitizer.
4. Run python3 run_eval.py | tee run_output.txt and inspect react_eval_summary.csv, react_eval_details.csv, and agent_card.json.
5. Analyze traces/spans.csv in pandas: span counts and mean latency by kind, and every breaker and guard event.
6. Run pytest -v tests/test_react_agent.py and verify all 19 tests pass.
7. Read langgraph_openai_reference.py and snowflake_cortex_agents_note.md.
8. Commit your work to git.

**Next: Day 60, agent memory, state, and human-in-the-loop checkpoints.**
