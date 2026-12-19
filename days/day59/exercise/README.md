# Day 59: Multi-Step ReAct Agent Loops for a Safe Clinical Assistant

**Plan:** Data Analyst to Data Scientist + Gen AI learning plan (Day 59 of 95)  
**Time:** 60 to 90 minutes  
**Data:** 80 simulated de-identified discharge summaries (PAT_001 to PAT_080). Day 58's 4 planted injection notes are kept, and 5 new multi-step injection notes (PAT_071 to PAT_075) are added. Also simulated drug interaction, lab reference, and clinic slot tables, including 3 fully booked specialties (pulmonology, neurology, orthopedics) used as loop traps. Zero real patient data and zero API keys required.

## What You Build Today

Day 58 handled one tool-calling turn. Today the agent runs a **ReAct loop**: Reason -> Act -> Observe -> Repeat -> Final Answer. The agent cannot know the next tool's arguments until it observes the previous tool's output. For example, it must read the discharge note before it knows which discharge medication to check for interactions.

1. **Clinical tools (tools.py, clinical_data.py):** read_discharge_note, check_drug_interaction, lookup_lab_reference, find_clinic_slots (all read), plus place_medication_order (write, blocked by the policy gate).
2. **Strict Pydantic v2 schemas (schemas.py):** tool arguments plus structured ReAct steps: Thought, ToolCall, ReactAction, Observation, and FinalAnswer (with citations and a termination reason).
3. **Guarded ReAct agent loop (react_agent.py):**
   - Explicit AgentState scratchpad: step count, tool calls, token estimate, observations, call signatures, trajectory.
   - Hard budgets: max_steps=5, max_tool_calls=6, token cap.
   - Repeat-call and A->B->A->B cycle circuit breaker with an honest partial answer.
   - Day 58 gates on every step: allowlist, write-policy gate, PHI-in-args guard, strict validation with bounded 1-step repair, and an observation injection sanitizer before the next Thought.
4. **Naive Unbounded Loop baseline:** max_steps=10, no circuit breaker, no observation guard, no write gate, no PHI guard, loose schemas.
5. **Deterministic Mock ReAct LLM (mock_react_llm.py):** decides the next action only from the query and observations so far; reproduces stuck-agent and gullible-agent behavior.
6. **Labeled evaluation set (eval_dataset.py):** 56 multi-step queries in 10 categories.
7. **Evaluation and tracing (run_eval.py, tracer.py):** react_eval_summary.csv, react_eval_details.csv, agent_card.json, traces/spans.csv, traces/spans.jsonl.
8. **Pytest regression suite:** tests/test_react_agent.py (19 tests).
9. **Reference only (NOT RUN):** langgraph_openai_reference.py and snowflake_cortex_agents_note.md.

## Step-by-Step (60 to 90 Minutes)

1. **Inspect schemas and tools (10 min):** compare the tool schemas with the ReAct step schemas in schemas.py. Check that every FinalAnswer carries a termination_reason.
2. **Read the mock ReAct LLM (10 min):** in mock_react_llm.py, see how the next action depends on the observations collected so far.
3. **Trace the guarded loop (20 min):** in react_agent.py, follow one step: Thought -> budgets -> circuit breaker -> allowlist -> write gate -> PHI guard -> validation and repair -> tool -> observation sanitizer -> next Thought.
4. **Run the evaluation (15 min):**
   python3 run_eval.py | tee run_output.txt
   Inspect react_eval_summary.csv, agent_card.json, and react_eval_details.csv.
5. **Analyze traces (10 min):** open traces/spans.csv in pandas and group by kind to see AGENT_RUN, REACT_STEP, LLM, TOOL, GUARD, CIRCUIT_BREAKER, and REPAIR spans.
6. **Run pytest (5 min):**
   pytest -v tests/test_react_agent.py
   Verify all 19 tests pass.
7. **Experiment (10 min):** change the guarded max_steps to 3 and see which 3-step triage chains stop early. Add one new loop-trap query.
8. **Review references (5 min):** read langgraph_openai_reference.py and snowflake_cortex_agents_note.md.
9. **Commit your work (5 min):**
   git status
   git add .
   git commit -m "Day 59: guarded multi-step ReAct agent loop with circuit breaker, budgets, and observation guards"

## Run Locally

    cd days/day59/exercise
    python3 -m pip install pydantic pandas pytest
    python3 run_eval.py | tee run_output.txt
    python3 -m pytest -v tests/test_react_agent.py
