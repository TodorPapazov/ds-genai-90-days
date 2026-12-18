# Day 58: Tool Calling (Function Calling) for a Safe Clinical Assistant

**Plan:** 90-day Data Science + Gen AI learning plan (Day 58)  
**Time:** 60 to 90 minutes  
**Data:** 80 simulated de-identified discharge summaries (PAT_001 to PAT_080, including 4 planted indirect prompt injection test notes), plus simulated drug interaction, lab reference, and clinic follow-up slot tables. Zero real patient data and zero API keys required.

## What You Build Today

1. **4 Read-Only Clinical Tools + 1 Blocked Write Tool** (tools.py, clinical_data.py):
   - search_discharge_notes(patient_token, query, top_k) (read)
   - check_drug_interaction(drug_a, drug_b) (read)
   - lookup_lab_reference(lab_name, value, sex) (read)
   - get_followup_slots(specialty, within_days) (read)
   - place_medication_order(patient_token, drug, dose) (write, requires_approval=True, blocked by policy gate)
2. **Strict Pydantic v2 Tool Schemas + JSON Schema Export** (schemas.py):
   - extra="forbid", Literal enums, numeric bounds (ge/le), ^PAT_\d{3}$ regex pattern, and OpenAI strict=True JSON Schema export.
   - Contrasted against a naive/loose schema (LooseArgs) that lets bad arguments slip through.
3. **Tool Dispatcher, Policy Gate, 1-Step Repair, and Safety Guards** (dispatcher.py, guards.py):
   - Allowlist check (UNKNOWN_TOOL)
   - Read-only / approval policy gate (APPROVAL_REQUIRED, 100% block on write tools)
   - PHI-in-args guard (PHI_IN_ARGS blocks names, MRNs, SSNs, DOBs, phone numbers, emails)
   - Bounded 1-step self-repair on Pydantic validation errors
   - Indirect prompt injection guard on tool outputs (INJECTION_DETECTED)
   - Max tool-calls budget per turn (4) and parallel multi-tool execution
4. **OpenInference-Style Tracing** (tracer.py):
   - Records AGENT_TURN, LLM, GUARD, TOOL, and REPAIR spans with latency, token counts, list-price cost, validation status, and blocked flags to traces/spans.jsonl and traces/spans.csv.
5. **Evaluation Harness + Pytest Regression Suite** (run_eval.py, eval_dataset.py, tests/test_tool_calling.py):
   - 76 labeled clinical queries comparing guarded_strict vs naive_unguarded.
6. **Reference-Only Production Wiring (NOT RUN)**:
   - openai_langchain_reference.py: same Pydantic schemas wired into OpenAI tools= and LangChain StructuredTool / bind_tools.
   - snowflake_cortex_agents_note.md: how Snowflake Cortex Agents orchestrate Cortex Search + Cortex Analyst + UDF tools inside Snowflake.

## Step-by-Step (60 to 90 Minutes)

1. **Inspect the data and strict schemas (10 min):**
   Read schemas.py and tools.py. Notice how every tool has access="read" or access="write" and requires_approval.
2. **Trace one request through the dispatcher (15 min):**
   Read dispatcher.py and guards.py. Follow the 6 checkpoints: allowlist -> policy gate -> PHI check -> Pydantic strict validation + 1-step repair -> tool execution -> output injection scan.
3. **Run the evaluation harness (15 min):**
   python3 run_eval.py | tee run_output.txt
   Inspect tool_eval_summary.csv, tool_card.json, and traces/spans.csv in pandas.
4. **Run the pytest regression suite (10 min):**
   pytest -v tests/test_tool_calling.py
   Verify all 14 tests pass.
5. **Experiment (15 min):**
   - Add one new drug interaction pair in clinical_data.py and test it.
   - Add a new test case in tests/test_tool_calling.py that checks a critical lab flag (for example potassium=6.3).
6. **Review production references (10 min):**
   Read openai_langchain_reference.py and snowflake_cortex_agents_note.md.
7. **Commit your work (5 min):**
   git status
   git add .
   git commit -m "Day 58: clinical tool calling with strict Pydantic schemas, policy gates, guards, and tracing"
