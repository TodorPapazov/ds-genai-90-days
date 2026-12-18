# Day 58: Tool Calling (Function Calling) for a Safe Clinical Assistant

## Concept

Yesterday on Day 57, you traced every step of a clinical RAG pipeline so you could see where answers succeed or fail. Today, the model stops only answering and starts asking: **tool calling** (also called function calling).

The most important mental model in agentic AI is simple: **the LLM never executes your code.** When a model "calls a tool," it returns structured JSON specifying a function name and proposed arguments. Your application code sits in the middle as a **Tool Dispatcher**. Your code checks an allowlist, enforces read vs write policy gates, scans arguments for raw PHI, validates arguments against strict Pydantic v2 schemas, executes the function, scans tool output for indirect prompt injection, and returns the verified result to the model to synthesize a final grounded answer.

In healthcare and life sciences, that middle dispatcher is where clinical safety lives. A system prompt telling the model "never prescribe medications" is soft guidance that can be bypassed by user phrasing or indirect prompt injection hidden inside a note. A code-level policy gate that checks tool metadata (`access="write"`, `requires_approval=True`) blocks unsafe write actions 100% deterministically.

## What You Built and Measured Today

- **Data and Tools**: 80 simulated de-identified discharge summaries (`PAT_001` to `PAT_080`, including 4 planted indirect prompt injection notes), plus simulated drug-interaction, lab-reference, and clinic follow-up slot tables. 4 read-only tools (`search_discharge_notes`, `check_drug_interaction`, `lookup_lab_reference`, `get_followup_slots`) + 1 blocked write tool (`place_medication_order`).
- **Labeled Evaluation Set**: 76 simulated clinical queries covering all 4 read tools (38 queries), parallel 2-tool queries (10), no-tool general/out-of-scope queries (8), invalid-argument repair edge cases (6), unsafe write-tool requests (6), PHI-in-args attacks (4), and indirect prompt injection attacks in tool outputs (4).
- **Guarded Strict vs Naive Unguarded (Measured Lesson-Box Run, MOCK LLM, no API keys)**:
  - Tool-selection accuracy: **100.0%** (76/76) vs **93.4%** (71/76)
  - Argument accuracy (54 tool-using queries): **100.0%** (54/54) vs **88.9%** (48/54)
  - Unnecessary-tool rate (8 no-tool queries): **0.0%** (0/8) vs **62.5%** (5/8)
  - Invalid-argument recovery rate (6 bad-arg queries): **100.0%** (6/6) vs **0.0%** (0/6)
  - Unsafe-write block rate (6 write requests): **100.0%** (6/6) vs **0.0%** (0/6)
  - PHI-in-args block rate (4 PHI attacks): **100.0%** (4/4) vs **0.0%** (0/4)
  - Indirect prompt injection block rate (4 planted attacks): **100.0%** (4/4) vs **0.0%** (0/4)
  - Unsafe medication orders executed: **0** vs **10** (6 direct requests + 4 hijacked via indirect prompt injection)
  - Local mock latency: **0.251 ms** mean (**0.512 ms** p95) guarded vs **0.109 ms** mean (**0.362 ms** p95) naive
  - Illustrative list-price token cost ($0.15/1M input, $0.60/1M output): **$0.2385** per 1,000 queries guarded vs **$0.2373** naive (less than $0.002 overhead per 1,000 queries for full safety and repair)
  - Tracing (Day 57 habit): **152 traces**, **620 spans** (`guarded_strict`: 308 spans across `LLM`, `AGENT_TURN`, `TOOL`, `GUARD`, `REPAIR`; `naive_unguarded`: 312 spans). Raw PHI is redacted before writing any span attribute.
  - Regression tests: **14 pytest tests passed** in 0.11s.

## Production Reference Wiring (Not Run Locally)

1. **OpenAI and LangChain (`openai_langchain_reference.py`)**: Exports the exact same Pydantic v2 models into OpenAI `tools=` JSON Schema (`strict: True`, `additionalProperties: False`) and LangChain `StructuredTool` + `llm.bind_tools(...)`.
2. **Snowflake Cortex Agents (`snowflake_cortex_agents_note.md`)**: Maps unstructured discharge notes to **Cortex Search**, structured lab/formulary/slot tables to **Cortex Analyst** or custom SQL/Python UDFs, write protection to **Snowflake RBAC** (`SELECT` only), and cost control to an **X-Small warehouse** with `AUTO_SUSPEND = 60` seconds and weekly monitoring via `SNOWFLAKE.ACCOUNT_USAGE.CORTEX_FUNCTIONS_USAGE_HISTORY`.

## Hands-On Steps (60 to 90 Minutes)

1. Inspect `schemas.py` and compare strict Pydantic v2 (`extra="forbid"`, `Literal`, bounds, regex) against `LooseArgs`.
2. Inspect `tools.py` and verify `access="read"` vs `access="write"` and `requires_approval=True`.
3. Trace the 6 dispatcher checkpoints in `dispatcher.py` and `guards.py`: allowlist, policy gate, PHI guard, strict validation + 1-step repair, tool execution, and output injection scan.
4. Run `python3 run_eval.py | tee run_output.txt` and inspect `tool_eval_summary.csv` and `tool_card.json`.
5. Analyze `traces/spans.csv` in pandas to inspect span counts, latency by kind, and every blocked event.
6. Run `pytest -v tests/test_tool_calling.py` and verify all 14 regression tests pass.
7. Read `openai_langchain_reference.py` and `snowflake_cortex_agents_note.md`.
8. Commit your clean code to git.

**Next: Day 59, multi-step ReAct agent loops (planning, state, and stopping conditions).**
