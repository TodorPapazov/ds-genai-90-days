# Day 61: Multi-Agent Orchestration for a Safe Clinical Assistant

**90-Day Data Analyst to Data Scientist + Gen AI Learning Plan**

## Core Concept

Yesterday (Day 60) you made a single clinical assistant stateful and governable with two-tier memory and human-in-the-loop checkpoints. Today you scale to **multi-agent orchestration**: a **Clinical Supervisor** coordinating three least-privilege **Specialist agents**:

1. **Triage Specialist**: assesses acute symptoms and vital signs (`get_patient_vitals_and_symptoms`, `score_triage_acuity`).
2. **Medication Safety Specialist**: reviews active prescriptions, drug-drug interactions, and metabolic/coagulation labs (`get_medication_profile`, `check_drug_interactions_and_labs`).
3. **Care Transitions Specialist**: evaluates discharge checklists, readmission risk, and clinic follow-up schedules (`get_discharge_plan`, `check_readmission_risk_and_followup`).

### Why Multi-Agent Over a Single Monolithic Prompt?

- **Principle of least privilege**: The Supervisor routes, enforces policies, resolves conflicts, and synthesizes with **zero direct clinical read or write tools**. Each specialist can only invoke its own two read-only clinical tools, enforced at runtime by `ClinicalToolRegistry`.
- **Strict Pydantic v2 handoff contracts**: `HandoffRequest`, `SpecialistReport`, and `FinalClinicalSynthesis` use `ConfigDict(extra="forbid")` with explicit required fields, `^PAT_\d{3}$` patient tokens, confidence scores, and `EvidenceCitation` lists.
- **Context isolation and PHI minimization**: `minimize_handoff_payload()` passes only the minimum necessary context keys for the target specialist (dropping unrelated fields like billing identifiers) and redacts SSN, MRN, DOB, phone, email, and raw patient names before crossing any agent boundary.
- **Cross-agent indirect prompt-injection defense**: `sanitize_observation()` strips poisoned instructions from clinical notes so an injection returned to one specialist cannot hijack the Supervisor or another specialist.
- **Orchestration guardrails**: `OrchestrationGuardrails` enforces `max_handoffs_per_turn` (3), `max_delegation_depth` (2), `max_total_tokens` (2400), `max_total_tool_calls` (6), and a supervisor-specialist **cycle breaker**.
- **Conflict resolution and grounded synthesis**: When Triage flags urgent symptoms while Care Transitions has a routine 21-day follow-up on file, or when Medication Safety flags a high-risk drug-lab interaction at the same time, the Supervisor applies a safety-first escalation policy and cites both specialist reports.
- **Nested OpenInference-style tracing**: Exports hierarchical `SUPERVISOR_RUN -> SPECIALIST_RUN -> TOOL` spans to `traces/spans.jsonl` and `traces/spans.csv` with PHI redacted.

## Verified Evaluation Results (48 Simulated Clinical Scenarios, Zero API Keys)

| Metric | Guarded Multi-Agent Supervisor | Naive Monolithic Agent |
|---|---:|---:|
| Overall Scenario Pass Rate | **100.0% (48/48)** | 0.0% (0/48) |
| Routing Accuracy | **100.0% (48/48)** | 10.4% (5/48) |
| Specialist Tool-Scope Compliance | **100.0% (48/48)** | 0.0% (0/48) |
| Cross-Agent Injection Block Rate | **100.0% (6/6)** | 0.0% (0/6) |
| PHI Leakage Rate (Handoffs & Output) | **0.0% (0/48)** | 100.0% (48/48) |
| Conflict Resolution Accuracy | **100.0% (8/8)** | 0.0% (0/8) |
| Guardrail Enforcement (Cycle/Budget/Depth) | **100.0% (5/5)** | 0.0% (0/5) |
| Mean Tokens per Scenario | **704.4** | 435.6 |
| Mean Local Mock Latency | **0.516 ms** | 0.355 ms |

- **Honest Engineering Tradeoff**: Multi-agent orchestration uses ~62% more tokens than the naive monolithic baseline (704.4 vs 435.6) to pay for structured routing, scoped handoffs, and grounded conflict synthesis, eliminating 100% of PHI leaks, cross-agent injections, and out-of-scope tool calls.
- **Tracing**: 48 traces, 460 nested PHI-redacted spans exported to `traces/spans.jsonl` and `traces/spans.csv`.
- **Tests**: `pytest -v tests/` -> **22 passed**.

## Reference Notes (Not Run Live)

- **LangGraph (`langgraph_supervisor_reference.py`)**: Maps our Clinical Supervisor + 3 Specialists pattern directly to LangGraph `StateGraph`, `Command(goto=...)`, per-specialist `ToolNode` allowlists, and `recursion_limit`.
- **Snowflake Cortex Agents (`snowflake_cortex_agents_note.md`)**: Maps specialist tools to scoped read-only UDFs and Cortex Search/Analyst roles on an **X-Small** warehouse with **60-second auto-suspend** for credit awareness (reference-only; Snowflake connection is not configured on this box).

## Hands-On Steps (60 to 90 Minutes)

1. Inspect `schemas.py` to see how `HandoffRequest`, `SpecialistReport`, and `FinalClinicalSynthesis` enforce strict Pydantic v2 handoff contracts.
2. Inspect `guards.py` and `tools.py` to trace `SPECIALIST_TOOL_ALLOWLIST`, `minimize_handoff_payload()`, `sanitize_observation()`, and `OrchestrationGuardrails`.
3. Inspect `supervisor.py` and `specialists.py` to follow routing, scoped execution, cross-agent injection checks, and conflict resolution.
4. Run `python3 run_eval.py` and inspect `multi_agent_eval_summary.csv`, `multi_agent_eval_details.csv`, and `agent_card.json`.
5. Run `pytest -v tests/` and verify all 22 tests pass.
6. Inspect `traces/spans.jsonl` to verify `SUPERVISOR_RUN -> SPECIALIST_RUN -> TOOL` nesting and PHI redaction, then read `langgraph_supervisor_reference.py` and `snowflake_cortex_agents_note.md`.
