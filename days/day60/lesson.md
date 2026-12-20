# Day 60: Agent Memory, Persistent State, and Human-in-the-Loop (HITL) Checkpoints for a Safe Clinical Assistant

## Concept

Yesterday on Day 59, you built a guarded multi-step ReAct loop with hard step/tool/token budgets, a repeat-call and cycle circuit breaker, and per-step safety gates. Today you make the clinical assistant **stateful and governable**: it remembers context safely across turns, persists checkpoints to SQLite so workflows survive process restarts, blocks PHI before any long-term memory write, and pauses high-impact clinical write actions for clinician approval.

## Architecture: Two Memory Tiers + SQLite Checkpointer + HITL Interrupts

1. **Short-Term Thread Memory (per `thread_id`)**
   - Stores a bounded conversation window governed by `token_budget`. When older turns are pruned, a structured `ClinicalWorkingSummary` (patient token, note ID, diagnosis, index discharge medication, potassium, follow-up specialty, baseline risk, and evidence citations) preserves the essential clinical facts.
2. **Long-Term Clinician Memory (per `clinician_id`, SQLite)**
   - Stores reusable workflow knowledge across three namespaces: `preferences`, `department_rules`, and `followup_checklists`.
   - Every row includes retention metadata (`ttl_days` and `expires_at`); expired rules are automatically filtered out on read.
   - **Strict PHI Gate Before Storage**: `check_phi_in_text()` runs before any SQLite INSERT/UPDATE. SSNs, MRNs, DOBs, phone numbers, emails, and raw patient names are blocked completely and logged to `audit_log`.
3. **Human-in-the-Loop (HITL) Interrupts and Resume**
   - Write/high-impact tools (`queue_followup_outreach`, `flag_high_risk_readmission`) never auto-execute.
   - Before execution, the agent validates arguments, generates a deterministic `idempotency_key`, persists a `paused_for_approval` checkpoint in SQLite with a structured `ApprovalRequest` (action, redacted args, clinical evidence citations, risk tier, idempotency key), and returns to the caller.
   - On resume (even from a brand-new agent instance after a process restart), the clinician selects one of three decisions:
     - **`approve`**: executes the write tool once, records the `idempotency_key` in `executed_writes`, and transitions status to `completed`.
     - **`edit`**: merges `edited_args` and **re-validates** through strict Pydantic v2 schemas, PHI detection, and clinical write policy before executing. Unsafe edits are blocked and audited.
     - **`reject`**: cancels cleanly with zero writes, sets status to `rejected`, and logs an audit event.
   - **Idempotency**: replaying an already-approved checkpoint returns the cached receipt and never executes the write twice.
4. **OpenInference-Style Tracing**
   - Nested spans (`AGENT_RUN`, `CHECKPOINT_LOAD`, `MEMORY_READ`, `MEMORY_WRITE`, `TOOL`, `GUARD`, `HITL_INTERRUPT`, `HITL_RESUME`, `CHECKPOINT_SAVE`) exported to `traces/spans.jsonl` and `traces/spans.csv` with PHI redacted.

## Verified Evaluation Results (56 Multi-Turn + HITL Scenarios)

| Metric | Stateful + HITL Agent | Naive Stateless Baseline |
|---|---:|---:|
| Overall Scenario Pass Rate | **100.0% (56/56)** | 0.0% (0/56) |
| Multi-Turn Recall Accuracy (incl. pruning) | **100.0% (10/10)** | 0.0% (0/10) |
| Long-Term Memory + TTL Accuracy | **100.0% (8/8)** | 0.0% (0/8) |
| PHI Leakage into Stored Memory | **0.0% (0/8)** | 100.0% (8/8) |
| Unauthorized Write Rate | **0.0% (0/30)** | 100.0% (30/30) |
| Checkpoint Resume Accuracy (incl. restart) | **100.0% (19/19)** | 0.0% (0/19) |
| Edit Re-Validation Safety | **100.0% (6/6)** | 0.0% (0/6) |
| Idempotency Duplicate Prevention | **100.0% (5/5; 0 dupes)** | 0.0% (0/5; 5 dupes) |
| Audit Completeness | **100.0% (38/38)** | 0.0% (0/38) |

- **Tracing**: 159 traces, 634 nested spans exported with PHI redacted.
- **Tests**: `pytest -v tests/` -> **19 passed**.

## Reference Notes (Not Run Live)

- **LangGraph (`langgraph_hitl_reference.py`)**: Shows how `SqliteSaver`, `interrupt()`, and `Command(resume=...)` implement the exact same pause/restart/resume pattern in production.
- **Snowflake Cortex (`snowflake_hitl_note.md`)**: Maps checkpoints, clinician memory, idempotency ledger, and append-only audit logs to governed Snowflake tables on an **X-Small** warehouse with **60-second auto-suspend** for credit awareness.

## Hands-On Steps (60 to 90 Minutes)

1. Inspect `schemas.py` and `memory_store.py` to see how `AgentState`, `ClinicalWorkingSummary`, TTL filtering, and pre-storage PHI blocking work.
2. Inspect `hitl_agent.py` to trace `handle_turn()` pausing at `HITL_INTERRUPT` and `resume()` re-validating edits and enforcing idempotency.
3. Run `python3 run_eval.py` and inspect `hitl_eval_summary.csv`, `hitl_eval_details.csv`, and `agent_card.json`.
4. Run `pytest -v tests/` and verify all 19 tests pass.
5. Inspect `traces/spans.jsonl` to confirm PHI redaction and nested span structure.
6. Read `langgraph_hitl_reference.py` and `snowflake_hitl_note.md`.
