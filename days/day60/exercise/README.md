# Day 60: Agent Memory, Persistent State, and Human-in-the-Loop (HITL) Checkpoints

Build a stateful clinical assistant that remembers context safely across turns, persists checkpoints in SQLite, blocks PHI before any long-term memory write, and pauses high-impact clinical actions for clinician approval (approve, edit with re-validation, or reject).

All clinical notes and IDs are 100% simulated. Zero external API keys are required.

## Architecture

1. **Two Memory Tiers (`memory_store.py`)**
   - **Short-term thread memory**: Bounded turn history with a strict token budget plus a structured `ClinicalWorkingSummary` so key discharge facts survive turn pruning.
   - **Long-term clinician memory**: Preferences, department rules, and follow-up checklists with TTL/retention metadata (`ttl_days`, `expires_at`) and a strict **PHI gate BEFORE SQLite storage**.
2. **SQLite Checkpointer & HITL Interrupts (`hitl_agent.py`)**
   - Write/high-impact tools (`queue_followup_outreach`, `flag_high_risk_readmission`) never auto-execute.
   - The agent saves a `paused_for_approval` checkpoint with a structured `ApprovalRequest` (action, redacted args, clinical evidence citations, risk tier, and deterministic `idempotency_key`).
   - On resume (including after a simulated process restart), the clinician chooses `approve`, `edit` (re-validated via Pydantic v2 + PHI/policy guards), or `reject`.
   - Replaying an already-approved checkpoint returns the cached receipt without duplicating the write.
3. **Observability (`tracer.py`)**
   - Nested OpenInference-style JSON/CSV spans (`AGENT_RUN`, `MEMORY_READ`, `MEMORY_WRITE`, `TOOL`, `GUARD`, `CHECKPOINT_LOAD`, `CHECKPOINT_SAVE`, `HITL_INTERRUPT`, `HITL_RESUME`) with PHI redacted.

## Quick Start (60 to 90 Minutes)

```bash
# 1. Run the 56-scenario evaluation (Stateful + HITL vs Naive Stateless)
python3 run_eval.py

# 2. Run the pytest suite
pytest -v tests/

# 3. Inspect outputs
cat hitl_eval_summary.csv
cat agent_card.json
head -n 5 traces/spans.jsonl
```

## Reference Files (Not Run Live)

- `langgraph_hitl_reference.py`: How LangGraph `SqliteSaver` + `interrupt()` + `Command(resume=...)` implements the same pattern in production.
- `snowflake_hitl_note.md`: How to map these state and audit tables to Snowflake Cortex Agents (X-Small warehouse, 60-second auto-suspend, credit awareness).

## Git Commit Steps

```bash
git status
git add days/day60 days/days.json
git commit -m "Add Day 60: Agent memory, persistent state, and HITL checkpoints"
git push origin main
```
