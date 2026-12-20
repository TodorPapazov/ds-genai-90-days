# Day 60 Reference Note: Snowflake Cortex Agents, Persistent State, and HITL Governance

> **Reference only (not run live).** This note connects Day 60's local SQLite state + HITL checkpoint design to Snowflake Cortex (covered in Days 36 to 40).

## 1. Mapping Day 60 Tables to Snowflake Governance Tables

In a hospital analytics or care-management deployment on Snowflake, the four local SQLite tables map directly to governed Snowflake tables inside a dedicated schema (for example, `CLINICAL_AI.AGENT_STATE`):

- `AGENT_CHECKPOINTS`: Stores `THREAD_ID`, `CHECKPOINT_ID`, `STEP`, `STATUS` (`running`, `paused_for_approval`, `completed`, `rejected`), and `STATE_VARIANT` (VARIANT JSON) with row-level access policies by department.
- `CLINICIAN_LONG_TERM_MEMORY`: Stores clinician preferences, department rules, and follow-up checklists with `TTL_DAYS` and `EXPIRES_AT`. Apply a pre-insert PHI check (or Snowflake Cortex Guard / dynamic data masking policy) so raw patient identifiers never land in workflow memory.
- `EXECUTED_WRITES_LEDGER`: Stores `IDEMPOTENCY_KEY` as a unique key so retried approvals or webhook replays never create duplicate outreach tickets or registry flags.
- `HITL_AUDIT_LOG`: Append-only table recording `HITL_INTERRUPT`, `HITL_APPROVE`, `HITL_EDIT`, `HITL_EDIT_BLOCKED`, and `HITL_REJECT` with `REVIEWER_ID` and timestamp for compliance review.

## 2. Snowflake Cortex Agents + HITL Pattern

When orchestrating with Snowflake Cortex Agents (combining Cortex Search over clinical guidelines and Cortex Analyst over structured discharge tables):

1. Read tools execute automatically inside the agent loop.
2. Any write or external action (queuing outreach, creating a care-management task) returns a structured `ApprovalRequest` payload and writes a `paused_for_approval` row to `AGENT_CHECKPOINTS`.
3. A clinician reviews the request in a Streamlit in Snowflake (SiS) app and submits `approve`, `edit`, or `reject`.
4. Edited parameters are re-validated through strict schema and PHI checks before calling the governed stored procedure or external integration.

## 3. Warehouse Sizing and Credit Awareness

- Always use an **X-Small** warehouse for state checkpoint reads/writes and Streamlit review queues.
- Set **AUTO_SUSPEND = 60** seconds and **AUTO_RESUME = TRUE** so idle approval queues do not burn compute credits while waiting for a clinician.
- Monitor Cortex token credits separately from warehouse compute credits, and prune expired long-term memory rows with a lightweight scheduled task.
