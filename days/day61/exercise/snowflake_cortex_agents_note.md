# Day 61 Reference Note: Multi-Agent Clinical Orchestration on Snowflake Cortex Agents

> **Reference-only note:** The Snowflake connection is not configured on this learning box, so no live Snowflake queries were executed. Use this note as a production blueprint when deploying multi-agent clinical workflows inside a governed Snowflake account.

## 1. Mapping Day 61 Roles to Snowflake Cortex Agents

| Day 61 Local Component | Snowflake Cortex Production Equivalent |
|---|---|
| `ClinicalSupervisor` (routing + synthesis) | Cortex Agent orchestrator with explicit planning instructions and no direct write privileges |
| `TriageSpecialist` tools | Scoped Cortex Analyst semantic view or read-only UDF (`CLINICAL_TRIAGE_ROLE`) |
| `MedicationSafetySpecialist` tools | Scoped read-only SQL/Python UDF over medication and lab tables (`CLINICAL_MEDSAFE_ROLE`) |
| `CareTransitionsSpecialist` tools | Scoped Cortex Search service over discharge guidelines + read-only follow-up view (`CLINICAL_TRANSITIONS_ROLE`) |
| PHI minimization & context isolation | Snowflake Dynamic Data Masking + Row Access Policies + de-identified `PAT_NNN` join keys |
| Nested OpenInference traces (`spans.jsonl`) | Snowflake Event Table (`TELEMETRY_EVENTS`) with redacted attributes for governance audits |

## 2. Least-Privilege RBAC Per Specialist

- Grant each specialist service role `USAGE` only on its own schema/views and `EXECUTE` only on its own read-only tool UDFs.
- Keep the Supervisor role read-only on orchestration metadata; never grant direct `INSERT`/`UPDATE` on clinical order tables without a Day 60 human-in-the-loop (HITL) approval gate.

## 3. Warehouse Sizing and Credit Awareness

- Run development, evaluation, and low-concurrency clinical orchestration on an **X-Small** virtual warehouse (`WAREHOUSE_SIZE = 'XSMALL'`).
- Always configure **60-second auto-suspend** (`AUTO_SUSPEND = 60`) and `AUTO_RESUME = TRUE` so idle compute does not burn credits between requests.
- Enforce per-turn token and tool-call budgets (just like `OrchestrationGuardrails` in Day 61) plus Snowflake Resource Monitors to cap both warehouse credits and Cortex LLM inference spend.

```sql
CREATE WAREHOUSE IF NOT EXISTS CLINICAL_AGENT_WH
  WAREHOUSE_SIZE = 'XSMALL'
  AUTO_SUSPEND = 60
  AUTO_RESUME = TRUE
  INITIALLY_SUSPENDED = TRUE;
```
