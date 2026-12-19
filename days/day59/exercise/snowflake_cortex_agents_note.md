# Day 59 Reference: Snowflake Cortex Agents Multi-Step Planning and Orchestration (NOT RUN)

This note is reference only. Nothing here was executed on the lesson box. It connects the Day 59
guarded ReAct loop to Snowflake Cortex Agents, building on Days 36 to 40 (Snowflake Cortex).

## How Cortex Agents plan across steps

A Cortex Agent answers a request by planning, choosing tools, observing tool results, and deciding
whether another tool call is needed before it writes the final response. That is the same
Reason -> Act -> Observe -> Repeat -> Final Answer loop you built today.

| Day 59 local concept | Snowflake Cortex Agents equivalent |
|---|---|
| read_discharge_note (unstructured notes) | Cortex Search service over de-identified discharge notes |
| check_drug_interaction, lookup_lab_reference, find_clinic_slots (tables) | Cortex Analyst semantic model, or custom SQL / Python stored procedures |
| Mock ReAct LLM | Agent orchestration model selected in the agent specification |
| Allowlist of tools | Only the tools listed in the agent tools and tool_resources specification |
| Write-policy gate (blocks place_medication_order) | Read-only role: SELECT and USAGE grants only, no INSERT or write-procedure grants |
| Step and tool-call budgets | Agent orchestration limits plus warehouse statement timeouts |
| Token and cost cap | Resource budgets, X-Small warehouse, AUTO_SUSPEND = 60 seconds |
| OpenInference spans (AGENT_RUN -> REACT_STEP -> LLM / TOOL / GUARD) | Snowflake AI Observability traces and agent planning events |

## Illustrative SQL (not executed)

    -- Days 36-40 habits: small warehouse, short auto-suspend, credit awareness.
    CREATE WAREHOUSE IF NOT EXISTS CLINICAL_AGENT_WH
      WAREHOUSE_SIZE = 'XSMALL'
      AUTO_SUSPEND = 60
      AUTO_RESUME = TRUE
      INITIALLY_SUSPENDED = TRUE;

    CREATE ROLE IF NOT EXISTS CLINICAL_AGENT_READER;
    GRANT USAGE ON WAREHOUSE CLINICAL_AGENT_WH TO ROLE CLINICAL_AGENT_READER;
    GRANT SELECT ON TABLE SIM_CLINICAL.PUBLIC.DISCHARGE_NOTES TO ROLE CLINICAL_AGENT_READER;
    -- No INSERT, UPDATE, or write-procedure grants: the write-policy gate lives in RBAC.

    -- Illustrative Cortex Agent definition (syntax varies by release; check current docs).
    CREATE OR REPLACE AGENT SIM_CLINICAL.PUBLIC.SAFE_CLINICAL_AGENT
      COMMENT = 'Read-only multi-step clinical assistant (simulated data)'
      FROM SPECIFICATION $$
      models:
        orchestration: auto
      instructions:
        response: "Cite note IDs and tool results. If data is missing, say so honestly."
        orchestration: "Use at most 5 planning steps. Never repeat an identical tool call."
      tools:
        - tool_spec: { type: cortex_search, name: discharge_note_search }
        - tool_spec: { type: cortex_analyst_text_to_sql, name: clinical_tables }
      $$;

## Safety checklist for a multi-step Cortex Agent

1. Expose only read tools to the agent; keep write procedures out of the tool list and out of the role grants.
2. Treat every Cortex Search passage as untrusted data: scan and sanitize retrieved text before it re-enters planning.
3. Keep PHI out of prompts and traces; use PAT_NNN tokens and masking policies on identifier columns.
4. Cap planning steps and tool calls, and log the termination reason for every run.
5. Watch credits: keep the warehouse X-Small with AUTO_SUSPEND = 60, and review
   SNOWFLAKE.ACCOUNT_USAGE.CORTEX_FUNCTIONS_USAGE_HISTORY and warehouse metering weekly.
6. Runaway loops are a cost risk: a stuck agent that repeats a lookup until a high step cap multiplies
   token and warehouse usage, which is why the repeat-call circuit breaker matters.
