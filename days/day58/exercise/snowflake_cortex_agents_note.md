# Snowflake Cortex Agents: Warehouse-Native Tool Calling (Reference Only, Not Run)

When healthcare data already lives in Snowflake (discharge summaries, lab reference tables, drug formulary tables, and clinic scheduling views), you do not have to move PHI out to an external orchestration server just to give an LLM tools. **Snowflake Cortex Agents** runs the tool-calling loop inside your Snowflake security boundary.

## How Day 58 Maps to Snowflake Cortex Agents

| Day 58 Local Tool | Snowflake Cortex Agents Equivalent |
| --- | --- |
| `search_discharge_notes` | **Cortex Search** service over unstructured clinical note chunks |
| `lookup_lab_reference`, `check_drug_interaction`, `get_followup_slots` | **Cortex Analyst** (semantic model -> verified SQL over structured tables) or **Custom SQL/Python UDF Tool** |
| `place_medication_order` (blocked write tool) | Enforced by **Snowflake RBAC**: grant the agent role `SELECT` only, never `INSERT` / `UPDATE` / `DELETE` or write stored procedures |
| `ToolTracer` (OpenInference spans) | **Snowflake AI Observability** (TruLens + Snowflake event table) |

## Cost and Governance Guardrails (Standard Practice)

1. **Warehouse sizing**: Use an `X-Small` warehouse for Cortex Search refreshes and Cortex Analyst SQL queries, with `AUTO_SUSPEND = 60` seconds and `AUTO_RESUME = TRUE`.
2. **Least-privilege RBAC**: Run the Cortex Agent under a dedicated read-only role (for example `CLINICAL_ASSISTANT_RO_ROLE`) with row-access policies and dynamic data masking on patient identifiers.
3. **Credit monitoring**: Track token and Cortex Agent spend weekly via:
   ```sql
   SELECT
     DATE_TRUNC('day', start_time) AS usage_day,
     function_name,
     model_name,
     SUM(tokens) AS total_tokens,
     SUM(token_credits) AS total_credits
   FROM SNOWFLAKE.ACCOUNT_USAGE.CORTEX_FUNCTIONS_USAGE_HISTORY
   WHERE start_time >= DATEADD('day', -14, CURRENT_TIMESTAMP())
   GROUP BY 1, 2, 3
   ORDER BY 1 DESC, 5 DESC;
   ```
4. **No external PHI egress**: Because Cortex Search, Cortex Analyst, and custom UDF tools all execute inside Snowflake, clinical notes and lab rows stay inside your governed Snowflake account.
