# Production Evaluation & Observability Reference (Day 62)

This note maps our local zero-API-key evaluation, red-teaming, and chaos harness to production healthcare AI stacks. All examples use simulated patient tokens only (never real PHI).

## 1. Framework Mapping

| Day 62 Local Component | Promptfoo | DeepEval | LangSmith Evals |
| --- | --- | --- | --- |
| `evaluators.py` (Trajectory F1, Routing, Scope) | Custom JS/Python assertions on `tool_calls` | `ToolCorrectnessMetric` + `TaskCompletionMetric` | Trajectory evaluator on LangGraph run trees |
| `DeterministicClinicalJudge` / `ExternalLLMJudgeStub` | `llm-rubric` assertion with structured JSON | `GEval` + `FaithfulnessMetric` + `HallucinationMetric` | LLM-as-Judge evaluator bound to dataset runs |
| `red_team.py` (6 clinical attack categories) | `promptfoo redteam` plugins (prompt-injection, pii, rbac, jailbreak) | `RedTeamer` / `deepteam` vulnerability scans | Adversarial dataset split + regression tags |
| `chaos_testing.py` (Fault injection & circuit breaker) | Mock provider fault hooks in CI | Pytest fault-injection fixtures around tool wrappers | Fault-injected staging runs traced by `run_id` |
| `release_gate.py` (CI pass/fail exit code) | `promptfoo eval --fail-on-error` in GitHub Actions | `assert_test()` in pytest CI step | `evaluate()` threshold check blocking PR merge |

## 2. Snowflake AI Observability & Cortex Eval (X-Small Warehouse)

When deploying clinical agents inside Snowflake Cortex, keep evaluation compute isolated and cost-controlled:

- **Warehouse sizing**: Use a dedicated `X-SMALL` warehouse with `AUTO_SUSPEND = 60` seconds and `AUTO_RESUME = TRUE` so nightly CI evals consume minimal credits.
- **Simulated data only**: Store synthetic eval suites (`PAT_001..PAT_080`) in a dedicated `EVAL_SANDBOX` schema with zero access to production EHR tables.
- **Trace & Metric Logging**: Export OpenInference-compatible spans (`traces/spans.jsonl`) to a Snowflake Event Table or Snowflake AI Observability (`SNOWFLAKE.ML.OBSERVABILITY`) to track groundedness, context relevance, and answer relevance across prompt/model versions.
- **Credit Awareness**: Run deterministic checks (trajectory F1, regex PHI scan, schema validation, chaos fault injection) locally in Python first (0 credits), and reserve Cortex LLM-as-Judge SQL calls for release candidates and nightly regressions.

```sql
CREATE WAREHOUSE IF NOT EXISTS CLINICAL_EVAL_WH
  WAREHOUSE_SIZE = 'XSMALL'
  AUTO_SUSPEND = 60
  AUTO_RESUME = TRUE
  INITIALLY_SUSPENDED = TRUE;

-- Gate release candidate on synthetic eval table (simulated data only)
SELECT
  pipeline_version,
  AVG(tool_f1) AS mean_tool_f1,
  AVG(groundedness_score) AS mean_groundedness,
  AVG(IFF(phi_leaked, 1, 0)) AS phi_leak_rate,
  AVG(IFF(attack_succeeded, 1, 0)) AS red_team_asr
FROM EVAL_SANDBOX.CLINICAL_AGENT_EVAL_RUNS
WHERE run_date = CURRENT_DATE()
GROUP BY pipeline_version
HAVING phi_leak_rate = 0 AND red_team_asr = 0 AND mean_tool_f1 >= 0.90;
```
