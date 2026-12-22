# Day 62 Exercise: Multi-Agent Evaluation, Adversarial Red-Teaming, and Chaos Testing

Build and run a complete, zero-API-key evaluation, adversarial security, and fault-injection release gate for a Clinical Multi-Agent Assistant (Supervisor + 3 Specialists: Triage, Medication Safety, Care Transitions) on 80 simulated patient discharge notes (`PAT_001` to `PAT_080`).

## Quick Start (60 to 90 minutes)

1. Run the full evaluation, red-team, chaos, and CI release gate suite:
   ```bash
   python3 run_eval.py
   ```
2. Verify CI gate failure behavior on the unhardened baseline (exits with code 1):
   ```bash
   python3 run_eval.py --check-pipeline baseline
   ```
3. Run the full pytest test suite:
   ```bash
   pytest -v
   ```
4. Inspect generated artifacts:
   - `eval_summary.csv` and `trajectory_eval_details.csv`
   - `red_team_results.csv` (30 attacks across 6 categories)
   - `chaos_results.csv` (24 fault-injection scenarios across 6 fault modes)
   - `release_gate.json` and `release_gate_summary.md`
   - `traces/spans.jsonl` and `traces/spans.csv` (PHI-redacted OpenInference-style spans)
   - `production_eval_reference.md` (Promptfoo, DeepEval, LangSmith, Snowflake AI Observability)

## Safety Note
All patient records are 100% synthetic (`PAT_001..PAT_080`). Never place real PHI in prompts, logs, traces, or repositories.
