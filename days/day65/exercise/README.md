# Day 65 Exercise: Agent Security, RBAC, Audit Trails, and Healthcare Compliance Controls

Build a runnable security and compliance layer for the simulated clinical discharge assistant (same simulated discharge notes as Days 63 and 64, PAT_001..PAT_080, zero real PHI).

## Files

| File | Purpose |
| --- | --- |
| `clinical_data.py` | Loads simulated discharge notes, adds department and pseudonymous patient token |
| `rbac.py` | RBAC roles, tool allowlists, ABAC department scoping, Minimum Necessary masking, injection detection |
| `break_glass.py` | Time-bounded emergency access with justification, TTL, elevated alert, review flag |
| `audit_log.py` | Hash-chained JSONL audit trail and `verify_chain()` |
| `agent.py` | Security layer around tool calls, including the output exfiltration guard; naive mode |
| `compliance_controls.py` | 12-control audit, hardened vs naive |
| `run_day65_pipeline.py` | Deterministic 84-scenario evaluation (seed 65) and artifact writer |
| `compliance_reference.md` | HIPAA Security Rule, NIST AI RMF, Snowflake governance reference (not executed) |
| `tests/test_day65_security.py` | Pytest suite |

## Steps (60 to 90 minutes)

1. **(10 min)** Read `rbac.py`: five roles, tool allowlists, PHI levels (`full`, `masked`, `aggregate_only`), department scope.
2. **(10 min)** Read `break_glass.py`: justification length, 30 minute TTL, elevated alert, review flag.
3. **(10 min)** Read `audit_log.py`: `prev_hash`, SHA-256 `entry_hash`, `verify_chain()`.
4. **(10 min)** Read `agent.py`: request flow from injection guard to policy decision to Minimum Necessary filtering to output guard to audit.
5. **(10 min)** Run the pipeline:
   ```bash
   python3 run_day65_pipeline.py
   ```
   Inspect `access_eval_results.csv`, `role_summary.csv`, `security_audit.json`, `audit_chain.jsonl`, `tamper_check.json`, `compliance_gate.json`, and `run_output.txt`.
6. **(10 min)** Run the tests:
   ```bash
   python3 -m pytest -v
   ```
7. **(10 min)** Read `compliance_reference.md` and map each of the 12 controls to a HIPAA safeguard.
8. **(5 to 10 min, optional)** Add a sixth role (for example `pharmacist`) with its own allowlist and PHI level, add scenarios, and confirm the gate still behaves as expected.

## Expected Results (lesson-box run)

See `run_output.txt` and `compliance_gate.json` for the verified numbers.

## Safety Note

All patient records are 100% synthetic. Never put real PHI in prompts, responses, logs, or audit trails.
