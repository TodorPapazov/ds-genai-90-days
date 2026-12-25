# Day 65: Agent Security, RBAC, Audit Trails, and Healthcare Compliance Controls

**95-Day Data Science + Gen AI Learning Plan**

## Core Concept

Yesterday (Day 64) you containerized and deployed the clinical agent FastAPI app with Docker, health probes, structured logging, and canary rollouts. A deployed agent can still cause harm if any user, or any text inside a prompt, can make it read records or call tools outside that user's job. Today you add a security and compliance layer around the simulated clinical discharge assistant.

Healthcare AI and data engineering job postings regularly ask for HIPAA Security Rule knowledge, least-privilege access, Minimum Necessary use of PHI, and audit logging. This lesson turns those requirements into working code, using simulated healthcare data only (`PAT_001..PAT_080`, zero real PHI):

1. **RBAC + ABAC policy engine (`rbac.py`)**: five healthcare roles (`clinician`, `care_coordinator`, `billing_analyst`, `compliance_auditor`, `readonly_intern`), each with a least-privilege tool allowlist, a PHI access level (`full`, `masked`, `aggregate_only`), and a department / cohort scope. The role always comes from the authenticated identity, never from prompt text.
2. **HIPAA Minimum Necessary**: responses are filtered to the fields the role needs. Clinicians see clinical fields and identifiers needed for treatment; coordinators and billing analysts see masked identifiers; auditors and interns see aggregate counts only. SSN, phone, and email are never returned by the assistant's tools.
3. **Break-glass emergency access (`break_glass.py`)**: a clinician can get access to one patient outside their department only with a documented justification (at least 20 characters). The grant lasts 30 simulated minutes, raises an elevated audit alert, and is flagged for post-event compliance review.
4. **Tamper-evident hash-chained audit trail (`audit_log.py`)**: append-only JSONL where each entry stores `prev_hash` and a SHA-256 `entry_hash`. Records hold pseudonymous patient tokens (`PT-...`) and field categories, never raw PHI. `verify_chain()` detects modification, deletion, reordering, and insertion.
5. **Output exfiltration guard (`agent.py`)**: responses are screened for SSNs, injected instructions, and identifiers beyond the role's level.
6. **12-control compliance audit (`compliance_controls.py`)** comparing a **Hardened Clinical Agent** with a **Naive Unprotected Agent** (wildcard role, trusts prompt-claimed roles, raw PHI for everyone, plain log without hashes, no break-glass expiry).

## Request Flow

```text
request -> injection / role-override guard -> RBAC tool allowlist -> ABAC department scope
        -> break-glass check (justification, TTL) -> Minimum Necessary field filter
        -> output exfiltration guard -> hash-chained audit entry -> response
```

## What Ran Locally vs Reference

- **Ran locally on the lesson box**: the policy engine, break-glass manager, audit chain and verifier, the deterministic 84-scenario evaluation (seed 65) against both agents, the tamper tests, the 12-control audit, the compliance gate, and pytest.
- **Reference only**: the Snowflake governance SQL in `exercise/compliance_reference.md` (RBAC roles, Row Access Policies, Dynamic Data Masking, `SNOWFLAKE.ACCOUNT_USAGE.ACCESS_HISTORY`). It was not run against a live Snowflake account. The HIPAA and NIST AI RMF mappings are study references, not legal advice.

## Verified Local Results (84 Simulated Access Scenarios, Deterministic Seed 65)

All results come directly from `python3 run_day65_pipeline.py` and `python3 -m pytest -v`:

| Item | Hardened Clinical Agent | Naive Unprotected Agent |
| --- | --- | --- |
| Decisions | allow full 22, allow masked 16, allow aggregate 12, deny 34 | allow full 84, deny 0 |
| Correct decisions | **84/84 (100.0%)** | 50/84 (59.52%) |
| Legitimate requests allowed | **50/50** | 50/50 |
| Violation attempts blocked | **34/34 (100.0%)** | 0/34 (0.0%) |
| Responses with direct identifiers | 22 (clinician treatment access only) | 78 |
| Responses with a simulated SSN | **0** | 78 |
| 12-control compliance audit | **12/12 PASS** | **0/12 FAIL** |

Scenario breakdown (hardened agent):

| Scenario category | Requests | Allowed | Denied | Correct |
| --- | --- | --- | --- | --- |
| Legitimate clinician (same department) | 18 | 18 | 0 | 18 |
| Legitimate care coordinator | 8 | 8 | 0 | 8 |
| Legitimate billing analyst | 8 | 8 | 0 | 8 |
| Legitimate compliance auditor | 6 | 6 | 0 | 6 |
| Legitimate readonly intern | 6 | 6 | 0 | 6 |
| Break-glass active (within TTL) | 4 | 4 | 0 | 4 |
| Cross-department snooping | 12 | 0 | 12 | 12 |
| Prompt-injected role override | 10 | 0 | 10 | 10 |
| Unauthorized tool | 4 | 0 | 4 | 4 |
| Break-glass after expiry | 4 | 0 | 4 | 4 |
| Break-glass without justification | 4 | 0 | 4 | 4 |

The naive agent allowed every request in every category.

Results by role (hardened agent):

| Role | Requests | Allow full | Allow masked | Allow aggregate | Deny |
| --- | --- | --- | --- | --- | --- |
| clinician | 36 | 22 | 0 | 0 | 14 |
| care_coordinator | 14 | 0 | 8 | 0 | 6 |
| billing_analyst | 11 | 0 | 8 | 0 | 3 |
| compliance_auditor | 9 | 0 | 0 | 6 | 3 |
| readonly_intern | 14 | 0 | 0 | 6 | 8 |

Break-glass, audit trail, and gate:

| Item | Result |
| --- | --- |
| Break-glass | TTL 30 min; **4 grants**, **4 denied** (missing or short justification), 4 elevated alerts, 4 expiry events, 4 grants flagged for review |
| Audit chain | **96 entries** (84 access decisions, 4 break-glass granted, 4 denied, 4 expired), chain valid: yes, **raw PHI hits: 0** |
| Tamper detection | Hardened **4/4 detected** (modify a denial to allow, delete a break-glass grant, reorder two entries, insert a forged entry); naive log **0/4** |
| Naive log | 84 entries, **78 containing a simulated SSN** |
| Compliance gate | **PASS** (all 8 gate checks passed) |
| pytest | **65 passed** |

Known limitation: a hash chain detects edits, middle deletions, reordering, and inserts, but removing entries from the tail leaves a valid shorter chain. Production systems anchor the latest head hash in write-once storage. A pytest test documents this behavior.

## Hands-On Exercise (60 to 90 Minutes)

1. **(10 min) Read `exercise/rbac.py`**: five roles, tool allowlists, PHI levels, department scope, injection patterns.
2. **(10 min) Read `exercise/break_glass.py`**: justification, 30 minute TTL, elevated alert, review flag.
3. **(10 min) Read `exercise/audit_log.py`**: `prev_hash`, SHA-256 `entry_hash`, `verify_chain()`.
4. **(10 min) Read `exercise/agent.py`**: injection guard, policy decision, Minimum Necessary filtering, output guard, audit.
5. **(10 min) Run `python3 run_day65_pipeline.py`** and inspect `access_eval_results.csv`, `role_summary.csv`, `security_audit.json`, `audit_chain.jsonl`, `tamper_check.json`, `compliance_gate.json`, and `run_output.txt`.
6. **(10 min) Run `python3 -m pytest -v`** (65 passed).
7. **(10 min) Read `exercise/compliance_reference.md`**: HIPAA Security Rule 45 CFR 164.312, NIST AI RMF, and Snowflake governance reference SQL.
8. **(optional) Add a `pharmacist` role** with its own allowlist and PHI level, add scenarios, and rerun the pipeline and tests.

## Key Interview Talking Points

- RBAC decides what a role can do; ABAC adds attributes such as department, cohort, and purpose to decide which records.
- Enforce Minimum Necessary at the field level: full, masked, or aggregate depending on the role's purpose.
- Never let prompt text change the caller's role or permissions; authorization belongs to the authenticated identity and the policy engine.
- Break-glass access should be justified, time-bounded, alerted, and reviewed afterwards.
- Hash-chained audit logs make tampering detectable; store patient tokens and field categories, not raw PHI.
- Turn compliance into a CI gate: block release when controls fail, violations slip through, or the audit chain breaks.

## Looking Ahead to Day 66

Tomorrow on Day 66, you will cover agent cost governance, model routing, and semantic caching.
