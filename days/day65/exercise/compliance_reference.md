# Day 65 Compliance Reference: HIPAA, NIST AI RMF, and Snowflake Governance

All examples are reference only. The Snowflake SQL below was **not run against a live account**; it shows how the same controls look in a Snowflake governance setup. All patient data in this exercise is simulated (PAT_001..PAT_080, zero real PHI).

## 1. HIPAA Security Rule Technical Safeguards (45 CFR 164.312)

| Safeguard | Requirement (plain words) | Day 65 control | Where in code |
| --- | --- | --- | --- |
| 164.312(a)(1) Access Control | Allow access only to authorized persons or software programs | RBAC roles with least-privilege tool allowlists; ABAC department scoping | `rbac.py` |
| 164.312(a)(2)(i) Unique User Identification | Assign a unique identity to each user | `user_id` on every request and audit entry | `rbac.py`, `audit_log.py` |
| 164.312(a)(2)(ii) Emergency Access Procedure | Establish procedures for obtaining ePHI during an emergency | Break-glass with justification, 30 minute TTL, elevated alert, review flag | `break_glass.py` |
| 164.312(b) Audit Controls | Record and examine activity in systems that contain ePHI | Hash-chained JSONL audit trail of every decision | `audit_log.py` |
| 164.312(c)(1) Integrity | Protect ePHI from improper alteration or destruction | `verify_chain()` detects modification, deletion, reordering, insertion | `audit_log.py` |
| 164.312(d) Person or Entity Authentication | Verify that a person or entity is the one claimed | Role comes from the authenticated principal, never from prompt text | `rbac.py` |
| 164.312(e)(1) Transmission Security | Guard against unauthorized access to ePHI in transit | Output exfiltration guard screens responses | `agent.py` |

Related Privacy Rule idea: **Minimum Necessary** (45 CFR 164.502(b)) limits PHI use and disclosure to the minimum needed for the purpose. In Day 65, clinicians (treatment) see full clinical fields, care coordinators and billing analysts see masked identifiers, and auditors and interns see aggregate counts only. SSNs, phone numbers, and emails are never returned by the discharge assistant tools.

## 2. NIST AI Risk Management Framework (AI RMF 1.0)

| Function | Day 65 practice |
| --- | --- |
| GOVERN | Written role policies, break-glass procedure, post-event compliance review queue |
| MAP | List agent tools, PHI field categories, roles, and departments before granting access |
| MEASURE | 84 deterministic access scenarios, violation block rate, 12-control audit, tamper tests |
| MANAGE | CI compliance gate blocks release when any control or tamper check fails |

Also relevant: NIST SP 800-162 (Guide to Attribute Based Access Control) for ABAC design, and the HHS guidance on the HIPAA Security Rule for audit controls.

## 3. Snowflake Governance Reference (reference only, not executed)

```sql
-- Role hierarchy (RBAC)
CREATE ROLE IF NOT EXISTS CLINICIAN_CARDIOLOGY;
CREATE ROLE IF NOT EXISTS CARE_COORDINATOR;
CREATE ROLE IF NOT EXISTS BILLING_ANALYST;
CREATE ROLE IF NOT EXISTS COMPLIANCE_AUDITOR;
GRANT ROLE CLINICIAN_CARDIOLOGY TO ROLE CLINICAL_ADMIN;

-- Row Access Policy (ABAC-style department scoping)
CREATE OR REPLACE ROW ACCESS POLICY RAP_DEPARTMENT_SCOPE
  AS (patient_department STRING) RETURNS BOOLEAN ->
    IS_ROLE_IN_SESSION('BILLING_ANALYST')
    OR IS_ROLE_IN_SESSION('COMPLIANCE_AUDITOR')
    OR patient_department = CURRENT_ROLE_DEPARTMENT();  -- mapping table lookup in practice

ALTER TABLE CLINICAL.DISCHARGES ADD ROW ACCESS POLICY RAP_DEPARTMENT_SCOPE ON (DEPARTMENT);

-- Dynamic Data Masking (Minimum Necessary for identifiers)
CREATE OR REPLACE MASKING POLICY MASK_MRN AS (val STRING) RETURNS STRING ->
  CASE
    WHEN IS_ROLE_IN_SESSION('CLINICIAN_CARDIOLOGY') THEN val
    ELSE 'MRN-***' || RIGHT(val, 3)
  END;

ALTER TABLE CLINICAL.DISCHARGES MODIFY COLUMN MRN SET MASKING POLICY MASK_MRN;

-- Access History: who read which columns and base objects
SELECT query_id, user_name, role_name, query_start_time,
       direct_objects_accessed, base_objects_accessed
FROM SNOWFLAKE.ACCOUNT_USAGE.ACCESS_HISTORY
WHERE query_start_time >= DATEADD('day', -7, CURRENT_TIMESTAMP())
ORDER BY query_start_time DESC;
```

Notes:
- `SNOWFLAKE.ACCOUNT_USAGE.ACCESS_HISTORY` requires the ACCOUNT_USAGE views (granted through the GOVERNANCE_VIEWER or equivalent database role) and can have latency of up to a few hours.
- Snowflake access history is platform-managed; the Day 65 hash chain adds application-level tamper evidence for agent decisions that happen outside the warehouse.
- Break-glass in Snowflake is usually a separate, tightly granted emergency role with alerting on its use; review those grants after every use.

## 4. Known Limitation

A hash chain detects edits, deletions in the middle, reordering, and inserted records. Removing entries from the **tail** leaves a valid shorter chain, so production systems anchor the latest hash externally (for example, write the head hash to write-once storage or a separate signed log on a schedule).
