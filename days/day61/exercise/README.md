# Day 61: Multi-Agent Orchestration for a Safe Clinical Assistant

A deterministic, zero-API-key Python project demonstrating a **Clinical Supervisor** orchestrating three least-privilege **Specialist agents**:

1. **Triage Specialist**: assesses acute symptoms and vital signs (`get_patient_vitals_and_symptoms`, `score_triage_acuity`).
2. **Medication Safety Specialist**: checks active medications, drug-drug interactions, and labs (`get_medication_profile`, `check_drug_interactions_and_labs`).
3. **Care Transitions Specialist**: evaluates discharge checklists, readmission risk, and follow-up timing (`get_discharge_plan`, `check_readmission_risk_and_followup`).

## Safety and Governance Controls

- **Strict Pydantic v2 handoff contracts** (`HandoffRequest`, `SpecialistReport`, `FinalClinicalSynthesis`) with `extra="forbid"`, confidence scores, and evidence citations.
- **Principle of least privilege**: per-specialist tool allowlists enforced at runtime by `ClinicalToolRegistry`; the Supervisor has zero direct clinical read/write tools.
- **Context isolation and PHI minimization**: `minimize_handoff_payload()` passes only specialist-relevant keys and redacts SSN, MRN, DOB, phone, email, and raw patient names before crossing any agent boundary.
- **Cross-agent indirect prompt-injection guard**: sanitizes poisoned clinical notes so an injection returned to one specialist cannot hijack the Supervisor or another specialist.
- **Orchestration guardrails**: max handoffs per turn, max delegation depth, total token/tool budgets, and a supervisor-specialist cycle breaker.
- **Conflict resolution and grounded synthesis**: reconciles conflicting specialist findings (for example, urgent triage symptoms vs routine 21-day follow-up, or acute symptoms + high-risk drug interaction) while citing both specialist reports.
- **Nested OpenInference-style tracing**: exports hierarchical `SUPERVISOR_RUN -> SPECIALIST_RUN -> TOOL` spans to `traces/spans.jsonl` and `traces/spans.csv`.

## Quick Start

```bash
python3 run_eval.py
pytest -v tests/
```

All patient records and discharge notes in this project are 100% simulated. Zero real PHI or credentials are used.
