# Capstone Project Charter: 30-Day Readmission Risk and Clinical Discharge Assistant

Status: Day 69 kickoff. Healthcare capstone for Days 69-95 of the Data Science + Gen AI 90-day plan.
All patients, encounters, notes, and phone numbers are simulated.

## Problem

A hospital care coordination team cannot call every patient soon after discharge. The team needs a
prioritized list of discharges to review and a quick way to read the relevant discharge instructions.
The capstone combines a machine learning risk model with a retrieval-augmented discharge assistant
in one Streamlit app.

## Users and decision

| User | Need |
| --- | --- |
| Care coordinator | See which recent discharges to review first and read their discharge instructions |
| Department clinician or manager | See aggregated readmission patterns by department and diagnosis |
| Portfolio reviewer or interviewer | Understand the problem, the evidence, the limitations, and the design choices |

Decision point: the time of discharge. The output is a suggestion for **human follow-up review**.
The app does not diagnose, prescribe, change records, or deny care.

## Goal and minimum viable product

1. Generate and validate a reproducible simulated discharge cohort.
2. Show cohort patterns on a **Cohort EDA** page.
3. Train an interpretable baseline that estimates unplanned readmission within 30 days, and show its
   held-out metrics on a **Risk Model** page.
4. Answer questions from the selected encounter's discharge note and its matching guideline on a
   **Discharge Assistant** page, with citations and abstention.

## Requirements

| ID | Requirement | Day 69 status |
| --- | --- | --- |
| R1 | Accept only data that satisfies the data contract | Implemented and tested |
| R2 | Use only features available at discharge | Implemented with an approved feature list |
| R3 | Train on earlier discharges, choose the threshold on validation data, report later test data | Implemented |
| R4 | Compare the model with a dummy baseline | Implemented |
| R5 | Choose a review threshold that flags at most 30% of validation encounters | Implemented; reflects assumed team capacity |
| R6 | Limit assistant answers to one authorized encounter and cite sources | Implemented in the extractive stub |
| R7 | Abstain when retrieved text does not support an answer | Basic keyword coverage rule |
| R8 | Redact simulated phone numbers and keep questions out of the audit log | Implemented |
| R9 | Run automated tests for data, model, assistant, and app pages | Implemented with pytest and Streamlit AppTest |
| R10 | Generate grounded answers with an LLM and evaluate them | Planned |
| R11 | Authenticate users and add clinician approval before acting | Planned; current demo selector is not authentication |

## Success measures for the finished capstone

- The final model beats the dummy baseline on test ROC AUC, average precision, and Brier score.
- Report recall, precision, and flagged volume together, plus results by age group.
- Assistant evaluation includes answerable, unanswerable, and unauthorized questions.
- Every displayed assistant answer has a citation, and evaluated safety cases show zero leaks across departments.
- A fresh environment can reproduce the pipeline, tests, and app from the README.
- The portfolio includes a short demo, an architecture description, and limitations.

## Out of scope

Real patient data, EHR integration, clinical deployment, HIPAA certification, automated outreach,
and writing to any medical record.

## Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| Simulated results are mistaken for clinical evidence | Label every page as simulated and educational |
| Post-discharge information leaks into the model | Approved feature list; separate leakage demonstration |
| Accuracy hides missed readmissions | Report recall, precision, ROC AUC, average precision, and Brier score |
| Some groups receive fewer follow-up flags | Report age-group results and review them in later lessons |
| Assistant invents or exposes information | Filter sources before retrieval, cite sources, redact, and abstain |
| User treats a low score as a reason to skip all care | Every patient still receives standard discharge follow-up |
| Scope grows too large | Keep one baseline and three pages until the skeleton is stable |

## Proposed roadmap

This roadmap is a starting plan and can change as the project develops.

| Days | Focus |
| --- | --- |
| 69 | Kickoff: charter, data contract, baseline model, three-page Streamlit skeleton, tests |
| 70-72 | Deeper cohort EDA, data quality, feature exploration |
| 73-77 | Model comparison, calibration, threshold choice, subgroup review |
| 78-82 | Build out the discharge assistant: retrieval, generated answers, citations |
| 83-85 | Assistant evaluation, safety checks, human review |
| 86-90 | Integration, deployment, monitoring, portfolio write-up |
| 91-95 | Interview-prep review using the capstone |

Tomorrow, Day 70, is planned as a deeper exploratory analysis of the simulated cohort.

## Day 70 update

The app adds a Training Patterns page. Candidate features are compared on validation data.
The Day 69 baseline remains the scoring model. See docs/day70_findings.md.

## Day 71 update

The app adds a Model Iteration page with six experimental pipelines compared on validation data.
The Day 69 baseline remains the scoring model. See docs/day71_findings.md.
Day 72 is planned for data quality checks.

## Day 72 update

The app adds a Data Quality page with validation rules, missingness, duplicates, drift, and leakage checks.
The Day 69 baseline remains the scoring model. See docs/day72_findings.md.
Day 73 is planned for calibration of predicted readmission risks.

## Day 73 update

The app adds a Calibration page comparing uncalibrated, sigmoid, and isotonic probabilities.
Validation is divided into calibration and selection periods for this experiment.
The Day 69 baseline remains the scoring model. See docs/day73_findings.md.
Day 74 is planned for explainability and error analysis.
