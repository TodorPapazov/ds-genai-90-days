# Data Contract: simulated_discharges.csv

Version 1.0 (Day 69). Enforced by capstone/data.py. The generator uses seed 69 and creates
2,400 encounters. **Grain:** one simulated index discharge per simulated patient.

**Prediction time:** discharge. **Label:** an unplanned hospital readmission within 30 days after discharge.
The retrospective snapshot date is 2026-11-30. Every discharge must be at least 30 days before that date.

| Column | Type | Allowed values | Missing allowed | Use |
| --- | --- | --- | --- | --- |
| encounter_id | text | Unique SIM-ENC- followed by at least 4 digits | No | Primary key for the encounter |
| patient_id | text | Unique SIM-PAT- followed by at least 4 digits | No | Identifier; excluded from model |
| discharge_date | text date | YYYY-MM-DD, with a complete 30-day follow-up window | No | Temporal split |
| department | text | Cardiology, Internal Medicine, Pulmonology, Oncology | No | Filter and access scope |
| diagnosis | text | Heart failure, Chest pain, Type 2 diabetes, COPD, Oncology | No | Model feature |
| age | integer | 18 to 100 | No | Model feature |
| length_of_stay | integer | 1 to 30 days | No | Model feature |
| prior_admissions_12m | integer | 0 to 20 | No | Model feature |
| comorbidity_count | integer | 0 to 20 | No | Model feature |
| medication_count | integer | 0 to 40 | No | Model feature |
| sodium | number | 115 to 160 mmol/L | Yes | Model feature; median imputed from training data |
| lives_alone | integer | 0 or 1 | No | Model feature |
| post_discharge_calls_30d | integer | 0 to 30 | No | Post-discharge field; leakage demonstration only |
| readmitted_30d | integer | 0 or 1 | No | Target label |
| note_text | text | Non-empty simulated discharge note | No | Assistant source; not a model feature |
| simulated | integer | 1 | No | Marks simulated data |

## Relationships

- Heart failure and Chest pain belong to Cardiology.
- Type 2 diabetes belongs to Internal Medicine.
- COPD belongs to Pulmonology.
- Oncology belongs to Oncology.

## Validation behavior

The loader rejects missing columns, unexpected columns, empty files, duplicate identifiers,
invalid values, inconsistent department and diagnosis pairs, and immature labels.
Unexpected columns are rejected so that extra identifying fields are not accepted silently.
The app displays the validation error and stops.

## Splitting and preprocessing

Sort by discharge date. The earliest days form about 60% of rows for training, the next period
about 20% for validation, and the latest period about 20% for testing. Rows with the same discharge
date always stay in the same split, so the exact counts can differ slightly from 60/20/20.
Imputation, scaling, encoding, and model fitting use only the training split.

## Changing the contract

If this capstone later adds repeated encounters for the same patient, relax the patient uniqueness
rule deliberately and replace the split with one that prevents unintended overlap between patients.
Update this document, capstone/data.py, and the tests together.

## Limitation

This is a retrospective simulation. Training and validation periods are adjacent. A live system
would need to wait 30 days after each discharge for its label, so neighboring training periods
would need a label-availability gap. Also, real readmissions can be planned, and real hospitals
use more detailed cohort exclusions such as transfers or deaths during the index stay.

## Day 70 derived columns

Day 70 creates analysis groups and two experimental features after validation.
The input data contract is unchanged. The experimental features are not part of the approved scoring model.

## Day 71 feature pipeline

Day 71 creates the same two experimental features inside a scikit-learn pipeline.
The pipeline accepts only the eight approved discharge input columns and learns the sodium median
from training data. The input data contract and the approved scoring model are unchanged.

## Day 72 data quality report

Day 72 adds capstone/quality.py, which collects detailed issues and runs the original contract as a
final check. It also blocks training if sodium is entirely missing or a leakage check fails.
Drift uses fixed training, validation, and test boundaries beginning on 2026-01-01, 2026-06-17,
and 2026-08-09. Drift and missingness warnings do not block the teaching gate.
The input columns and the approved scoring model are unchanged.

## Day 73 probability calibration

Day 73 adds capstone/calibration.py behind the Day 72 quality gate.
The original outer splits are unchanged. For the Day 73 experiment, validation is divided into
an earlier calibration period and a later selection period by whole discharge dates.
The baseline is still fitted only on training data. Test outcomes are used for reporting only.
The input data contract and the approved scoring model are unchanged.
