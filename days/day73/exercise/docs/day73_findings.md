# Day 73 Findings: Probability Calibration

All data is simulated. These notes are reference findings from the lesson run.

| Observation | Evidence | Follow-up |
| --- | --- | --- |
| Sigmoid had the lowest selection Brier score | Selection: uncalibrated 0.1234, sigmoid 0.1228, isotonic 0.1284 | Sigmoid was locked before testing |
| Both calibrators underestimated test risk | Test observed 17.92%; uncalibrated 17.61%; sigmoid 15.03%; isotonic 15.23% | Monitor calibration on new periods |
| Isotonic created many ties | 26 distinct test probabilities, compared with 491 uncalibrated | Prefer simpler calibration when data is limited |
| Brier differences are uncertain | Both paired bootstrap intervals include zero | Do not overinterpret small differences |
| Subgroup results differ | Pulmonology observed 21.82%; uncalibrated 16.16%; sigmoid 13.48% | Include Pulmonology in later error analysis |

## Decision

Keep the Day 69 baseline for the existing Risk Model and Discharge Assistant pages.
Use the Calibration page to compare all versions.

## My notes

Write your own observations here after running the exercise.

1. Which probability version I would use, and why:
2. One subgroup that needs further review, including its number of discharges and readmissions:
3. The threshold I would choose and the resulting review workload:
