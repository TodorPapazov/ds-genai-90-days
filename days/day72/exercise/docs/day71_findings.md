# Day 71 Findings: Feature Engineering and Model Iteration

All data is simulated. These notes are reference findings from the lesson run.
All comparisons use the 473 validation discharges, of which 72 were readmitted.

| Experiment finding | Evidence | Follow-up |
| --- | --- | --- |
| The wrapped pipeline reproduces earlier models | Baseline and Day 70 candidates have the same validation metrics | Use the pipeline for later experiments |
| Sodium distance has the highest average precision | 0.3665 versus 0.3522 for the baseline | Keep as a candidate |
| Sodium distance and stronger regularization find the most readmissions at 30% capacity | 41 of 141 reviewed discharges, versus 37 for the baseline | Compare future models at the same capacity |
| Predicted risks are somewhat high | All six mean predictions are between 17.40% and 17.79%; observed rate is 15.22% | Review calibration in the later modeling days |
| Gradient boosting appears to overfit | Training AUROC 0.8325; validation AUROC 0.6840 | Do not prefer it over the simpler model |

## Decision

Every paired bootstrap interval includes zero. Keep the Day 69 baseline for app scoring and retain the
experimental pipeline for later model comparison.

## My notes

Write your own observations here after running the exercise.

1. One metric that improved, with baseline and candidate values:
2. One metric or review capacity where the candidate did not improve:
3. My recommendation and the reason:
