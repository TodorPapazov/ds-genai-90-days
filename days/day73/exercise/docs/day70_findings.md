# Day 70 Findings: Training Cohort Analysis

All data is simulated. These notes are reference findings from the lesson run.

| Observation | Evidence from training data | Follow-up |
| --- | --- | --- |
| Sodium has a roughly U-shaped relationship with readmission | 14.2% for 137-140.9; 20.4% below 135; 26.1% for 143+ | Try absolute distance from the training median |
| Older patients living alone had a higher observed rate | 24 of 58 (41.4%) aged 80+ and living alone | Try an age and living-alone interaction |
| Missing sodium did not show a clearly different rate | 18 of 113 (15.9%), overall training rate 17.8% | Keep missing sodium visible; Day 69 already includes a missingness indicator |
| Crossing diagnoses with prior admissions creates small groups | All five diagnosis groups with 3+ prior admissions have fewer than 30 discharges | Report counts and intervals |
| Post-discharge calls are strongly associated with readmission | Spearman correlation 0.580 | Keep excluded because calls occur after discharge |

## Decision

Both candidates had small changes on the validation split. All paired bootstrap intervals included zero.
Keep the Day 69 baseline for app scoring and retain the candidate features for later model comparison.

## My notes

Write your own observations here after running the exercise.

1. One pattern, including the number of discharges and readmissions:
2. One result that may be uncertain or misleading:
3. My recommendation and the reason:
