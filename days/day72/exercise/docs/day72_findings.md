# Day 72 Findings: Data Quality Checks

All data is simulated. These notes are reference findings from the lesson run.

| Finding | Evidence | Follow-up |
| --- | --- | --- |
| The original cohort passes | All 41 table and row checks, 16 drift checks, and 12 leakage checks pass | Keep these checks as a repeatable baseline |
| One overall missingness rate hides a later change | Mixed-error sodium missingness is 12.75% overall and 31.24% in the test period | Investigate the test-period source data |
| Some records break more than one rule | Mixed errors have 30 row issues across 26 rows | Review each affected record and both versions of duplicates |
| A schema problem may flag no individual row | Changed schema fails because one column is missing and another is unexpected | Restore the expected 16-column schema |
| Valid values can still drift | Shifted test age PSI is 0.8121 and sodium PSI is 0.9030 | Investigate the change before relying on model scores |
| Normal-looking values can leak the outcome | The possible-leakage scenario copies readmitted_30d into lives_alone | Trace the source of suspicious features |

## Decision

Block training for batches with failed checks. Review drift warnings with the data owner.
Keep the original cohort unchanged and continue to use the Day 69 baseline for app scoring.

## My notes

Write your own observations here after running the exercise.

1. One error that blocked training, and how you would investigate it:
2. One warning that needed investigation, and why:
3. One additional data quality rule I would add to a hospital discharge dataset:
