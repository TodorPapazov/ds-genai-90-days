# Day 72: Healthcare Capstone Data Quality Checks

**Data Science + Gen AI 90-day plan**

## Core Concept

Yesterday (Day 71) you compared several readmission models and kept the Day 69 baseline.
Today you build the data quality exercise that Day 71 postponed. You create a report that lists
problems in the discharge data, add a training gate, and add a sixth Streamlit page, **Data Quality**.
The exercise uses the same simulated cohort of 2,400 discharges and the same temporal split.

The Day 69 loader already rejects data that breaks the contract, but its error message only summarizes
the failed rules. A hospital data team also needs to know which records failed, how many problems there
are, and whether later data differs from earlier data.

### Use a written set of rules

**Data profiling** describes a dataset: its columns, types, missing values, duplicates, and distributions.
**Data validation** compares those findings with rules agreed in advance.

Pandera is a Python library that lets you define a DataFrame schema and collect validation failures.
Today's exercise uses the same general idea with ordinary pandas, so it needs no additional package.
Each **Rule** in capstone/quality.py has a name, a quality dimension, a column, a kind of check, and
a description of the expected value.

| Dimension | Question | Example in this cohort |
| --- | --- | --- |
| Schema | Are the expected columns present? | Exactly the 16 columns in the data contract |
| Completeness | Are required values present? | Age is required; sodium may be missing |
| Validity | Are values and types allowed? | Age is an integer from 18 to 100 |
| Uniqueness | Does each record appear once? | Encounter and patient identifiers are unique |
| Consistency | Do related fields agree? | COPD belongs to Pulmonology |
| Timeliness | Is the record ready to use? | Every discharge has a complete 30-day follow-up |

The report collects all applicable row issues. Each issue records the data row number, the simulated
encounter identifier, the rule, the observed value, and the expected value. Row 1 is the first data
row after the CSV header. If a required column is absent, checks for that column are marked SKIPPED,
while the schema check fails. The original Day 69 contract is run again as a final check.

### Separate errors from warnings

- **PASS:** the check found no problem.
- **WARN:** investigate the result. The teaching gate still allows training.
- **FAIL:** block the whole batch before training.

The gate does not silently delete or repair records. For the mixed-error scenario, the pipeline saves
a quarantine list of affected rows so someone can review them. If the problems are serious, the
source should be corrected and the whole batch checked again.

### Treat missing values according to the contract

In the original cohort, sodium is missing for **188 of 2,400** discharges (**7.83%**).
This is allowed. The Day 69 pipeline fills missing sodium with the training median, **139.1 mmol/L**.
A missing age is an error because age is required.

An overall rate can hide a change within one period. In the mixed-error scenario, 120 recorded
test-period sodium values are removed. Overall sodium missingness becomes **12.75%**, below the
overall warning limit of 15%, but test-period missingness rises to **31.24%**.
A second check compares each later period with training and warns when missingness differs by more
than 5 percentage points.

Look at departments too. Original sodium missingness ranges from **5.88%** in Oncology to **8.86%**
in Internal Medicine. These are simulated differences.

### Investigate duplicates before removing them

The duplicate scenario appends seven rows:

- four exact copies of earlier rows,
- two rows with an existing encounter identifier but a changed patient identifier and age,
- one row with a new encounter identifier but an existing patient identifier.

An exact duplicate may come from loading the same file twice. A conflicting duplicate needs
investigation because neither version can automatically be assumed correct.
The checker flags later occurrences and leaves the first occurrence unflagged by the uniqueness
rule. This cohort has one discharge per patient. A real hospital has repeated encounters, so a real
dataset would usually require unique encounters while allowing repeated patients.

### Guard against leakage

**Data leakage** occurs when a model learns from information that would not be available at
prediction time, or from data reserved for evaluation.
The prediction time here is hospital discharge.

The leakage guard reuses the Day 69 approved feature check. It rejects identifiers, outcomes,
notes, and post-discharge calls as model inputs. The full cohort may still contain those columns;
they simply cannot be model inputs.

The guard also checks that training, validation, and test periods are in order and share no
encounter or patient identifiers. A separate check detects an approved training column that exactly
copies the outcome or the post-discharge calls. Finally, **fit_checked_baseline** verifies that the
fitted sodium imputer learned the training median.

### Measure drift between periods

**Data drift** is a change in the distribution of input data. A value can be valid and still be part
of a changed population. For example, age 90 is allowed, but a hospital may suddenly discharge many
more patients over 80.

The exercise uses the **population stability index (PSI)**. Training data is the reference.
Numeric bin edges come from training quantiles. Diagnosis uses its known categories.
Missing numeric values have their own bin.

**PSI = sum over bins of (current share - training share) * ln(current share / training share)**

A small floor is applied to shares so an empty bin does not cause division by zero.

| PSI | Interpretation used today |
| --- | --- |
| Below 0.10 | Small change |
| 0.10 to below 0.25 | Moderate change; warning |
| 0.25 or higher | Large change; warning |

These are common rules of thumb, not clinical standards. Drift does not by itself show that a model
has become less accurate. Today's drift calculations compare input columns in the validation and test
periods with training inputs. They do not evaluate test outcomes or train on test data.

## Skills From a Healthcare Job Posting

An NTT DATA Services posting dated December 23, 2026, for
[Senior Data Analyst, AI and Data Quality (Healthcare Data)](https://careers-inc.nttdata.com/job/Plano-Senior-Data-Analyst-AI-&-Data-Quality-%28Healthcare-Data%29-Remote-TX/1453511900/)
asks for SQL, Python, and statistical analysis to profile clinical and laboratory data.
It also describes data quality rules for completeness, timeliness, conformance, anomalies, and data
drift, plus dashboards that report exceptions for review by data stewards.

This exercise practices a smaller version of those tasks: profile a table, apply documented rules,
reconcile SQL and pandas results, and show exceptions on a dashboard.
In an interview, you can explain the simulation as a learning project and describe how you would
adapt the rules to a hospital's actual data.

## Verified Local Results (Simulated Data, Seed 69)

| Scenario | Rows | Status | Failed table and row checks | Row issues | Rows with errors | Drift warnings | Leakage failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Original cohort | 2,400 | PASS | 0 | 0 | 0 | 0 | 0 |
| Mixed data errors | 2,407 | FAIL | 10 | 30 | 26 | 1 | 0 |
| Missing values | 2,400 | FAIL | 2 | 4 | 4 | 1 | 0 |
| Invalid values | 2,400 | FAIL | 7 | 15 | 15 | 0 | 0 |
| Duplicate records | 2,407 | FAIL | 3 | 11 | 7 | 0 | 0 |
| Changed schema | 2,400 | FAIL | 2 | 0 | 0 | 0 | 0 |
| Shifted later period | 2,400 | WARN | 0 | 0 | 0 | 2 | 0 |
| Possible leakage | 2,400 | FAIL | 0 | 0 | 0 | 0 | 1 |

Failed checks include the final Day 69 contract check whenever that contract rejects the data.
The original cohort passes all **41 table and row checks**, **16 drift checks**, and **12 leakage checks**.

One record can have several issues. Each of the four exact duplicate rows fails both the encounter
uniqueness rule and the patient uniqueness rule. That is why the mixed scenario has 30 row issues
across 26 rows. The changed-schema scenario fails even though no individual row is flagged.

### Missing sodium by period

| Data | All rows | Training | Validation | Test |
| --- | --- | --- | --- | --- |
| Original cohort | 7.83% (188/2,400) | 7.87% | 8.67% | 6.92% |
| Mixed data errors | 12.75% (307/2,407) | 7.76% | 8.70% | 31.24% |

The periods are training from January 1 to June 16, validation from June 17 to August 8, and test from
August 9 to September 30, 2026. The new report uses these fixed boundaries so it can still inspect
data that the Day 69 temporal split would reject. On the original cohort, the fixed periods match
the Day 69 split: 1,436 training, 473 validation, and 491 test discharges.

### Drift from training to the test period

| Feature | Original PSI | Shifted later period PSI |
| --- | --- | --- |
| Age | 0.0148 | 0.8121 |
| Length of stay | 0.0093 | 0.0093 |
| Prior admissions | 0.0001 | 0.0001 |
| Comorbidity count | 0.0010 | 0.0010 |
| Medication count | 0.0098 | 0.0098 |
| Sodium | 0.0158 | 0.9030 |
| Lives alone | 0.0007 | 0.0007 |
| Diagnosis | 0.0060 | 0.0060 |

The shifted scenario adds 15 years to test-period ages, capped at 100, and subtracts 3.5 mmol/L from
test-period sodium. Every value remains within its allowed range, yet both distributions change
substantially. The share of test discharges aged 77 or older increases from **22.2%** to **58.0%**.
In the mixed-error scenario, test sodium PSI is **0.4172**, mainly because more sodium values are missing.

### What the results suggest

- Check individual records and whole tables. A missing column is a table-level problem.
- Break missingness down by period and department instead of relying on one overall percentage.
- Valid ranges do not guarantee a stable distribution.
- Values can satisfy every column rule and still leak information, as when lives_alone is replaced
  by a copy of readmitted_30d.

## What Ran Locally vs Reference

- **Ran on the lesson box:** the Day 72 pipeline, all eight scenarios, local SQLite duplicate checks,
  the training gate, and **137 pytest checks**: 90 retained from Days 69-71 and 47 new checks.
  Sixteen checks in total use Streamlit AppTest. A local Streamlit server health check also passed.
- **Reference only:** Pandera is mentioned for context but is not installed or required.
  No Snowflake or cloud service is needed for today's exercise, and none was used.

## Hands-On Exercise (60 to 90 Minutes)

1. **(10 min)** Read docs/data_contract.md and the rules in capstone/quality.py. Identify which checks apply to a whole table and which apply to individual rows.
2. **(10 min)** Run python run_day72_pipeline.py from exercise/. Confirm that the original cohort passes and compare the eight scenarios.
3. **(10 min)** Inspect outputs/day72_issues.csv and outputs/day72_quarantine.csv. Compare the duplicate counts with outputs/day72_duplicates.sql.
4. **(15 min)** Start the app with python -m streamlit run app.py and open **Data Quality**. Switch between Original cohort, Mixed data errors, and Shifted later period.
5. **(15 min)** Open the Leakage guard tab and add post_discharge_calls_30d to the proposed inputs. Then open Possible leakage and explain how that error differs.
6. **(5 min)** Run python -m pytest -v.
7. **(15 min)** Write your own observations in docs/day72_findings.md, including one error that blocks training and one warning that needs investigation.

Optional experiment: in a local Python session, create a copy of the original data with the
combined problems `["schema", "drift"]` using inject_problems, then run check_quality.
Notice that a failed batch can also contain drift warnings.

## Commit Steps

From the parent folder of your repository. The published lesson files use **ds-genai-90-days/days/day72**.

```bash
cd ds-genai-90-days
git pull
git status --short
git add days/day72
git -c user.name="Todor Papazov" -c user.email="127812618+TodorPapazov@users.noreply.github.com" commit -m "Add Day 72 exercise: capstone data quality checks"
git push
```

If you chose to keep your own personal copy in a top-level folder named day72 instead, stage that
folder with git add day72. The published site reads days/day72.

## Key Interview Talking Points

- Define the grain of the data and write validation rules before building a model.
- Collect all validation failures and identify the affected records.
- Distinguish allowed missingness from missing required values.
- Investigate conflicting duplicates instead of deleting them automatically.
- Keep future information out of model inputs, and learn preprocessing from training data only.
- Compare distributions across time because valid values can still drift.
- A drift warning calls for investigation; model performance needs a separate evaluation.

## Limitations

All data is simulated, and the allowed ranges are rules for this exercise, not clinical thresholds.
The injected problems are deliberate teaching examples. Passing these checks does not prove that
the data is correct: an incorrect age that remains between 18 and 100 would not be detected.
The copy check detects only exact copies of two fields in training data.
PSI depends on the chosen bins and can be less stable in small samples.

Day 72 adds a separate training gate and Data Quality page. The existing pages and their earlier
loaders retain the Day 69 validation behavior. The Risk Model and Discharge Assistant continue to
use the Day 69 baseline. Department restrictions still apply only to the Discharge Assistant page;
other pages display simulated data across departments, as on earlier days.

## Looking Ahead to Day 73

Tomorrow on Day 73, you will work on calibrating the baseline model's predicted readmission risks,
because Day 71 found that all six models predicted higher average risks than the validation data showed.
