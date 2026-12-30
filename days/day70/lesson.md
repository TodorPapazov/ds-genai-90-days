# Day 70: Healthcare Capstone Exploratory Analysis of Patient Groups

**Data Science + Gen AI 90-day plan**

## Core Concept

Yesterday (Day 69) you started the healthcare capstone: a Streamlit app that ranks simulated discharged
patients for human follow-up review and retrieves relevant discharge notes. The Day 69 Cohort EDA page
gave an overview of all 2,400 discharges. Today you add a fourth page, **Training Patterns**, for a
deeper exploratory data analysis (EDA). The exercise uses the same simulated cohort and the same
temporal split.

A useful analysis ends with a specific proposal: which feature to try, why to try it, and what evidence
would justify keeping it. Much of this work builds on the grouping and filtering you use with SQL and BI dashboards.
The extra requirement here is to avoid letting held-out data influence your choice of model features.

### Explore the training split

The 1,436 training discharges run from 2026-01-01 to 2026-06-16. Of these, 255 were readmitted within
30 days (**17.76%**). Use training data to look for patterns. Use the 473 validation discharges to check
a small number of candidate features. Today's new analysis does not use the 491 test outcomes.
The original Day 69 pages still show their earlier overview and baseline test results, and the retained
regression tests still check the Day 69 baseline.

The pipeline still loads and validates the full file and assigns every row to a split. That is different
from using test outcomes to choose features.

### Report counts and uncertainty

For each group, report discharges, readmissions, and the readmission rate.
A **percentage-point difference** subtracts two rates. For example, patients aged 80 or older had a
training rate of 28.9%, which is 11.1 percentage points above the overall training rate of 17.8%.

A **confidence interval** shows how uncertain a rate is because the sample is limited. This exercise
uses the 95% **Wilson interval**, which works with small groups and with rates of 0 or 1 and stays
between 0 and 1. Each simulated patient appears once in this cohort, so the assumption of independent
rows is reasonable here. If a later version contains repeated encounters for the same patient,
you would need to account for that dependence.

The app marks groups with fewer than 30 discharges as small. Thirty is a simple teaching convention,
not a statistical law. Looking at many groups also means that some differences will appear by chance.
These individual intervals are not adjusted for the number of comparisons.

### Compare combinations of groups

**Stratification** means splitting the data into subgroups and comparing them within those subgroups.
Here you cross diagnosis with prior admissions, and age with living arrangement.
If two departments have different overall rates, part of the difference may come from having different
mixes of diagnoses or ages. Stratification helps you inspect that possibility. It does not by itself
establish a cause.

### Look beyond a single correlation

**Spearman correlation** measures whether two variables tend to increase together, using their ranks.
A value near zero can hide a relationship that goes down and then up.
In the training data:

- Raw sodium has a Spearman correlation of **0.033** with readmission.
- The absolute distance of sodium from the training median has a correlation of **0.092**.
- Comorbidity count and medication count have a correlation of **0.431** with each other, the strongest
  pair among the numeric input features. Correlated inputs can carry overlapping information.

Post-discharge calls have a much stronger correlation, **0.580**. They are included only as a labeled
leakage comparison, because they are recorded after discharge. A strong association is not enough to
make a column an acceptable feature.

This is a teaching simulation. Its generator increases risk when sodium moves away from 139 in either
direction. In a real project you would not know the generating equation, so you would rely on descriptive
analysis and subject-matter knowledge.

### Handle missing values as their own group

Sodium is missing for **113 of 1,436** training discharges (7.9%). The analysis keeps these rows in a
separate **Missing** group, which had a readmission rate of **15.9%**. Filling the values before
describing the data would hide which rows had no recorded lab result.
The Day 69 model already imputes missing values with the training median and adds a missingness indicator.

### Check changes over time

Monthly training readmission rates range from **16.2% in April to 19.7% in February**.
January had the highest share of missing sodium, **28 of 273 (10.3%)**.
The June training data ends on June 16, so June contains fewer discharges.
The same monthly comparisons connect to the drift monitoring you studied on Day 67.
A small month-to-month change is not necessarily a meaningful shift.

### Turn a pattern into a candidate feature

Two candidate features are available at discharge:

1. **sodium_distance:** the absolute value of sodium minus **139.1 mmol/L**, the training median.
   Missing sodium remains missing until the model's preprocessing step.
2. **older_lives_alone:** 1 when age is at least 80 and the patient lives alone, otherwise 0.
   This is an interaction feature, which tests whether a combination carries extra information.

Logistic regression already receives sodium, age, and living arrangement. Adding a transformed value
lets it use a different shape or combination of those inputs.

### Compare models on the same patients

Each candidate is fitted on the training split. Each model chooses its own threshold on validation
data, using the Day 69 rule of flagging at most 30% of discharges.

A **paired bootstrap** resamples validation discharges with replacement and scores both models on
exactly the same resample. Repeating this 300 times gives a range for the difference between models.
If that range includes zero, the observed improvement is uncertain. This bootstrap keeps the fitted
models fixed, so it does not include uncertainty from retraining.

### Save aggregate findings for the later assistant

The new page downloads group summaries, not patient notes. When the discharge assistant is expanded
later in the capstone, keep these cohort statistics separate from the patient-specific citations
produced by the Day 41-68 retrieval and evaluation work. A cohort rate should not be presented as
a fact about an individual patient.

## Verified Local Results (Simulated Data, Seed 69)

### Sodium in the training split

| Sodium (mmol/L) | Discharges | Readmitted | Readmission rate | 95% Wilson interval |
| --- | --- | --- | --- | --- |
| <135 | 152 | 31 | 20.4% | 14.8% to 27.5% |
| 135-136.9 | 218 | 40 | 18.3% | 13.8% to 24.0% |
| 137-140.9 | 527 | 75 | 14.2% | 11.5% to 17.5% |
| 141-142.9 | 246 | 44 | 17.9% | 13.6% to 23.2% |
| 143+ | 180 | 47 | 26.1% | 20.2% to 33.0% |
| Missing | 113 | 18 | 15.9% | 10.3% to 23.8% |

### Age in the training split

| Age group | Discharges | Readmitted | Readmission rate | 95% Wilson interval |
| --- | --- | --- | --- | --- |
| 18-49 | 177 | 20 | 11.3% | 7.4% to 16.8% |
| 50-64 | 492 | 74 | 15.0% | 12.2% to 18.5% |
| 65-79 | 549 | 98 | 17.9% | 14.9% to 21.3% |
| 80+ | 218 | 63 | 28.9% | 23.3% to 35.2% |

### Combined groups

Among patients aged 80 or older, **24 of 58 (41.4%)** who lived alone were readmitted, compared with
**39 of 160 (24.4%)** who did not live alone. Among patients aged 18-49, the direction was reversed:
**3 of 50 (6.0%)** living alone versus **17 of 127 (13.4%)** not living alone.
This reversal is based on very few readmissions in the younger group.

In the diagnosis and prior-admission table, all five groups with three or more prior admissions
have fewer than 30 discharges. The highest observed rate, **8 of 17 (47.1%)**, is Type 2 diabetes
with three or more prior admissions. Its 95% interval runs from **26.2% to 69.0%**.

### Candidate comparison on 473 validation discharges (72 readmitted)

| Model | ROC AUC | Average precision | Brier score | Threshold | Flagged | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Day 69 baseline | 0.6954 | 0.3522 | 0.1188 | 0.23 | 118 | 30.5% | 50.0% |
| Add sodium distance | 0.6967 | 0.3665 | 0.1177 | 0.21 | 139 | 29.5% | 56.9% |
| Add sodium distance and older living alone | 0.6956 | 0.3653 | 0.1173 | 0.21 | 137 | 29.2% | 55.6% |

These validation metrics differ from the Day 69 test metrics because they describe a different period.

For the sodium distance model, the paired bootstrap interval for the change in average precision is
**-0.0291 to +0.0522** (observed change **+0.0143**). Every interval for ROC AUC, average precision,
and Brier score includes zero for both candidates.
The sodium candidate found 41 of 72 validation readmissions, compared with 36 for the baseline,
but it also flagged 139 patients instead of 118, and its precision fell.

**Decision:** keep the Day 69 baseline for app scoring. Keep the candidate features documented for the
broader model comparison planned for Days 73-77. Day 71 will first address data quality.

## What Ran Locally vs Reference

- **Ran on the lesson box:** the Day 70 pipeline, the local in-memory SQLite query, candidate training,
  bootstrap comparison, and **69 pytest checks**, including 51 retained Day 69 checks and 18 new checks.
  Six checks in total use Streamlit AppTest. A local Streamlit server health check also passed.
- **Reference only:** Snowflake SQL. No Snowflake connection was available, and no Snowflake query was run.

## Hands-On Exercise (60 to 90 Minutes)

1. **(10 min) Read exercise/capstone/deep_eda.py.** Before running it, write down which groups you expect to have higher readmission rates.
2. **(10 min) Run** python run_day70_pipeline.py from exercise/. Check that the group counts add up to 1,436.
3. **(10 min) Compare the SQL and pandas sodium summaries.** Explain why missing sodium has its own group.
4. **(15 min) Start the app** with python -m streamlit run app.py and open **Training Patterns**. Change departments, inspect one small group, and cross two dimensions.
5. **(15 min) Review the validation comparison.** Compare every candidate with the baseline and read the bootstrap intervals.
6. **(5 min) Run** python -m pytest -v.
7. **(15 min) Write your own observations** in exercise/docs/day70_findings.md, including group sizes, uncertainty, and a decision.

## Commit Steps

From the parent folder of your repository. The published lesson files use **ds-genai-90-days/days/day70**.

```bash
cd ds-genai-90-days
git pull
git status --short
git add days/day70
git -c user.name="Todor Papazov" -c user.email="127812618+TodorPapazov@users.noreply.github.com" commit -m "Add Day 70 exercise: capstone exploratory analysis of patient groups"
git push
```

If you chose to keep your own personal copy in a top-level folder named day70 instead, stage that
folder with git add day70. The published site reads days/day70.

## Key Interview Talking Points

- Perform feature-finding EDA on training data and keep test data out of feature selection.
- Show denominators and confidence intervals beside every subgroup rate.
- A weak correlation does not prove that a feature contains no information.
- Keep missing values visible during EDA, and learn imputation values from training data only.
- Check that every candidate feature exists at the time of the prediction.
- Compare candidate models on the same validation patients and report uncertainty.
- A new feature that does not show a reliable improvement does not need to replace the baseline.

## Limitations

All data is simulated, and none of these results is clinical evidence. The bin boundaries are fixed
for this lesson. The department restrictions still apply only to the Discharge Assistant page.
Other pages display aggregate or row-level simulated data across departments, as on Day 69.

## Looking Ahead to Day 71

Tomorrow on Day 71, you will add data quality checks: introduce simulated problems into copies of the
discharge data and build a report showing which records need attention before modeling.
