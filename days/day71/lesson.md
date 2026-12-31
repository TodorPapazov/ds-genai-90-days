# Day 71: Healthcare Capstone Feature Engineering and Model Iteration

**Data Science + Gen AI 90-day plan**

## Core Concept

Yesterday (Day 70) you explored the training cohort and proposed two candidate features. Today you put
those features into a reusable scikit-learn pipeline and compare several models with the Day 69 baseline.
You also add a fifth Streamlit page, **Model Iteration**. The exercise continues the same simulated cohort
of 2,400 discharges and the same temporal split.

The Day 70 preview planned data quality for today. This lesson moves straight to feature engineering,
and the data quality exercise moves to Day 72.

### Put feature creation inside the pipeline

On Day 70, you calculated the training median separately and added two columns before fitting each model.
Today, **DischargeFeatures** is a custom scikit-learn transformer:

- **fit** learns the sodium median, **139.1 mmol/L**, from the training data.
- **transform** creates the selected features using that stored value.
- The next step imputes missing numeric values, adds missingness indicators, scales numeric columns,
  and one-hot encodes diagnosis.
- The last step is the classifier.

The two features are:

1. **sodium_distance:** absolute difference between sodium and the training median. Missing sodium stays
   missing until the imputation step.
2. **older_lives_alone:** 1 when age is at least 80 and the patient lives alone, otherwise 0.

Every pipeline receives the same eight approved input columns. The first step rejects unapproved columns,
including the outcome and post_discharge_calls_30d. Fitting and prediction use the same code, which
reduces the risk of preparing new patients differently from training patients.
A pipeline saved on your own computer also stores its learned transformations. Load saved Python models
only from sources you trust.

The experimental features stay inside the new pipelines. The original Day 69 scoring model and its
approved feature list do not change.

### Change one thing at a time

An **ablation study** adds or removes parts of a model and measures what changes.
Writing down a small list of experiments before comparing them limits trial and error.

| Experiment | What changes |
| --- | --- |
| Day 69 baseline | Original logistic regression |
| Sodium distance | Adds only sodium distance |
| Older, lives alone | Adds only the age and living-alone interaction |
| Both features | Adds both Day 70 features |
| Both, stronger penalty | Both features with stronger L2 regularization, C = 0.1 instead of 1.0 |
| Gradient boosting | Both features with a small histogram gradient boosting classifier |

**Regularization** penalizes large coefficients. In logistic regression, a smaller C means a stronger
penalty. Newer scikit-learn versions express this setting as alpha, which is 1 / C.
The code supports both versions.

**Gradient boosting** builds a sequence of decision trees, each improving on the previous ones.
It can learn curves and interactions, but it can also memorize training patterns.


### Fit on training data and compare on validation data

All six models are fitted on **1,436 training discharges** (255 readmitted, January 1 to June 16).
They are compared on **473 validation discharges** (72 readmitted, 15.22%, June 17 to August 8).
The new comparison does not use the outcomes of the **491 test discharges**.

The loader still reads and validates the full file and assigns rows to splits. The new Streamlit page
loads its own data and runs only the Day 71 comparison. The retained Day 69 pages still show their
original baseline results, and retained regression tests still check that baseline.

### Read ranking metrics together

- **AUROC** measures how often a readmitted patient receives a higher score than a patient who was not
  readmitted, with half credit for ties. Random ranking scores about 0.5.
- **PR-AUC** summarizes the precision-recall curve. People use this name for two slightly different
  calculations. This lesson uses **average precision**, as on earlier days, which is a weighted sum of
  precision values. The output also includes the trapezoidal area under the precision-recall curve.
  Compare each one only with the same calculation for another model.
- A no-skill precision-recall reference is the readmission rate, here **0.1522**.

### Check calibration

A model can rank patients reasonably well and still give probabilities that are too high or too low.
**Calibration** asks whether predicted probabilities match observed frequencies.
The exercise sorts validation predictions into five groups of 94 or 95 discharges.

- **Brier score:** average squared difference between predicted probability and the 0 or 1 outcome.
  It reflects both ranking and probability accuracy. Lower is better.
- **Expected calibration error (ECE):** weighted average absolute difference between mean predicted
  probability and observed rate across the five groups. Lower is better, but the value depends on
  the bin choice and varies in small samples.
- **Mean predicted probability:** compare the model's average prediction with the observed rate.

### Give every model the same follow-up capacity

Day 70 used each model's own probability threshold, so different models flagged different numbers of
patients. Today **top-k** gives every model exactly the same number of reviews.
At 30% of 473 discharges, each model reviews **141** discharges, rounded down.
Exact ties are resolved by the stored discharge date and encounter order.

- **Precision at k:** readmitted discharges in the list divided by k.
- **Recall at k:** readmitted discharges in the list divided by all 72 validation readmissions.
- **Lift:** precision at k divided by the overall validation readmission rate.
  Lift of 1 means the list is no better than random selection, on average.

In SQL terms, this is a ROW_NUMBER window function ordered by predicted probability, followed by a
filter on the rank. The pipeline checks its pandas result against a local SQLite query.

### Inspect importance and uncertainty

**Permutation importance** shuffles one original input column and measures the drop in average precision.
Because the whole pipeline is used, shuffling sodium also changes the derived sodium distance.
The measurement uses the Both features model and ten shuffles per column.
Correlated inputs, such as comorbidity count and medication count, can share importance.
A negative value means shuffling slightly improved that score in this sample.
Importance is not evidence of cause.

The **paired bootstrap** repeats 300 resamples of validation discharges, using the same rows for every
model. This keeps fitted models fixed. It also recomputes the top-k list within each resample.
These intervals are not adjusted for comparing several models.

### Decide with a fixed rule

A candidate is suggested as a replacement only if:

1. the lower end of its bootstrap interval for the change in average precision is above zero,
2. its Brier score is no worse than the baseline, and
3. its top-k precision at 30% capacity is no worse than the baseline.

This is a simple teaching rule. The capacity slider changes only the displayed review results.

## Verified Local Results (Simulated Data, Seed 69)

### Validation comparison: 473 discharges, 72 readmitted, 141 reviewed per model

| Model | AUROC | Average precision | Brier | ECE | Mean predicted | Readmitted in top 141 | Precision at 141 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Day 69 baseline | 0.6954 | 0.3522 | 0.1188 | 0.0308 | 17.70% | 37 | 26.24% |
| Sodium distance | 0.6967 | 0.3665 | 0.1177 | 0.0345 | 17.48% | 41 | 29.08% |
| Older, lives alone | 0.6955 | 0.3509 | 0.1184 | 0.0312 | 17.79% | 38 | 26.95% |
| Both features | 0.6956 | 0.3653 | 0.1173 | 0.0350 | 17.57% | 40 | 28.37% |
| Both, stronger penalty | 0.6963 | 0.3622 | 0.1171 | 0.0288 | 17.61% | 41 | 29.08% |
| Gradient boosting | 0.6840 | 0.3486 | 0.1198 | 0.0328 | 17.40% | 37 | 26.24% |

The dummy model, which always predicts the training readmission rate of 17.76%, has AUROC **0.5000**,
average precision **0.1522**, and Brier **0.1297**. Expected precision for a random review list is **15.22%**.
The dummy's ECE is **0.0259**, slightly lower than several fitted models. A constant prediction can have a
modest average gap while providing no useful ranking, which is one reason to read several metrics together.

These top-k numbers differ from Day 70 because Day 70 used probability thresholds. For example, the
baseline threshold flagged 118 discharges on Day 70; today's baseline list contains 141.

### What the results suggest

- **Sodium distance** has the highest average precision. Its top-141 list finds four more readmissions
  than the baseline list. Its ECE is higher than the baseline's, so not every metric improved.
- **Both, stronger penalty** has the lowest Brier score among the fitted models, but only by a small margin.
- **Gradient boosting** has training AUROC **0.8325** and validation AUROC **0.6840**.
  Its average precision is **0.5664** on training data and **0.3486** on validation data.
  This gap suggests overfitting.
- All six models predict average risks above the observed validation rate of **15.22%**.
  For the baseline's highest-risk calibration group, mean predicted risk is **36.4%** and observed
  readmission is **30.9%** (29 of 94).
- The baseline and Both features lists share **122 of 141** discharges at 30% capacity.
  The baseline and gradient boosting lists share **99 of 141**. Similar overall scores can still produce
  different review lists.
- For Both features, shuffling **prior admissions** produced the largest average drop in average
  precision (**0.0728**), followed closely by **age** (**0.0716**).

### Different review capacities

| Capacity | Reviewed | Baseline: readmitted | Baseline precision | Both features: readmitted | Both features precision |
| --- | --- | --- | --- | --- | --- |
| 5% | 23 | 10 | 43.5% | 12 | 52.2% |
| 10% | 47 | 18 | 38.3% | 22 | 46.8% |
| 20% | 94 | 29 | 30.9% | 30 | 31.9% |
| 30% | 141 | 37 | 26.2% | 40 | 28.4% |

Smaller lists concentrate on the highest scores and tend to have higher precision here, but they miss
more readmissions overall.

### Paired bootstrap: sodium distance versus baseline

| Metric | Difference | 95% paired bootstrap interval |
| --- | --- | --- |
| AUROC | +0.0012 | -0.0201 to +0.0226 |
| Average precision | +0.0143 | -0.0303 to +0.0595 |
| Brier score | -0.0011 | -0.0041 to +0.0021 |
| Precision at 141 | +0.0284 | -0.0179 to +0.0638 |

**Decision:** keep the **Day 69 baseline** for app scoring. Every paired bootstrap interval across all
candidate comparisons includes zero. These intervals differ slightly from Day 70 because today's
bootstrap uses a different seed.

## What Ran Locally vs Reference

- **Ran on the lesson box:** the Day 71 pipeline, all six models, local SQLite top-k checks, calibration,
  paired bootstrap, permutation importance, and **90 pytest checks**: 69 retained from Days 69-70 and
  21 new checks. Nine checks in total use Streamlit AppTest. A local Streamlit server health check also passed.
- **Reference only:** no Snowflake or cloud service is needed for today's exercise, and none was used.

## Hands-On Exercise (60 to 90 Minutes)

1. **(10 min) Read exercise/capstone/iteration.py.** Trace how the DischargeFeatures transformer learns and reuses the sodium median.
2. **(10 min) Run** python run_day71_pipeline.py from exercise/. Confirm that it reproduces the Day 69 baseline and the Day 70 candidates.
3. **(10 min) Compare outputs/day71_top_k.sql with pandas.** Check that each model reviews 141 validation discharges.
4. **(15 min) Start the app** with python -m streamlit run app.py and open **Model Iteration**. Switch models, set capacity to 10%, and inspect all four tabs.
5. **(15 min) Review calibration, overfitting, importance, and bootstrap intervals.** Explain why gradient boosting does not replace the baseline.
6. **(5 min) Run** python -m pytest -v.
7. **(15 min) Write your own observations** in exercise/docs/day71_findings.md, including one metric that improved and one that did not.

Optional experiment: in a local copy, change the stronger-penalty experiment's C from 0.1 to 0.5 and
rerun the pipeline. Record the result rather than repeatedly searching for the best validation score.
Restore C to 0.1 and rerun the pipeline before committing.

## Commit Steps

From the parent folder of your repository. The published lesson files use **ds-genai-90-days/days/day71**.

```bash
cd ds-genai-90-days
git pull
git status --short
git add days/day71
git -c user.name="Todor Papazov" -c user.email="127812618+TodorPapazov@users.noreply.github.com" commit -m "Add Day 71 exercise: capstone feature engineering and model iteration"
git push
```

If you chose to keep your own personal copy in a top-level folder named day71 instead, stage that
folder with git add day71. The published site reads days/day71.

## Key Interview Talking Points

- Put learned feature transformations inside the pipeline so training and prediction use the same values.
- Compare a new model with an existing baseline and a dummy model.
- Use ablations to see what each feature contributes.
- Distinguish ranking, calibration, and performance at a fixed review capacity.
- Compare training and validation scores to look for overfitting.
- A small validation gain is uncertain when its bootstrap interval includes zero.
- Repeatedly tuning against the same validation data can overfit that data too.
- Keep test outcomes out of model iteration.

## Limitations

All data is simulated, and none of these results is clinical evidence. The validation split contains
only 72 readmissions. Today's comparison uses the same validation data that Day 70 used to inspect
candidate features. Next steps for the finished capstone would include a dedicated calibration review,
subgroup analysis, and one final evaluation after fixing the chosen model.
The department restrictions still apply only to the Discharge Assistant page.
Other pages display aggregate or row-level simulated data across departments, as on earlier days.

## Looking Ahead to Day 72

Tomorrow on Day 72, you will add data quality checks: introduce simulated problems into copies of the
discharge data and build a report showing which records need attention before modeling.
