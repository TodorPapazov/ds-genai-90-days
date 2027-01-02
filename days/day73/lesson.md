# Day 73: Healthcare Capstone Probability Calibration

**Data Science + Gen AI 90-day plan**

## Core Concept

On Day 71, all six models predicted average readmission risks that were a little higher than the
actual rate in the validation period. Yesterday (Day 72) you added data quality checks and a training
gate. Today you adjust the Day 69 baseline's predicted probabilities and check whether the adjustment
helps on later discharges. You also add a seventh Streamlit page, **Calibration**.
The exercise uses the same simulated cohort of 2,400 discharges and the same outer temporal split.

Day 34 introduced calibration and drift with a different simulated readmission dataset.
Today you apply those ideas to the capstone and separate calibration, model selection, and testing.

### Discrimination and calibration are different

**Discrimination** describes how well a model ranks patients who are readmitted above patients who
are not. ROC AUC and average precision measure this behavior.

**Calibration** asks whether the predicted probabilities match observed frequencies.
If a model gives many similar patients a 20% readmission risk, about 20 of every 100 should be
readmitted within 30 days. A care team that uses a displayed risk, or a fixed risk threshold,
needs the probability itself to be meaningful.

### Four measures

1. **Reliability diagram:** divide discharges into bins by predicted probability. Plot the mean
   predicted probability in each bin against the observed readmission rate. Perfect calibration
   follows the diagonal. Points below the diagonal mean predictions are too high.
2. **Calibration-in-the-large:** compare the overall mean prediction with the overall observed rate.
   Today the gap is **mean predicted probability minus observed rate**. A positive gap means
   overprediction. The sum of all probabilities is the expected number of readmissions.
   Some clinical papers instead report observed divided by expected readmissions; the code saves
   that ratio too.
3. **Brier score:** the average of (predicted probability minus 0/1 outcome) squared. Lower is better.
   Brier score reflects both calibration and discrimination, so compare it with a reliability diagram.
   **Brier skill** compares the model with always predicting the training rate, 17.76%.
   A positive skill score means the model has a lower Brier score than that constant prediction.
4. **Expected calibration error (ECE):** the weighted average absolute gap between mean predicted
   probability and observed rate across bins. Today's main ECE uses five equal-sized bins, as on Day 71.

ECE depends on the bins. With ten equal-sized bins, uncalibrated test ECE is **0.0375**, compared with
**0.0149** with five bins. Isotonic ECE also changes: it is 0.0322 with five bins and 0.0362 with ten,
which makes its ten-bin ECE slightly lower than the uncalibrated model's 0.0375.
Always use the same bin definition when comparing models.

The code also saves **log loss**. Log loss strongly penalizes confident wrong predictions.
Isotonic regression can output exactly 0 or 1, so values are clipped slightly before calculating log loss.

### Keep four periods in time order

The original training, validation, and test periods remain unchanged. Today divides only validation
into two parts. All discharges on the same date stay together.

| Period | Dates (2026) | Discharges | Readmissions | Observed rate | Use |
| --- | --- | --- | --- | --- | --- |
| Train | 2026-01-01 to 2026-06-16 | 1,436 | 255 | 17.76% | Fit baseline and preprocessing |
| Calibration | 2026-06-17 to 2026-07-11 | 233 | 36 | 15.45% | Fit sigmoid and isotonic calibrators |
| Selection | 2026-07-12 to 2026-08-08 | 240 | 36 | 15.00% | Choose method and thresholds |
| Test | 2026-08-09 to 2026-09-30 | 491 | 88 | 17.92% | Report locked results |

1. Run the Day 72 quality gate and fit the Day 69 logistic regression on **training** data.
   Preprocessing learns only from this period.
2. Freeze that model and fit sigmoid and isotonic calibrators on **calibration** data.
3. Choose the method with the lowest Brier score on **selection** data. Choose each method's
   decision threshold on this same selection period.
4. Lock those choices and report results on **test** data.

Do not fit a calibrator on the predictions for the base model's own training data, because those
predictions are usually more optimistic. Do not judge a calibrator by the data used to fit it.
Isotonic regression has a Brier score of **0.1058** on the calibration period, where it was fitted,
but **0.1284** on the selection period.

By default, scikit-learn's **CalibratedClassifierCV** uses stratified cross-validation.
Those folds are not a forward-in-time split. Here the code wraps the fitted baseline in
**FrozenEstimator**, which keeps the baseline unchanged while CalibratedClassifierCV learns only
the calibration mapping. FrozenEstimator requires scikit-learn 1.6 or later, so today's
requirements.txt raises the minimum version to 1.6.

### Sigmoid (Platt) versus isotonic calibration

- **Sigmoid, or Platt, calibration** fits a smooth S-shaped curve. It learns only a few parameters
  and is usually more stable when the calibration sample is small.
- **Isotonic regression** learns a nondecreasing step function. It is more flexible, but it can
  overfit small samples. Our calibration period contains only 36 readmissions.

If the fitted sigmoid curve is strictly increasing, it preserves the order of patients and therefore
ROC AUC. Isotonic regression can give the same probability to many patients. On the test period,
the uncalibrated and sigmoid versions each have **491** distinct probabilities; isotonic has **26**.

## Verified Local Results (Simulated Data, Seed 69)

### Selection and test periods

| Period | Version | Mean predicted | Observed | Brier | ECE | Log loss | ROC AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Selection | Uncalibrated | 17.35% | 15.00% | 0.1234 | 0.0328 | 0.4088 | 0.6503 |
| Selection | Sigmoid (Platt) | 14.71% | 15.00% | 0.1228 | 0.0317 | 0.4096 | 0.6503 |
| Selection | Isotonic | 14.96% | 15.00% | 0.1284 | 0.0314 | 0.4648 | 0.6703 |
| Selection | Dummy (training rate) | 17.76% | 15.00% | 0.1283 | 0.0482 | 0.4254 | 0.5000 |
| Test | Uncalibrated | 17.61% | 17.92% | 0.1297 | 0.0149 | 0.4177 | 0.7184 |
| Test | Sigmoid (Platt) | 15.03% | 17.92% | 0.1304 | 0.0289 | 0.4211 | 0.7184 |
| Test | Isotonic | 15.23% | 17.92% | 0.1312 | 0.0322 | 0.4535 | 0.7111 |
| Test | Dummy (training rate) | 17.76% | 17.92% | 0.1471 | 0.0253 | 0.4702 | 0.5000 |

The dummy predicts the training readmission rate for every discharge.

On the selection period, sigmoid calibration reduced the average prediction from **17.35%** to
**14.71%**, close to the observed **15.00%**. It had the lowest selection Brier score, **0.1228**,
so the fixed selection rule chose it.

On the later test period, the observed readmission rate was **17.92%** (88 of 491 discharges).
The calibration and selection periods had lower rates, **15.45%** and **15.00%**.
Both calibrators learned to lower the predictions during validation.
On test data, the uncalibrated average was **17.61%**, sigmoid was **15.03%**, and isotonic was
**15.23%**. In terms of counts, the uncalibrated model expected **86.5** readmissions, sigmoid
expected **73.8**, and isotonic expected **74.8**, compared with **88** observed.

A paired bootstrap resampled the same test discharges 500 times while keeping the fitted models fixed.

| Comparison with uncalibrated model | Test Brier difference | 95% bootstrap interval |
| --- | --- | --- |
| Sigmoid (Platt) | +0.0006 | -0.0012 to +0.0023 |
| Isotonic | +0.0014 | -0.0036 to +0.0061 |

Negative differences favor calibration. Both intervals include zero, so the Brier differences are
uncertain. The average-risk and ECE results still show that calibration did not improve this test period.
The dummy has a good overall average on the test period, which shows why calibration alone is not
enough: the dummy cannot rank patients, and its Brier score is clearly worse than the baseline's.

**Decision:** keep the Day 69 baseline for the existing Risk Model and Discharge Assistant pages.
Show all versions on the new Calibration page. The preselected sigmoid version remains recorded as
the result of the experiment. Do not refit a calibrator using this test period and then report the
same period as an independent test. Evaluate any future revision on a new later period.

### Calibration by patient subgroup

One global calibrator is applied to every patient. The following are test-period results.
The interval is a Wilson 95% confidence interval for the observed rate.

| Type | Group | Discharges | Readmissions | Observed | 95% interval | Uncalibrated | Sigmoid | Isotonic |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Age | 18-49 (small) | 68 | 7 | 10.29% | 5.08% to 19.76% | 9.06% | 6.88% | 6.97% |
| Age | 50-64 | 181 | 21 | 11.60% | 7.71% to 17.09% | 14.85% | 12.28% | 11.80% |
| Age | 65-79 | 165 | 37 | 22.42% | 16.73% to 29.37% | 19.98% | 17.25% | 17.24% |
| Age | 80+ | 77 | 23 | 29.87% | 20.80% to 40.85% | 26.55% | 23.94% | 26.29% |
| Department | Cardiology | 215 | 39 | 18.14% | 13.56% to 23.83% | 18.15% | 15.72% | 16.97% |
| Department | Internal Medicine | 91 | 12 | 13.19% | 7.71% to 21.65% | 16.10% | 13.46% | 12.80% |
| Department | Pulmonology | 110 | 24 | 21.82% | 15.12% to 30.42% | 16.16% | 13.48% | 12.68% |
| Department | Oncology | 75 | 13 | 17.33% | 10.42% to 27.43% | 20.02% | 17.26% | 16.97% |
| Living | Lives with others | 342 | 55 | 16.08% | 12.57% to 20.35% | 15.93% | 13.40% | 13.32% |
| Living | Lives alone | 149 | 33 | 22.15% | 16.23% to 29.47% | 21.45% | 18.79% | 19.62% |

Pulmonology had the largest sigmoid gap among the four departments: **21.82%** observed versus
**13.48%** predicted, compared with **16.16%** for the uncalibrated model.
For patients aged 50 to 64, sigmoid calibration moved the average closer to the observed rate:
**14.85%** uncalibrated, **12.28%** sigmoid, and **11.60%** observed.

The saved file also includes diagnosis groups. A group is marked small when it has fewer than
50 discharges or fewer than 10 readmissions. This is a teaching rule, not a statistical standard.
The 18-49 age group is marked small because it has only 7 readmissions.
Separate calibrators for small subgroups could be unstable.
These are descriptive checks; they do not establish whether a model is fair or unfair.

A local SQLite query reproduces the department counts, averages, and Brier scores.
The pipeline confirms that SQL and pandas agree.

### Choose a decision threshold after calibration

Changing probabilities changes which patients cross a fixed threshold.
After fitting the calibrators, today's code chooses a separate threshold for each version on the
selection period. It reuses the Day 69 rule: maximize recall while flagging at most 30% of discharges,
using a grid of thresholds in steps of 0.01.

| Version | Rule | Threshold | Flagged test discharges | Readmissions found | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- |
| Uncalibrated | Locked capacity threshold | 0.21 | 146 (29.7%) | 48 of 88 | 32.88% | 54.55% |
| Uncalibrated | Fixed 0.20 | 0.20 | 157 (32.0%) | 50 of 88 | 31.85% | 56.82% |
| Uncalibrated | Fixed 0.50 | 0.50 | 10 (2.0%) | 8 of 88 | 80.00% | 9.09% |
| Sigmoid (Platt) | Locked capacity threshold | 0.18 | 145 (29.5%) | 48 of 88 | 33.10% | 54.55% |
| Sigmoid (Platt) | Fixed 0.20 | 0.20 | 127 (25.9%) | 42 of 88 | 33.07% | 47.73% |
| Sigmoid (Platt) | Fixed 0.50 | 0.50 | 10 (2.0%) | 8 of 88 | 80.00% | 9.09% |
| Isotonic | Locked capacity threshold | 0.26 | 61 (12.4%) | 28 of 88 | 45.90% | 31.82% |
| Isotonic | Fixed 0.20 | 0.20 | 158 (32.2%) | 51 of 88 | 32.28% | 57.95% |
| Isotonic | Fixed 0.50 | 0.50 | 28 (5.7%) | 18 of 88 | 64.29% | 20.45% |

At a fixed threshold of 0.20, sigmoid calibration flagged 127 test discharges instead of 157,
and found 42 readmissions instead of 50. With their own locked thresholds, the uncalibrated and
sigmoid models flagged 146 and 145 discharges, and each found 48 readmissions.
Isotonic steps make threshold choice less precise: going to a lower step on the selection period
would have exceeded 30% capacity, so its locked threshold flags fewer patients.

Day 69 chose a threshold of **0.23** for the uncalibrated model using the entire validation period.
That original rule flagged **128** test discharges and found **42** readmissions.
Today's uncalibrated threshold differs because it was chosen on only the later half of validation.
A threshold that respects capacity in one period can exceed it in another, so monitor the actual workload.

The app also shows **net benefit**:
**true positives / n - false positives / n * t / (1 - t)**.
The threshold t describes the tradeoff between finding a readmission and doing an extra review
for a patient who is not readmitted. Compare the result with reviewing everyone or reviewing no one
additionally. These weights are illustrative. Every patient still receives standard discharge follow-up.

## Skills From Healthcare Job Postings

A December 2026 [Rezilient Health Data Scientist posting](https://www.tealhq.com/job/data-scientist_7ea1accbbe47a7fc5a4fd23f6515f700b3238)
describes predicting health risks, evaluating model accuracy and bias, and building decision support.
It asks for Python or R, SQL, and time-aware methods that avoid leakage.

Abiomed's [Data Scientist, Clinical Decision Support posting](https://jobrxiv.org/job/data-scientist-clinical-decision-support-llms/)
describes developing and validating predictive solutions and clinical decision support tools with
scikit-learn and other frameworks.

These postings do not specifically require the calibration metrics used today. Calibration is one
way to evaluate whether a risk score is suitable for supporting clinical decisions.
In an interview, describe this capstone as a learning project with simulated data.
You can explain how you kept time periods separate and why you retained the original model when
the later test did not support recalibration.

## What Ran Locally vs Reference

- **Ran on the lesson box:** the Day 73 pipeline, the Day 72 quality gate, sigmoid and isotonic
  calibration, local SQLite department checks, and **177 pytest checks**: 137 retained from
  Days 69-72 and 40 new checks. 19 checks in total use Streamlit AppTest.
  A local Streamlit server health check also passed.
- **Reference only:** snowflake_day73_reference.md contains an optional Snowflake query that was
  **not run**. No Snowflake or cloud service is needed for today's exercise.

## Hands-On Exercise (60 to 90 Minutes)

1. **(10 min)** Read capstone/calibration.py and identify the role of training, calibration, selection, and test data.
2. **(10 min)** Run python run_day73_pipeline.py from exercise/. Compare selection and test metrics in outputs/day73_metrics.csv.
3. **(10 min)** Inspect outputs/day73_subgroups.csv. Compare the department results with outputs/day73_sql_departments.csv and outputs/day73_departments.sql.
4. **(15 min)** Start the app with python -m streamlit run app.py and open Calibration. Change the evaluation period and the number of bins, then inspect a discharge on the Calibration mapping tab.
5. **(15 min)** On the Patient subgroups tab, compare age groups and departments. On the Decision threshold tab, compare each locked threshold with a fixed threshold of 0.20.
6. **(5 min)** Run python -m pytest -v.
7. **(15 min)** Write your own observations in docs/day73_findings.md, including which probability version you would use and one subgroup that needs further review.

Optional experiment: open outputs/day73_ece_sensitivity.csv and compare equal-sized bins with
equal-width bins. The selected method does not change when you change the displayed bins.

## Commit Steps

From the parent folder of your repository. The published lesson files use **ds-genai-90-days/days/day73**.

```bash
cd ds-genai-90-days
git pull
git status --short
git add days/day73
git -c user.name="Todor Papazov" -c user.email="127812618+TodorPapazov@users.noreply.github.com" commit -m "Add Day 73 exercise: capstone probability calibration"
git push
```

If you chose to keep your own personal copy in a top-level folder named day73 instead, stage that
folder with git add day73. The published site reads days/day73.

## Key Interview Talking Points

- Distinguish discrimination from calibration, and report both.
- Fit calibrators on held-out data and respect time order for a model that predicts future discharges.
- Use sigmoid calibration as a stable starting point; isotonic calibration needs more data.
- Report the bin definition with ECE and compare Brier scores with a constant baseline.
- Recheck decision thresholds after calibration using a separate selection period.
- Report subgroup counts and uncertainty, and monitor calibration over time.
- Keep the original model if recalibration does not help.

## Limitations

All data is simulated. The differences between periods may partly be random variation; this exercise
does not establish a cause. The calibration and selection periods are small.
Day 69 already reported test results for the baseline, so this is not the first time the capstone
has displayed test metrics. Today's calibration choices did not use test outcomes.
The Day 72 quality gate checks the structure and values of the whole batch before fitting, but it
does not fit preprocessing or models on test data.

As noted in the data contract, adjacent periods have no gap for waiting 30 days until readmission
labels are known. A live system would need that gap. The bootstrap keeps fitted models fixed and
does not include uncertainty from retraining.

The Risk Model and Discharge Assistant continue to use the Day 69 baseline.
Department restrictions still apply only to the Discharge Assistant page; other pages display
simulated data across departments, as on earlier days.

## Looking Ahead to Day 74

Tomorrow on Day 74, you will work on explainability and error analysis: which inputs influence
the readmission model's predictions, and how false alarms differ from missed readmissions.
