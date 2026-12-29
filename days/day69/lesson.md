# Day 69: Healthcare Capstone Kickoff with Streamlit

**Data Science + Gen AI 90-day plan**

## Core Concept

Yesterday (Day 68) you finished the Days 55-68 block with an end-to-end clinical discharge assistant.
Today starts the **healthcare capstone (Days 69-95)**. You will spend the remaining project days building
one portfolio app that combines machine learning and a generative AI assistant, with interview-prep
review in the final days.

The capstone is a **30-day readmission risk and clinical discharge assistant app**. A care coordination
team has limited time, so the app ranks discharged patients for human follow-up review and retrieves
the relevant parts of each discharge note. Everything uses simulated data.

### Start with the decision, then write a charter

Before training a model, write down who will use the app and what decision it supports.
Here, the user is a care coordinator, and the decision happens when a patient leaves the hospital.
The coordinator decides which patients to call first.

A **project charter** is a short agreement about the problem, users, scope, requirements, risks,
and definition of done. It also lists what the project will not do. This prevents the project from
growing into an unmanageable system. The charter is in exercise/docs/project_charter.md.

### A data contract makes the input explicit

A **data contract** says what each row means, which columns exist, which values are allowed, and when
the information becomes available. In this project, one row is one simulated patient's discharge.
The contract is written in exercise/docs/data_contract.md and enforced by capstone/data.py.
If a file has an impossible age, a duplicate patient, or an unexpected column, the pipeline stops.

Only **sodium** may be missing. The model fills missing sodium with the median learned from the
training data.

### Leakage: use only what is known at discharge

**Data leakage** happens when a model learns from information that would not be available when it
makes a real prediction. The simulated table includes post_discharge_calls_30d, the number of calls
recorded after discharge. Patients who are readmitted tend to have more such calls. Using that
column makes a test score look much better, but the value does not exist at discharge.

To make this visible, the pipeline trains a separate demonstration model with that column.
The demonstration model is discarded and never used to score patients in the app.

### Split by time

The data is split by discharge date:

- **Training set:** earlier discharges, used to fit preprocessing and the model.
- **Validation set:** the middle period, used to choose the review threshold.
- **Test set:** later discharges, used to report performance on unseen data.

The care team is assumed to be able to review at most 30% of discharges. The threshold is the one
that catches the most readmissions on the validation set without flagging more than 30%.

### Read several metrics

- **ROC AUC** measures how well the model ranks readmitted patients above those who were not readmitted. A random ranking scores about 0.5.
- **Average precision** summarizes how precise the model is as it finds more of the readmitted patients. Compare it with the share of patients who were readmitted.
- **Brier score** is the average squared difference between predicted probability and the actual 0 or 1 outcome. Lower is better.
- **Precision** is the share of flagged patients who were actually readmitted.
- **Recall** is the share of readmitted patients whom the model flagged.

Accuracy alone is misleading when most patients are not readmitted. A dummy model that flags nobody
is correct for most patients and still finds zero readmissions.

### Put the pieces behind a Streamlit app

Streamlit turns a Python script into a web app and reruns the script when the user changes a widget.
The entry point app.py uses st.navigation to define three pages:

1. **Cohort EDA:** filter by department and compare readmission rates.
2. **Risk Model:** compare the model with a baseline, explore the threshold, and score a what-if patient.
3. **Discharge Assistant:** ask a question about one simulated encounter and see cited sources.

st.cache_resource stores the trained model so Streamlit does not retrain it after every click.
Data preparation and modeling live outside the page files, which makes them easy to test.

The assistant is a **stub**: a small working version with a simpler implementation that later days
will replace or extend. It reuses exact copies of Day 68's BM25 retrieval, safety guards, and audit
chain. It checks the user before searching, searches only the selected encounter and its matching
guideline, quotes the best passages with citations, and abstains when the sources do not support
an answer. It does not call a language model yet.

```text
simulated discharges
  -> data contract validation
  -> temporal split: train / validation / test
  -> baseline logistic regression + dummy baseline
  -> Streamlit: Cohort EDA | Risk Model | Discharge Assistant
                                  |
                 Day 68 guards -> scoped BM25 retrieval -> cited extract -> redaction -> audit
```

## What Ran Locally vs Reference

- **Ran on the lesson box:** data generation, contract validation, model training and evaluation,
  assistant probes, the full pytest suite including Streamlit AppTest, and a local Streamlit server
  health check.
- **Reference only:** Snowflake SQL, Streamlit in Snowflake, and Cortex in
  exercise/snowflake_capstone_reference.md. No Snowflake connection was available, so this code
  was not run. You can run it in Snowsight with an X-Small warehouse and AUTO_SUSPEND = 60.
  Warehouses and Cortex consume credits.

## Verified Local Results (Simulated Data, Seed 69)

The cohort has **2,400** simulated discharges from 2026-01-01 to 2026-09-30.
**415 (17.29%)** were readmitted within 30 days. Sodium is missing for **188 (7.83%)**;
the training median used for imputation is **139.1 mmol/L**.

| Diagnosis | Discharges | Readmitted | Readmission rate |
| --- | --- | --- | --- |
| Heart failure | 582 | 139 | 23.88% |
| Oncology | 391 | 68 | 17.39% |
| COPD | 506 | 85 | 16.80% |
| Type 2 diabetes | 474 | 74 | 15.61% |
| Chest pain | 447 | 49 | 10.96% |

Patients with no prior admissions in the previous 12 months had a readmission rate of **12.90%**
(136 of 1,054). Patients with three or more had a rate of **37.90%** (47 of 124).

| Split | Discharges | Dates | Readmission rate |
| --- | --- | --- | --- |
| Train | 1,436 | 2026-01-01 to 2026-06-16 | 17.76% |
| Validation | 473 | 2026-06-17 to 2026-08-08 | 15.22% |
| Test | 491 | 2026-08-09 to 2026-09-30 | 17.92% |

The validation set selected a threshold of **0.23**. At that threshold it flagged 118 of 473
validation discharges (24.95%).

### Held-out test results (491 discharges, 88 readmitted)

| Model | ROC AUC | Average precision | Brier score | Accuracy | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic regression, threshold 0.23 | **0.7184** | **0.4210** | **0.1297** | 0.7312 | 0.3281 | **0.4773** |
| Logistic regression, threshold 0.50 | 0.7184 | 0.4210 | 0.1297 | 0.8330 | 0.8000 | 0.0909 |
| Dummy baseline | 0.5000 | 0.1792 | 0.1471 | 0.8208 | 0.0000 | 0.0000 |
| Leaky demonstration, threshold 0.50, not used | 0.9117 | 0.7830 | 0.0756 | 0.9063 | 0.8088 | 0.6250 |

At threshold 0.23, the model flagged **128** test discharges: **42** were readmitted and **86** were not.
It missed **46** readmissions, and **317** discharges were correctly not flagged.
The share flagged on the test set is 128 / 491 = **26.07%**.

The dummy baseline has higher accuracy (82.08%) than the model at 0.23 (73.12%), but the dummy
finds no readmissions. The logistic regression is more useful because it concentrates readmissions
into a smaller review list: 32.81% of flagged patients were readmitted, compared with 17.92% of all
test patients. The leaky demonstration reaches a ROC AUC of 0.9117 only by using information recorded
after discharge.

### Test results by age group

| Age group | Discharges | Readmitted | Mean predicted risk | Observed rate | Recall |
| --- | --- | --- | --- | --- | --- |
| 18-49 | 68 | 7 | 9.06% | 10.29% | 0.00% |
| 50-64 | 181 | 21 | 14.85% | 11.60% | 38.10% |
| 65-79 | 165 | 37 | 19.98% | 22.42% | 48.65% |
| 80+ | 77 | 23 | 26.55% | 29.87% | 69.57% |

The model flagged only 2 discharges in the 18-49 group and found none of that group's 7 readmissions.
The groups are small, but this is a reason to review subgroup performance before trusting the model.
Every patient still receives standard discharge follow-up.

### Assistant probes and tests

All **12 of 12** assistant probes behaved as expected: 6 answered with citations, 2 abstained,
and 4 were blocked or denied. Answers to questions about phone numbers showed [PHONE] instead of
the simulated number. The audit chain had 12 entries and verified successfully.
All 7 kickoff checks passed, and **51 pytest checks passed**, including 4 Streamlit AppTest checks.

## Hands-On Exercise (60 to 90 Minutes)

1. **(10 min) Read exercise/docs/project_charter.md.** Review the users, requirements, risks, and proposed roadmap.
2. **(10 min) Read exercise/docs/data_contract.md and exercise/capstone/data.py.** Identify the label, allowed features, and excluded columns.
3. **(10 min) Install requirements and run** python run_day69_pipeline.py from exercise/.
4. **(15 min) Read exercise/capstone/model.py.** Follow the temporal split, preprocessing, and threshold selection.
5. **(15 min) Start the app** with python -m streamlit run app.py. Filter departments, move the threshold slider, try a what-if estimate, and ask the assistant questions as different demo users.
6. **(10 min) Read exercise/capstone/assistant.py** to see how Day 68 retrieval, guards, tracing, and auditing are reused.
7. **(5 min) Run** python -m pytest -v.
8. **(10 min) Personalize the charter** with one requirement of your own and one open question for Day 70.

## Commit Steps

```bash
cd ds-genai-90-days
git pull
git add days/day69
git -c user.name="Todor Papazov" -c user.email="127812618+TodorPapazov@users.noreply.github.com" commit -m "Add Day 69 exercise: healthcare capstone kickoff with Streamlit"
git push
```

## Key Interview Talking Points

- Define the user, the decision point, and the action before choosing a model.
- Write the data contract as executable validation, and fail clearly when input data breaks it.
- Use a temporal split and fit preprocessing only on training data.
- Choose thresholds according to operational capacity, using validation data.
- Compare with a simple baseline and avoid relying on accuracy for imbalanced outcomes.
- A surprisingly high score can be a sign of leakage.
- Keep UI code separate from data and model code, cache expensive work, and test both layers.
- In a clinical assistant, apply access checks before retrieval, cite sources, and abstain when evidence is missing.

## Limitations

The data is simulated, and the relationships in it were created for teaching. The assistant quotes
retrieved text without generating new text. The demo user selector is only for demonstrating guards;
department restrictions currently apply to the assistant page, while the other two pages show the
whole simulated cohort. The retrospective split also assumes all labels are already known; a live
system would need to account for the 30 days required to observe each label.

## Looking Ahead to Day 70

Tomorrow on Day 70, you will do a deeper exploratory analysis of the simulated discharge cohort,
looking at how readmission rates vary across patient groups and which patterns could improve the baseline.
