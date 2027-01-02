# Day 73 Exercise: Healthcare Capstone Probability Calibration

Continuation of the Days 69-95 healthcare capstone started on Day 69. This folder is a complete copy
of the Day 72 app with a new Calibration page. All data is simulated (seed 69).
Time: 60 to 90 minutes.

## New today

- capstone/calibration.py: chronological calibration and selection periods, sigmoid and isotonic calibration, metrics, subgroups, thresholds, and bootstrap comparison.
- views/calibration.py: the seventh Streamlit page, **Calibration**.
- run_day73_pipeline.py: fits the calibrators, locks choices, and evaluates the test period.
- tests/test_day73_calibration.py: 40 new tests.
- docs/day73_findings.md: reference findings and space for your own notes.
- snowflake_day73_reference.md: optional Snowflake reference, **not run**.

The Risk Model and Discharge Assistant pages continue to use the Day 69 baseline.
Day 73 requires scikit-learn 1.6 or later because it uses FrozenEstimator.

## Run

From the repository root:

```bash
cd days/day73/exercise
python -m venv .venv
```

Activate the environment with source .venv/bin/activate on macOS or Linux, or .venv\Scripts\activate
in Windows Command Prompt. You can also use an existing Conda environment:
conda create -n day73 python=3.12, then conda activate day73.

```bash
python -m pip install -r requirements.txt
python run_day73_pipeline.py
python -m pytest -v
python -m streamlit run app.py
```

The app opens at http://localhost:8501. Stop it with Ctrl+C.

## Hands-on steps

1. (10 min) Read capstone/calibration.py and identify the role of training, calibration, selection, and test data.
2. (10 min) Run python run_day73_pipeline.py from exercise/. Compare selection and test metrics in outputs/day73_metrics.csv.
3. (10 min) Inspect outputs/day73_subgroups.csv. Compare the department results with outputs/day73_sql_departments.csv and outputs/day73_departments.sql.
4. (15 min) Start the app with python -m streamlit run app.py and open Calibration. Change the evaluation period and the number of bins, then inspect a discharge on the Calibration mapping tab.
5. (15 min) On the Patient subgroups tab, compare age groups and departments. On the Decision threshold tab, compare each locked threshold with a fixed threshold of 0.20.
6. (5 min) Run python -m pytest -v.
7. (15 min) Write your own observations in docs/day73_findings.md, including which probability version you would use and one subgroup that needs further review.

## Use calibration yourself

From exercise/, start Python and run:

```python
from capstone.calibration import run_calibration, subgroup_table
from capstone.data import load_cohort

result = run_calibration(load_cohort())
print(result.model.selected)
print(result.model.thresholds)

test = result.parts["test"]
print(result.model.predict(test).head())
print(subgroup_table(result.scored["test"], result.model, "department"))
```

## Outputs

- run_output.txt: today's console summary
- outputs/day73_calibration.json: Day 73 summary results
- outputs/day73_splits.csv: chronological periods
- outputs/day73_metrics.csv: probability metrics for each period and version
- outputs/day73_reliability.csv: reliability diagram bins
- outputs/day73_mapping.csv: sigmoid and isotonic mappings
- outputs/day73_predictions.csv: simulated predictions for calibration, selection, and test periods
- outputs/day73_subgroups.csv: test results by age, department, living situation, and diagnosis
- outputs/day73_thresholds.csv: decisions at locked and fixed thresholds
- outputs/day73_net_benefit.csv: illustrative test net benefit
- outputs/day73_ece_sensitivity.csv: test ECE with different bins
- outputs/day73_bootstrap.csv: paired bootstrap Brier differences
- outputs/day73_departments.sql and outputs/day73_sql_departments.csv: local SQLite department check
- pytest_output.txt: saved test results

Rerunning an earlier day's pipeline overwrites run_output.txt. If you do so, run run_day73_pipeline.py afterwards.

## Commit steps

From the parent folder of ds-genai-90-days:

```bash
cd ds-genai-90-days
git pull
git status --short
git add days/day73
git -c user.name="Todor Papazov" -c user.email="127812618+TodorPapazov@users.noreply.github.com" commit -m "Add Day 73 exercise: capstone probability calibration"
git push
```

If your personal copy is in a top-level folder named day73, use git add day73 instead.
If you are already inside the repository, start from its root.
Do not commit .venv or any credentials.
