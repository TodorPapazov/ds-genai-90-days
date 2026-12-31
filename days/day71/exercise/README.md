# Day 71 Exercise: Healthcare Capstone Feature Engineering and Model Iteration

Continuation of the Days 69-95 healthcare capstone started on Day 69. This folder is a complete copy
of the Day 70 app with a new Model Iteration page. All data is simulated (seed 69).
Time: 60 to 90 minutes.

## New today

- capstone/iteration.py: a custom feature transformer, six model pipelines, validation metrics, calibration, top-k review lists, bootstrap intervals, and permutation importance.
- views/iteration.py: the fifth Streamlit page, **Model Iteration**.
- run_day71_pipeline.py: runs today's comparison and saves day71 outputs.
- tests/test_day71_iteration.py: 21 new tests.
- docs/day71_findings.md: reference findings and space for your own notes.

The retained Day 69 and Day 70 files support the existing app and regression tests.
The Risk Model and Discharge Assistant pages continue to use the Day 69 baseline.
The existing Snowflake reference files remain optional and were not run.

## Run

From the repository root:

```bash
cd days/day71/exercise
python -m venv .venv
```

Activate the environment with source .venv/bin/activate on macOS or Linux, or .venv\Scripts\activate
in Windows Command Prompt. You can also use an existing Conda environment:
conda create -n day71 python=3.12, then conda activate day71.

```bash
python -m pip install -r requirements.txt
python run_day71_pipeline.py
python -m pytest -v
python -m streamlit run app.py
```

The app opens at http://localhost:8501. Stop it with Ctrl+C.

## Hands-on steps

1. (10 min) Read capstone/iteration.py and trace how the transformer learns and reuses the sodium median.
2. (10 min) Run the pipeline. Confirm that it reproduces the Day 69 baseline and the Day 70 candidates.
3. (10 min) Compare outputs/day71_top_k.sql with pandas. Each model reviews 141 validation discharges.
4. (15 min) Start the app and open Model Iteration. Switch models, set capacity to 10%, and inspect all four tabs.
5. (15 min) Review calibration, overfitting, importance, and bootstrap intervals.
6. (5 min) Run the tests.
7. (15 min) Add your observations to docs/day71_findings.md.

## Use the pipeline yourself

From exercise/, start Python and run:

```python
from capstone.data import FEATURES, TARGET, load_cohort
from capstone.model import temporal_split
from capstone.iteration import build_iteration_pipeline

splits = temporal_split(load_cohort())
train, val = splits["train"], splits["validation"]
pipe = build_iteration_pipeline(["sodium_distance", "older_lives_alone"])
pipe.fit(train[FEATURES], train[TARGET])
probability = pipe.predict_proba(val[FEATURES])[:, 1]
```

## Outputs

- run_output.txt: today's console summary
- outputs/day71_iteration.json: Day 71 summary results
- outputs/day71_comparison.csv: validation metrics for all six models
- outputs/day71_calibration.csv and day71_capacity.csv: calibration and review-capacity tables
- outputs/day71_bootstrap.csv and day71_importance.csv: uncertainty and permutation importance
- outputs/day71_validation_predictions.csv: simulated validation predictions
- outputs/day71_top_k.sql: the local SQLite query
- pytest_output.txt: saved test results

Rerunning an earlier day's pipeline overwrites run_output.txt. If you do so, run run_day71_pipeline.py afterwards.

## Commit steps

From the parent folder of ds-genai-90-days:

```bash
cd ds-genai-90-days
git pull
git status --short
git add days/day71
git -c user.name="Todor Papazov" -c user.email="127812618+TodorPapazov@users.noreply.github.com" commit -m "Add Day 71 exercise: capstone feature engineering and model iteration"
git push
```

If your personal copy is in a top-level folder named day71, use git add day71 instead.
If you are already inside the repository, start from its root.
Do not commit .venv or any credentials.
