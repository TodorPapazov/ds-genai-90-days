# Day 70 Exercise: Healthcare Capstone Exploratory Analysis of Patient Groups

Continuation of the Days 69-95 healthcare capstone started on Day 69. This folder is a complete copy
of the Day 69 app with a new Training Patterns page. All data is simulated (seed 69).
Time: 60 to 90 minutes.

## New today

- capstone/deep_eda.py: training group summaries, Wilson intervals, correlations, local SQL, and candidate model comparison.
- views/patterns.py: the fourth Streamlit page, **Training Patterns**.
- run_day70_pipeline.py: runs today's analysis and saves day70 outputs.
- tests/test_day70_eda.py: 18 new tests.
- docs/day70_findings.md: reference findings and space for your own notes.
- snowflake_day70_reference.md: optional Snowflake queries, not run.

The retained Day 69 files, including run_day69_pipeline.py and its outputs, support the existing
app and regression tests. Today's new analysis explores training data and compares candidates on
validation data. The existing Day 69 pages still display their original results.
The Risk Model and Discharge Assistant pages continue to use the Day 69 baseline.

## Run

From the repository root:

```bash
cd days/day70/exercise
python -m venv .venv
```

Activate the environment with source .venv/bin/activate on macOS or Linux, or .venv\Scripts\activate
in Windows Command Prompt. You can also use an existing Conda environment:
conda create -n day70 python=3.12, then conda activate day70.

```bash
python -m pip install -r requirements.txt
python run_day70_pipeline.py
python -m pytest -v
python -m streamlit run app.py
```

The app opens at http://localhost:8501. Stop it with Ctrl+C.

## Hands-on steps

1. (10 min) Read capstone/deep_eda.py and write down which groups you expect to have higher readmission rates.
2. (10 min) Run the pipeline and check that group counts add up to 1,436.
3. (10 min) Compare the SQL and pandas sodium summaries. Explain why missing sodium has its own group.
4. (15 min) Start the app and open Training Patterns. Change departments, inspect a small group, and cross two dimensions.
5. (15 min) Review the validation comparison and its bootstrap intervals.
6. (5 min) Run the tests.
7. (15 min) Add your own observations to docs/day70_findings.md.

Optional experiment: temporarily edit the sodium bins in both add_groups and the SQL query, rerun the
pipeline, and compare the results. The pipeline fails if SQL and pandas disagree.
Restore the original bins and rerun the pipeline before committing.

## Outputs

- run_output.txt: today's console summary
- outputs/day70_eda.json: all Day 70 results
- outputs/day70_*.csv: group, cross-tabulation, monthly, and association tables
- outputs/day70_sodium.sql: the local SQLite query
- pytest_output.txt: saved test results

Rerunning run_day69_pipeline.py also works, but it overwrites run_output.txt with the Day 69 summary.
If you run it, run run_day70_pipeline.py afterwards.

## Commit steps

From the parent folder of ds-genai-90-days:

```bash
cd ds-genai-90-days
git pull
git status --short
git add days/day70
git -c user.name="Todor Papazov" -c user.email="127812618+TodorPapazov@users.noreply.github.com" commit -m "Add Day 70 exercise: capstone exploratory analysis of patient groups"
git push
```

If your personal copy is in a top-level folder named day70, use git add day70 instead.
If you are already inside the repository, start from its root.
Do not commit .venv or any credentials.
