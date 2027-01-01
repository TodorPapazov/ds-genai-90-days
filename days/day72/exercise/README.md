# Day 72 Exercise: Healthcare Capstone Data Quality Checks

Continuation of the Days 69-95 healthcare capstone started on Day 69. This folder is a complete copy
of the Day 71 app with a new Data Quality page. All data is simulated (seed 69).
Time: 60 to 90 minutes.

## New today

- capstone/quality.py: pandas validation rules, missingness, duplicate checks, drift, leakage checks, and a training gate.
- views/quality.py: the sixth Streamlit page, **Data Quality**.
- run_day72_pipeline.py: checks the original cohort and seven simulated problem scenarios.
- tests/test_day72_quality.py: 47 new tests.
- docs/day72_findings.md: reference findings and space for your own notes.

The retained Day 69, Day 70, and Day 71 files support the existing app and regression tests.
The Risk Model and Discharge Assistant pages continue to use the Day 69 baseline.
Existing pages retain their earlier loading and validation behavior.
The existing Snowflake reference files remain optional and were not run.

## Run

From the repository root:

```bash
cd days/day72/exercise
python -m venv .venv
```

Activate the environment with source .venv/bin/activate on macOS or Linux, or .venv\Scripts\activate
in Windows Command Prompt. You can also use an existing Conda environment:
conda create -n day72 python=3.12, then conda activate day72.

```bash
python -m pip install -r requirements.txt
python run_day72_pipeline.py
python -m pytest -v
python -m streamlit run app.py
```

The app opens at http://localhost:8501. Stop it with Ctrl+C.

## Hands-on steps

1. (10 min) Read docs/data_contract.md and the rules in capstone/quality.py. Identify which checks apply to a whole table and which apply to individual rows.
2. (10 min) Run python run_day72_pipeline.py. Confirm that the original cohort passes and compare the eight scenarios.
3. (10 min) Inspect outputs/day72_issues.csv and outputs/day72_quarantine.csv. Compare the duplicate counts with outputs/day72_duplicates.sql.
4. (15 min) Start the app with python -m streamlit run app.py and open Data Quality. Switch between Original cohort, Mixed data errors, and Shifted later period.
5. (15 min) Open the Leakage guard tab and add post_discharge_calls_30d to the proposed inputs. Then open Possible leakage and explain how that error differs.
6. (5 min) Run python -m pytest -v.
7. (15 min) Write your own observations in docs/day72_findings.md, including one error that blocks training and one warning that needs investigation.

## Use the checks yourself

From exercise/, start Python and run:

```python
from capstone.quality import check_quality, fit_checked_baseline, inject_problems, load_raw

cohort = load_raw()
changed = inject_problems(cohort, ["schema", "drift"])
report = check_quality(changed)
print(report.summary())
print(report.checks[report.checks["status"] != "PASS"])

# Fits the Day 69 baseline only if the batch has no blocking errors.
pipe = fit_checked_baseline(cohort)
```

## Outputs

- run_output.txt: today's console summary
- outputs/day72_quality.json: Day 72 summary results
- outputs/day72_checks.csv: table and row check results for every scenario
- outputs/day72_issues.csv: row-level issues for every scenario
- outputs/day72_quarantine.csv: rows to review in the mixed-error scenario
- outputs/day72_drift.csv: drift from training to validation and test periods
- outputs/day72_department_missingness.csv: original sodium missingness by department
- outputs/day72_duplicates.sql: the local SQLite duplicate query
- pytest_output.txt: saved test results

Rerunning an earlier day's pipeline overwrites run_output.txt. If you do so, run run_day72_pipeline.py afterwards.

## Commit steps

From the parent folder of ds-genai-90-days:

```bash
cd ds-genai-90-days
git pull
git status --short
git add days/day72
git -c user.name="Todor Papazov" -c user.email="127812618+TodorPapazov@users.noreply.github.com" commit -m "Add Day 72 exercise: capstone data quality checks"
git push
```

If your personal copy is in a top-level folder named day72, use git add day72 instead.
If you are already inside the repository, start from its root.
Do not commit .venv or any credentials.
