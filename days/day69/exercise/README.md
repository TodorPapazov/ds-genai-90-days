# Day 69 Exercise: Healthcare Capstone Kickoff with Streamlit

Start of the Days 69-95 healthcare capstone. The project estimates 30-day readmission risk and helps
a care coordinator read discharge notes. All data is simulated (seed 69). Time: 60 to 90 minutes.

## Repository layout

```text
days/day69/exercise/
  README.md                       this file
  docs/
    project_charter.md            problem, users, requirements, risks, roadmap
    data_contract.md              columns, allowed values, splits, and leakage rules
  capstone/
    data.py                       simulated data generator and contract validation
    eda.py                        cohort summaries
    model.py                      temporal split, logistic regression, metrics, scoring
    assistant.py                  guarded extractive retrieval stub
    ui.py                         shared Streamlit caching and session state
    day68/                        unchanged copies of Day 68 retrieval.py, guards.py,
                                  tracing.py, and guidelines.csv, plus MANIFEST.json
  app.py                          Streamlit entry point and page navigation
  views/
    cohort.py                     page 1: Cohort EDA
    risk.py                       page 2: Risk Model
    assistant.py                  page 3: Discharge Assistant
  data/simulated_discharges.csv   generated simulated input
  outputs/                        metrics and recorded result tables
  tests/
    test_day69_capstone.py        data, model, and assistant tests
    test_day69_app.py             Streamlit AppTest page tests
  run_day69_pipeline.py           runs the full pipeline and writes outputs
  run_output.txt                  saved pipeline run
  pytest_output.txt               saved test run
  requirements.txt
  snowflake_capstone_reference.md reference only; not run
```

The capstone keeps its logic in capstone/ so it can be tested without opening the app.
Later days can extend this layout. The Day 68 copies make this folder runnable on its own.

## Run

From the repository root:

```bash
cd days/day69/exercise
python -m venv .venv
```

Activate the environment with source .venv/bin/activate on macOS or Linux, or .venv\Scripts\activate
in Windows Command Prompt. Then:

```bash
python -m pip install -r requirements.txt
python run_day69_pipeline.py
python -m pytest -v
python -m streamlit run app.py
```

The app opens at http://localhost:8501. Stop it with Ctrl+C.

## Hands-on steps

1. (10 min) Read docs/project_charter.md and decide whether the users, scope, and requirements match what you want to show in your portfolio.
2. (10 min) Read docs/data_contract.md and capstone/data.py. Note which columns are allowed model features.
3. (10 min) Run the pipeline and compare your results with the lesson.
4. (15 min) Read capstone/model.py: temporal split, training-only preprocessing, threshold selection, and leakage demonstration.
5. (15 min) Start the app. Filter the cohort, move the risk threshold slider, submit a what-if estimate, and ask the assistant several questions.
6. (10 min) Read capstone/assistant.py and see how it reuses Day 68 components.
7. (5 min) Run the tests.
8. (10 min) Add one requirement or assumption of your own to the charter and write down one open question for Day 70.

Optional experiment: temporarily change an age in a copy of the data to 5 and pass it to validate_cohort
to see the contract reject it. Rerunning the pipeline restores the original simulated dataset.

## Outputs

- run_output.txt: console summary
- outputs/metrics.json: cohort, split, model, calibration, subgroup, and assistant results
- outputs/cohort_by_*.csv: cohort summaries
- outputs/test_predictions.csv and outputs/threshold_metrics.csv: held-out predictions and threshold trade-offs
- outputs/assistant_probes.csv: 12 assistant checks
- pytest_output.txt: saved test results

## Limitations

- The assistant is a stub. It quotes retrieved text and does not call a language model.
- The demo user selector is not authentication. The Cohort EDA and Risk Model pages show the whole
  simulated cohort; departmental access checks currently apply only to the assistant.
- The simulated relationships were created for teaching and are not clinical evidence.
- Snowflake examples were not run. Use them in Snowsight only if you want to explore that option.

## Commit steps

From the repository root (ds-genai-90-days):

```bash
cd ds-genai-90-days
git pull
git status --short
git add days/day69
git -c user.name="Todor Papazov" -c user.email="127812618+TodorPapazov@users.noreply.github.com" commit -m "Add Day 69 exercise: healthcare capstone kickoff with Streamlit"
git push
```

If you already started inside days/day69/exercise, run the commands from the repository root instead
of repeating the cd into ds-genai-90-days. Do not commit .venv or any credentials.
