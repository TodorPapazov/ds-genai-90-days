import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest


def start():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    return at


def go(page):
    at = start()
    at.switch_page(page).run()
    assert not at.exception
    return at


def test_cohort_page_and_filter():
    at = start()
    assert at.title[0].value == "Discharge cohort"
    assert at.metric[0].value == "2,400"
    at.multiselect(key="departments").set_value(["Oncology"]).run()
    assert not at.exception
    assert at.metric[0].value == "391"
    at.multiselect(key="departments").set_value([]).run()
    assert not at.exception
    assert len(at.warning) == 1


def test_risk_page_threshold_and_what_if():
    at = go("views/risk.py")
    assert at.title[0].value == "30-day readmission risk model"
    at.slider(key="threshold").set_value(0.10).run()
    low = int(at.metric[6].value.split("/")[0])
    at.slider(key="threshold").set_value(0.50).run()
    high = int(at.metric[6].value.split("/")[0])
    assert low > high
    at.button[0].click().run()
    assert not at.exception
    assert any(m.label == "Estimated 30-day readmission risk" for m in at.metric)


def ask(at, question):
    at.text_input(key="question").set_value(question)
    at.button[0].click().run()
    assert not at.exception


def test_assistant_page_answer_abstention_and_denial():
    at = go("views/assistant.py")
    ask(at, "What are the discharge medications?")
    assert len(at.success) == 1
    assert "[NOTE-SIM-ENC-" in at.success[0].value
    ask(at, "What is the patient's insurance provider?")
    assert len(at.info) == 1
    at.selectbox(key="demo_user").set_value("Billing analyst").run()
    ask(at, "What are the discharge medications?")
    assert len(at.error) == 1
    assert "cannot read" in at.error[0].value


def test_assistant_page_cross_department():
    at = go("views/assistant.py")
    import pandas as pd
    df = pd.read_csv(ROOT / "data" / "simulated_discharges.csv")
    box = at.selectbox(key="encounter_Cardiology care coordinator")
    options = list(box.options)
    # AppTest may expose formatted options; values are identical to labels here.
    onc = [x for x in df[df["diagnosis"] == "Oncology"]["encounter_id"] if x in options][0]
    box.set_value(onc)
    ask(at, "What are the discharge medications?")
    assert len(at.error) == 1
    assert "outside" in at.error[0].value
