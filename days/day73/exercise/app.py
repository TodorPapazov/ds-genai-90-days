"""Day 73 capstone: multi-page Streamlit app with probability calibration. Run: streamlit run app.py"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

st.set_page_config(page_title="Discharge Care Capstone", layout="wide")

pages = [
    st.Page("views/cohort.py", title="Cohort EDA", url_path="cohort", default=True),
    st.Page("views/patterns.py", title="Training Patterns", url_path="patterns"),
    st.Page("views/iteration.py", title="Model Iteration", url_path="iteration"),
    st.Page("views/quality.py", title="Data Quality", url_path="quality"),
    st.Page("views/calibration.py", title="Calibration", url_path="calibration"),
    st.Page("views/risk.py", title="Risk Model", url_path="risk"),
    st.Page("views/assistant.py", title="Discharge Assistant", url_path="assistant"),
]
navigation = st.navigation(pages)
st.sidebar.caption("Day 73 capstone. Simulated data only. Educational use, not medical advice.")
navigation.run()
