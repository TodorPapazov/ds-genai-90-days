"""Cached loading shared by the Streamlit pages."""
import streamlit as st

from capstone.assistant import DischargeAssistant
from capstone.data import ContractError, load_cohort
from capstone.model import train_and_evaluate


@st.cache_resource(show_spinner="Validating simulated data and training the baseline...")
def load_bundle():
    cohort = load_cohort()
    trained = train_and_evaluate(cohort)
    return cohort, trained


def get_bundle():
    try:
        return load_bundle()
    except ContractError as e:
        st.error(f"Data contract failed: {e}")
        st.stop()


def get_assistant(cohort) -> DischargeAssistant:
    # Per-session assistant keeps each browser session's audit history separate.
    if "assistant" not in st.session_state:
        st.session_state["assistant"] = DischargeAssistant(cohort)
    return st.session_state["assistant"]
