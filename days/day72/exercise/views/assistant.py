import pandas as pd
import streamlit as st

from capstone.assistant import DEMO_USERS
from capstone.model import score
from capstone.ui import get_assistant, get_bundle

cohort, trained = get_bundle()
assistant = get_assistant(cohort)
st.title("Discharge assistant")
st.warning("Skeleton: answers quote retrieved simulated notes and guidelines. No live language model is called. "
           "The demo user selector is not authentication.")

user_name = st.selectbox("Demo user", list(DEMO_USERS), key="demo_user")
user = DEMO_USERS[user_name]
options = trained.splits["test"]["encounter_id"].tolist()
in_dept = trained.splits["test"]
default_rows = in_dept[in_dept["department"] == user["department"]]
default_id = (default_rows if not default_rows.empty else in_dept).iloc[0]["encounter_id"]

with st.form("ask"):
    encounter = st.selectbox("Test encounter", options, index=options.index(default_id),
                             key=f"encounter_{user_name}")
    question = st.text_input("Question", value="What are the discharge medications?", key="question")
    asked = st.form_submit_button("Ask")

if asked:
    result = assistant.ask(encounter, question, user)
    if result["status"] == "answered":
        st.success(result["answer"])
        for s in result["sources"]:
            st.caption(f"Source {s['doc_id']} ({s['kind']}), BM25 score {s['score']:.3f}")
        row = cohort[cohort["encounter_id"] == encounter]
        risk = float(score(trained, row)[0])
        st.metric("Model estimate for this encounter", f"{risk:.1%}")
        st.caption("The risk estimate comes from the separate prediction model and needs human review.")
    elif result["status"] == "abstained":
        st.info(result["answer"])
    else:
        st.error(result["answer"])
    st.caption(f"Status: {result['status']} | Request: {result['request_id']}")

with st.expander("Audit trail for this session"):
    entries = assistant.audit.entries
    if entries:
        st.dataframe(pd.DataFrame(entries).drop(columns=["hash", "prev_hash"]), hide_index=True)
        st.caption("Audit chain verified." if assistant.audit.verify() else "Audit chain verification failed.")
    else:
        st.write("No questions asked yet.")
