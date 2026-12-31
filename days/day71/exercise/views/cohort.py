import matplotlib.pyplot as plt
import streamlit as st

from capstone.data import DEPARTMENTS
from capstone.eda import group_summary, prior_summary
from capstone.ui import get_bundle

cohort, trained = get_bundle()
st.title("Discharge cohort")
st.info("Simulated data only. One row is one simulated patient's discharge.")

selected = st.multiselect("Departments", DEPARTMENTS, default=DEPARTMENTS, key="departments")
view = cohort[cohort["department"].isin(selected)]
if view.empty:
    st.warning("Select at least one department.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Discharges", f"{len(view):,}")
c2.metric("Readmitted within 30 days", f"{int(view['readmitted_30d'].sum()):,}")
c3.metric("Readmission rate", f"{view['readmitted_30d'].mean():.1%}")
c4.metric("Missing sodium", f"{view['sodium'].isna().mean():.1%}")

left, right = st.columns(2)
for col, table, label, title in [
    (left, group_summary(view, "diagnosis"), "diagnosis", "Readmission rate by diagnosis"),
    (right, prior_summary(view), "prior_group", "Readmission rate by prior admissions"),
]:
    with col:
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        ax.bar(table[label].astype(str), table["readmission_rate"] * 100, color="#1f5a96")
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("Readmitted within 30 days (%)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelrotation=20 if label == "diagnosis" else 0)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

st.subheader("Department summary")
st.dataframe(group_summary(view, "department"), hide_index=True)
st.subheader("Encounters")
st.dataframe(view.drop(columns=["note_text", "post_discharge_calls_30d"]).head(100), hide_index=True)
st.caption("Showing up to 100 rows. Notes are available on the Discharge Assistant page.")
