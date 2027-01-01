import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from capstone.data import FEATURES
from capstone.quality import (SCENARIOS, check_quality, feature_bins, leakage_report, load_raw,
                              missing_by_department, period_parts, scenario_frame)


@st.cache_data(show_spinner="Checking simulated discharge data...")
def load_report(scenario):
    frame = scenario_frame(load_raw(), scenario)
    return frame, check_quality(frame)


st.title("Data quality")
st.info("Simulated data only. Each scenario creates an in-memory copy of the discharge cohort. "
        "The saved file and the other app pages are not changed.")

descriptions = {
    "Original cohort": "The unchanged cohort of 2,400 discharges.",
    "Mixed data errors": "Missing values, invalid values, and duplicate records together.",
    "Missing values": "Four ages are removed, and 120 recorded sodium values are removed from the test period.",
    "Invalid values": "Out-of-range numbers, a fractional medication count, mismatched departments, and incomplete follow-up.",
    "Duplicate records": "Four exact copies, two conflicting encounter copies, and one repeated patient.",
    "Changed schema": "The medication count column is removed and an unexpected insurance plan column is added.",
    "Shifted later period": "Test-period ages increase by 15 years, up to 100, and sodium decreases by 3.5 mmol/L.",
    "Possible leakage": "The lives-alone column is replaced with a copy of the readmission outcome.",
}
scenario = st.selectbox("Data scenario", list(SCENARIOS), key="dq_scenario")
st.caption(descriptions[scenario])
frame, report = load_report(scenario)

if report.status == "FAIL":
    st.error("FAIL: this batch is blocked before training. Review the failed checks.")
elif report.status == "WARN":
    st.warning("WARN: the data meets the contract, but a warning needs review. "
               "The teaching gate allows training with warnings.")
else:
    st.success("PASS: this batch meets the data contract and passed the drift and leakage checks.")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Discharges", f"{report.rows:,}")
m2.metric("Rows with errors", str(len(report.quarantined_rows)))
m3.metric("Drift warnings", str(int((report.drift["status"] == "WARN").sum())))
m4.metric("Leakage failures", str(int((report.leakage["status"] == "FAIL").sum())))


def finish(fig, ax):
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


tabs = st.tabs(["Checks and records", "Missing values", "Drift", "Leakage guard"])

with tabs[0]:
    only_problems = st.checkbox("Show only checks that did not pass", value=True, key="dq_only_problems")
    shown = report.checks
    if only_problems:
        shown = shown[shown["status"] != "PASS"]
    if shown.empty:
        st.write("No table or row checks failed.")
    else:
        st.dataframe(shown, hide_index=True)

    st.subheader("Records to review")
    if report.issues.empty:
        st.write("No row-level issues. Table-level and leakage checks are listed separately.")
    else:
        rules = st.multiselect("Filter by rule", sorted(report.issues["rule"].unique()), key="dq_rules")
        issues = report.issues if not rules else report.issues[report.issues["rule"].isin(rules)]
        counts = report.issues.groupby("rule", sort=False).size()
        fig, ax = plt.subplots(figsize=(8, max(2.6, 0.38 * len(counts) + 1)))
        ax.barh(counts.index, counts.values, color="#cb181d")
        ax.invert_yaxis()
        ax.set_xlabel("Issues")
        ax.xaxis.get_major_locator().set_params(integer=True)
        finish(fig, ax)
        st.dataframe(issues, hide_index=True)
        st.caption("Row number 1 is the first data row after the CSV header. "
                   "One row can break several rules. Duplicate checks flag later occurrences; "
                   "the first occurrence may also need review.")
    st.download_button("Download issue report", report.issues.to_csv(index=False),
                       file_name="day72_issues.csv", mime="text/csv", key="dq_download")
    st.download_button("Download all check results", report.checks.to_csv(index=False),
                       file_name="day72_checks.csv", mime="text/csv", key="dq_download_checks")

with tabs[1]:
    st.write("Only sodium is allowed to be missing. Its missing values are imputed with the training median.")
    missing = report.missingness
    if "sodium" in set(missing["column"]):
        sodium = missing.set_index("column").loc["sodium"]
        rates = [sodium[p] * 100 for p in ["train", "validation", "test"]]
        fig, ax = plt.subplots(figsize=(7, 3.2))
        bars = ax.bar(["Training", "Validation", "Test"], rates, color=["#1f5a96", "#1b7877", "#6a51a3"])
        ax.bar_label(bars, fmt="%.1f%%", padding=3)
        ax.set_ylabel("Missing sodium (%)")
        top = max([v for v in rates if not np.isnan(v)] + [10])
        ax.set_ylim(0, top * 1.2)
        finish(fig, ax)
    st.dataframe(missing_by_department(frame).round(4), hide_index=True)
    all_columns = st.checkbox("Show missingness for every column", value=False, key="dq_all_missing")
    if all_columns:
        table = missing
    else:
        table = missing[(missing["missing"] > 0) | missing["allowed_to_be_missing"]]
    st.dataframe(table.round(4), hide_index=True)

with tabs[2]:
    st.write("Drift compares each later period with the training period. "
             "PSI below 0.10 is treated as small, 0.10 to below 0.25 as moderate, "
             "and 0.25 or more as large. A change of more than 5 percentage points in missingness also warns.")
    period = st.selectbox("Compare training with", ["test", "validation"], key="dq_period")
    drift = report.drift[report.drift["period"] == period]
    if drift.empty:
        st.warning("Drift cannot be calculated because a period has no usable data.")
    else:
        fig, ax = plt.subplots(figsize=(8, 3.8))
        colors = ["#d95f02" if x == "WARN" else "#1f5a96" for x in drift["status"]]
        values = drift["psi"].fillna(0).to_numpy()
        ax.barh(drift["feature"], values, color=colors)
        ax.invert_yaxis()
        ax.axvline(0.10, color="#4a5568", linestyle="--", label="Warning at 0.10")
        ax.axvline(0.25, color="#cb181d", linestyle=":", label="Large at 0.25")
        ax.set_xlim(0, max(0.32, float(np.max(values)) * 1.15))
        ax.set_xlabel("Population stability index")
        ax.legend(fontsize=8, frameon=False, loc="lower right")
        finish(fig, ax)

        feature = st.selectbox("Feature distribution", list(drift["feature"]), key="dq_feature")
        parts = period_parts(frame)
        e, a, labels, _ = feature_bins(parts["train"], parts[period], feature)
        fig, ax = plt.subplots(figsize=(8, 3.6))
        x = np.arange(len(labels))
        ax.bar(x - 0.2, e / e.sum() * 100 if e.sum() else e, width=0.4,
               color="#1f5a96", label="Training")
        ax.bar(x + 0.2, a / a.sum() * 100 if a.sum() else a, width=0.4,
               color="#d95f02", label=period.capitalize())
        ax.set_xticks(x, labels, rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("Share of discharges (%)")
        ax.legend(frameon=False)
        finish(fig, ax)
        st.dataframe(drift.round(4), hide_index=True)
    st.caption("Numeric bins are learned from training data. Missing sodium has its own bin. "
               "Invalid present values are reported as errors and excluded from drift counts. "
               "Drift is a signal to investigate; it does not measure model performance.")

with tabs[3]:
    st.write("The prediction is made at discharge. Choose model inputs to test the leakage guard.")
    extra_options = ["post_discharge_calls_30d", "readmitted_30d", "patient_id",
                     "encounter_id", "note_text"]
    selected = st.multiselect("Proposed model inputs", [*FEATURES, *extra_options],
                              default=list(FEATURES), key="dq_features")
    # Restore the approved order because selection order in the widget should not matter here.
    proposed = [c for c in [*FEATURES, *extra_options] if c in selected]
    if proposed == list(FEATURES):
        leaks = report.leakage
    else:
        leaks = leakage_report(frame, features=proposed)
    if (leaks["status"] == "FAIL").any():
        st.error("Leakage guard failed for this selection.")
    else:
        st.success("Leakage guard passed for this selection.")
    st.dataframe(leaks, hide_index=True)
    st.dataframe(report.periods, hide_index=True)
    st.caption("This selection only tests the guard on this page. "
               "The copy check detects exact copies in training data; it cannot detect every indirect leak.")
