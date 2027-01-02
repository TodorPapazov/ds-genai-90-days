import pandas as pd
import streamlit as st

from capstone.data import CONDITIONS
from capstone.model import classification_metrics, score
from capstone.ui import get_bundle

cohort, trained = get_bundle()
m = trained.report["test_model"]
d = trained.report["test_dummy"]
st.title("30-day readmission risk model")
st.info("Baseline logistic regression evaluated on later, held-out simulated discharges. Educational use only.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("ROC AUC", f"{m['roc_auc']:.3f}", help=f"Dummy baseline: {d['roc_auc']:.3f}")
c2.metric("Average precision", f"{m['average_precision']:.3f}", help=f"Dummy baseline: {d['average_precision']:.3f}")
c3.metric("Brier score (lower is better)", f"{m['brier']:.3f}", help=f"Dummy baseline: {d['brier']:.3f}")
c4.metric("Validated threshold", f"{trained.threshold:.2f}")

st.subheader("Model versus baseline")
comparison = pd.DataFrame([
    {"model": "Logistic regression", **{k: m[k] for k in ["roc_auc", "average_precision", "brier", "accuracy"]}},
    {"model": "Dummy baseline", **{k: d[k] for k in ["roc_auc", "average_precision", "brier", "accuracy"]}},
])
st.dataframe(comparison, hide_index=True)

st.subheader("Explore the review threshold")
threshold = st.slider("Flag for human review when risk is at least", min_value=0.05, max_value=0.80,
                      value=float(trained.threshold), step=0.01, key="threshold")
test = trained.splits["test"]
p = score(trained, test)
t = classification_metrics(test["readmitted_30d"], p, threshold)
a, b, c = st.columns(3)
a.metric("Precision", f"{t['precision']:.1%}")
b.metric("Recall", f"{t['recall']:.1%}")
c.metric("Test encounters flagged", f"{t['flagged']} / {len(test)}")
cm = pd.DataFrame([[t["tn"], t["fp"]], [t["fn"], t["tp"]]],
                  index=["Actual: not readmitted", "Actual: readmitted"],
                  columns=["Predicted: not flagged", "Predicted: flagged"])
st.dataframe(cm)
st.caption("The default threshold was chosen on the validation set. Moving this slider is for exploration only "
           "and does not change the saved model. The test set must not be used to tune the final threshold.")

st.subheader("Review list: held-out test encounters")
review = test[["encounter_id", "discharge_date", "department", "diagnosis"]].copy()
review["risk"] = p.round(4)
review = review[review["risk"] >= threshold].sort_values("risk", ascending=False)
st.dataframe(review.head(20), hide_index=True)

st.subheader("What-if estimate")
with st.form("what_if"):
    x1, x2, x3 = st.columns(3)
    diagnosis = x1.selectbox("Diagnosis", list(CONDITIONS), key="wi_diagnosis")
    age = x1.number_input("Age", 18, 100, 65)
    los = x1.number_input("Length of stay (days)", 1, 30, 4)
    prior = x2.number_input("Prior admissions (12 months)", 0, 20, 1)
    comorb = x2.number_input("Comorbidities", 0, 20, 2)
    meds = x2.number_input("Discharge medications", 0, 40, 6)
    sodium = x3.number_input("Sodium (mmol/L)", 115.0, 160.0, 139.0)
    missing = x3.checkbox("Sodium not recorded")
    alone = x3.checkbox("Lives alone")
    submitted = st.form_submit_button("Estimate risk")
if submitted:
    row = pd.DataFrame([{
        "diagnosis": diagnosis, "age": age, "length_of_stay": los, "prior_admissions_12m": prior,
        "comorbidity_count": comorb, "medication_count": meds,
        "sodium": float("nan") if missing else sodium, "lives_alone": int(alone),
    }])
    risk = float(score(trained, row)[0])
    st.metric("Estimated 30-day readmission risk", f"{risk:.1%}")
    st.write("Suggested action: human follow-up review." if risk >= trained.threshold
             else "Suggested action: standard discharge follow-up.")

with st.expander("Test results by age group"):
    st.dataframe(pd.DataFrame(trained.report["age_groups"]), hide_index=True)
    st.caption("Small groups give unstable estimates. This is a first check, not a fairness certification.")
