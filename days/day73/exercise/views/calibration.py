import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from capstone.calibration import (COLUMNS, DUMMY, ISOTONIC, METHODS, RAW, SIGMOID, SUBGROUPS,
                                  net_benefit, probability_metrics, reliability, run_calibration, subgroup_table)
from capstone.data import ContractError, TARGET, load_cohort
from capstone.model import REVIEW_CAPACITY, classification_metrics

COLORS = {RAW: "#1f5a96", SIGMOID: "#d95f02", ISOTONIC: "#238b45", DUMMY: "#718096"}
PERIODS = {"Test (later period)": "test", "Selection (later validation)": "selection",
           "Calibration (used to fit calibrators)": "calibration"}


@st.cache_resource(show_spinner="Fitting calibration models on simulated data...")
def load_result():
    return run_calibration(load_cohort())


st.title("Probability calibration")
st.info("Simulated data only. Educational use, not medical advice.")
try:
    r = load_result()
except (ContractError, ValueError) as e:
    st.error(f"Calibration could not run: {e}")
    st.stop()

m = r.model
st.write("The Day 69 baseline learns from training data. Calibrators learn from the earlier half of "
         "validation. The later half of validation chooses the method and thresholds. "
         "The test period is used only to report results here.")
st.dataframe(r.split_info, hide_index=True)
st.success(f"Selected before testing: {m.selected}, with a locked threshold of {m.thresholds[m.selected]:.2f}.")
st.caption("The existing Risk Model and Discharge Assistant pages continue to use the Day 69 baseline.")

period_label = st.selectbox("Evaluation period", list(PERIODS), key="cal_period")
period = PERIODS[period_label]
if period == "calibration":
    st.warning("Both calibrators were fitted on this period. Its calibration results are optimistic.")
d = r.scored[period]
y = d[TARGET].to_numpy(dtype=int)
bins = st.radio("Equal-sized probability bins", [5, 10], horizontal=True, key="cal_bins")

shown = [probability_metrics(y, d[COLUMNS[name]], m.reference, bins=bins) for name in [*METHODS, DUMMY]]
table = pd.DataFrame(shown)
table.insert(0, "model", [*METHODS, DUMMY])


def finish(fig, ax):
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


tabs = st.tabs(["Reliability and metrics", "Calibration mapping", "Patient subgroups", "Decision threshold"])

with tabs[0]:
    c1, c2, c3, c4 = st.columns(4)
    sel = table.set_index("model").loc[m.selected]
    c1.metric("Observed readmission rate", f"{y.mean():.1%}")
    c2.metric("Selected mean prediction", f"{sel['mean_predicted']:.1%}")
    c3.metric("Selected Brier score", f"{sel['brier']:.4f}")
    c4.metric("Selected ECE", f"{sel['ece']:.4f}")

    fig, ax = plt.subplots(figsize=(8, 4.6))
    limit = 0.1
    for name in METHODS:
        curve = reliability(y, d[COLUMNS[name]], bins=bins)
        ax.plot(curve["mean_predicted"], curve["observed"], marker="o", color=COLORS[name], label=name)
        limit = max(limit, float(curve["mean_predicted"].max()), float(curve["observed"].max()))
    if st.checkbox("Show 95% interval for the selected method", value=False, key="cal_intervals"):
        curve = reliability(y, d["p_selected"], bins=bins)
        ax.vlines(curve["mean_predicted"], curve["ci_low"], curve["ci_high"], color=COLORS[m.selected],
                  alpha=0.4, lw=2)
        limit = max(limit, float(curve["ci_high"].max()))
    limit = min(1.0, np.ceil((limit + 0.05) * 10) / 10)
    ax.plot([0, limit], [0, limit], "--", color="#4a5568", label="Perfect calibration")
    ax.set(xlim=(0, limit), ylim=(0, limit), xlabel="Mean predicted probability",
           ylabel="Observed readmission rate")
    ax.legend()
    finish(fig, ax)
    st.caption("Points below the diagonal mean the predictions are too high; points above it mean they are too low.")

    fig, ax = plt.subplots(figsize=(8, 2.8))
    edges = np.linspace(0, 1, 26)
    for name in METHODS:
        ax.hist(d[COLUMNS[name]], bins=edges, histtype="step", lw=1.8, color=COLORS[name], label=name)
    ax.set(xlabel="Predicted probability", ylabel="Discharges",
           xlim=(0, min(1, max(0.5, float(d[[COLUMNS[n] for n in METHODS]].to_numpy().max()) + 0.05))))
    ax.legend()
    finish(fig, ax)

    cols = ["model", "mean_predicted", "observed_rate", "gap", "brier", "brier_skill", "ece",
            "log_loss", "roc_auc", "expected_readmissions"]
    st.dataframe(table[cols].round(4), hide_index=True)
    st.caption("Gap = mean predicted probability minus observed rate. A positive gap means overprediction. "
               "Lower Brier score, ECE, and log loss are better. ECE depends on the bins. "
               "Brier skill compares with a constant prediction equal to the training rate. "
               "Changing the bins only changes this display.")
    st.write(f"Observed readmissions: **{int(y.sum())}**. "
             f"Sum of selected probabilities: **{sel['expected_readmissions']:.1f}**.")
    st.subheader("Uncertainty of the test Brier difference")
    st.dataframe(r.bootstrap.round(4), hide_index=True)
    st.caption("Paired bootstrap: calibrated minus uncalibrated Brier score on the test period, "
               "with fitted models held fixed. Negative values favor calibration.")

with tabs[1]:
    st.write("Each calibrator transforms the baseline probability. The sigmoid mapping is smooth. "
             "Isotonic regression creates steps, so several discharges can receive the same probability.")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    q = r.mapping
    ax.plot(q["p_uncalibrated"], q["p_uncalibrated"], "--", color=COLORS[RAW], label=RAW)
    ax.plot(q["p_uncalibrated"], q["p_sigmoid"], color=COLORS[SIGMOID], label=SIGMOID)
    ax.step(q["p_uncalibrated"], q["p_isotonic"], where="post", color=COLORS[ISOTONIC], label=ISOTONIC)
    ax.set(xlabel="Uncalibrated probability", ylabel="Transformed probability")
    ax.legend()
    finish(fig, ax)
    count = pd.DataFrame({"model": METHODS,
                          "distinct_probabilities": [int(d[COLUMNS[n]].nunique()) for n in METHODS]})
    st.dataframe(count, hide_index=True)
    encounter = st.selectbox("Simulated discharge", d["encounter_id"].tolist(), key="cal_encounter")
    row = d[d["encounter_id"] == encounter].iloc[0]
    individual = pd.DataFrame({
        "model": METHODS,
        "probability": [float(row[COLUMNS[n]]) for n in METHODS],
        "locked_threshold": [float(m.thresholds[n]) for n in METHODS],
        "extra_review": ["Yes" if row[COLUMNS[n]] >= m.thresholds[n] else "No" for n in METHODS],
    })
    st.dataframe(individual.round(4), hide_index=True)
    st.caption("Every discharge still receives standard follow-up. These flags concern extra review only.")

with tabs[2]:
    group_label = st.selectbox("Group patients by", list(SUBGROUPS), key="cal_group")
    by = SUBGROUPS[group_label]
    sub = subgroup_table(d, m, by)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    base = sub[sub["model"] == m.selected].reset_index(drop=True)
    x = np.arange(len(base))
    ax.errorbar(base["observed_rate"], x,
                xerr=[np.maximum(0, base["observed_rate"] - base["ci_low"]),
                      np.maximum(0, base["ci_high"] - base["observed_rate"])],
                fmt="D", color="#2d3748", capsize=3, label="Observed rate with 95% interval")
    for name, offset in [(RAW, -0.18), (SIGMOID, 0), (ISOTONIC, 0.18)]:
        g = sub[sub["model"] == name].set_index("group").loc[base["group"]]
        ax.scatter(g["mean_predicted"], x + offset, color=COLORS[name], label=name, zorder=3)
    ax.set_yticks(x, [f"{g} (n={n})" for g, n in zip(base["group"], base["n"])])
    ax.invert_yaxis()
    ax.set_xlabel("Probability or observed rate")
    ax.set_xlim(left=0)
    ax.legend(fontsize=8)
    finish(fig, ax)
    cols = ["group", "model", "n", "readmitted", "mean_predicted", "observed_rate", "gap",
            "ci_low", "ci_high", "brier", "flagged", "recall", "small_group"]
    st.dataframe(sub[cols].round(4), hide_index=True)
    st.caption("A group is marked small when it has fewer than 50 discharges or fewer than 10 readmissions. "
               "This is a teaching rule. One global calibrator is applied to every group. "
               "These descriptive comparisons do not prove fairness or discrimination.")

with tabs[3]:
    method = st.selectbox("Probability version", METHODS, index=METHODS.index(m.selected), key="cal_method")
    locked = float(m.thresholds[method])
    threshold = st.slider("Exploratory threshold", min_value=0.02, max_value=0.90, value=0.20,
                          step=0.01, key="cal_threshold")
    p = d[COLUMNS[method]].to_numpy(dtype=float)
    rows = []
    for label, t in [("Locked threshold", locked), ("Exploratory threshold", float(threshold))]:
        c = classification_metrics(y, p, t)
        rows.append({"decision rule": label, **c, "flagged_rate": c["flagged"] / len(y)})
    st.dataframe(pd.DataFrame(rows).round(4), hide_index=True)
    exploratory = rows[1]
    if exploratory["flagged_rate"] > REVIEW_CAPACITY:
        st.warning(f"This threshold flags {exploratory['flagged_rate']:.1%} of discharges, "
                   f"above the assumed review capacity of {REVIEW_CAPACITY:.0%}.")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    grid = np.round(np.arange(0.02, 0.61, 0.01), 2)
    ax.plot(grid, [(p >= t).mean() for t in grid], color=COLORS[method], label="Share flagged")
    if y.sum():
        ax.plot(grid, [((p >= t) & (y == 1)).sum() / y.sum() for t in grid],
                color="#6a51a3", label="Recall")
    ax.axhline(REVIEW_CAPACITY, color="#4a5568", ls="--", label="Review capacity (30%)")
    ax.axvline(locked, color="#238b45", ls=":", label=f"Locked threshold {locked:.2f}")
    ax.set(xlabel="Decision threshold", ylabel="Share", ylim=(0, 1.03))
    ax.legend(fontsize=8)
    finish(fig, ax)
    st.caption("Locked thresholds were chosen on the selection period to maximize recall while flagging "
               "at most 30% there. The later test workload can differ. Moving the slider does not change "
               "the locked threshold.")

    st.subheader("Net benefit")
    nb = net_benefit(y, p, float(threshold))
    n1, n2, n3 = st.columns(3)
    n1.metric("Use threshold to review", f"{nb['model_net_benefit']:.4f}")
    n2.metric("Review everyone", f"{nb['review_all_net_benefit']:.4f}")
    n3.metric("Review no one additionally", "0.0000")
    st.caption("Net benefit = true positives / n - false positives / n * t / (1 - t). "
               "Here t represents how willing the care team is to trade extra reviews for finding a readmission. "
               "The weights are illustrative.")

st.download_button("Download displayed predictions", d.to_csv(index=False),
                   file_name=f"day73_{period}_predictions.csv", mime="text/csv", key="cal_download")
