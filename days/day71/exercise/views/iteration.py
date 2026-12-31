import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

from capstone.data import ContractError, TARGET, load_cohort
from capstone.iteration import (BASELINE, EXPERIMENTS, capacity_count, capacity_table,
                                iteration_from_cohort, review_list)


@st.cache_resource(show_spinner="Training feature pipelines and comparing validation results...")
def load_iteration():
    return iteration_from_cohort(load_cohort())


st.title("Model iteration")
st.info("Simulated data only. Models are fitted on training discharges and compared on validation "
        "discharges. This page does not use test outcomes.")
try:
    result = load_iteration()
except ContractError as e:
    st.error(f"Data contract failed: {e}")
    st.stop()

names = list(EXPERIMENTS)
c1, c2 = st.columns(2)
selected = c1.selectbox("Compare this model with the baseline", names[1:],
                        index=names[1:].index("Both features"), key="it_model")
capacity_pct = c2.slider("Review capacity (% of validation discharges)", min_value=5, max_value=30,
                         value=30, step=5, key="it_capacity")
capacity = capacity_pct / 100
validation = result.validation
y = validation[TARGET].to_numpy(dtype=int)
k = capacity_count(len(validation), capacity)
capacity_results = capacity_table(validation, result.predictions, capacity).set_index("model")
overall = result.comparison.set_index("model")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Validation discharges", f"{len(validation):,}")
m2.metric("Discharges to review", str(k))
chosen = capacity_results.loc[selected]
base = capacity_results.loc[BASELINE]
m3.metric("Selected model top-k precision", f"{chosen['precision']:.1%}",
          delta=f"{(chosen['precision'] - base['precision']) * 100:+.1f} pp vs baseline",
          delta_color="off")
m4.metric("Baseline top-k precision", f"{base['precision']:.1%}")

if result.recommended == BASELINE:
    st.warning("Recommendation: keep the Day 69 baseline. No candidate met the fixed improvement rule "
               "on validation data.")
else:
    st.success(f"Recommendation: consider {result.recommended} for further review. "
               "The existing scoring pages still use the Day 69 baseline.")
st.caption("A replacement should improve average precision with a paired bootstrap interval above zero, "
           "have a Brier score no worse than the baseline, and not reduce top-k precision at 30% capacity. "
           "The capacity slider changes the review displays only. It does not retrain models or change "
           "this recommendation.")

colors = {BASELINE: "#1f5a96", selected: "#d95f02"}


def finish(fig, ax):
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


tabs = st.tabs(["Compare models", "Calibration", "Review capacity", "Features and uncertainty"])

with tabs[0]:
    st.write(f"**{selected}:** {EXPERIMENTS[selected]['description']}.")
    table = result.comparison[["model", "roc_auc", "average_precision", "pr_auc_trapezoid",
                               "brier", "ece", "mean_predicted"]].copy()
    table["k"] = k
    table["top_k_precision"] = table["model"].map(capacity_results["precision"])
    table["top_k_recall"] = table["model"].map(capacity_results["recall"])
    shown = table.rename(columns={
        "model": "Model", "roc_auc": "AUROC", "average_precision": "Average precision",
        "pr_auc_trapezoid": "PR AUC (trapezoid)", "brier": "Brier", "ece": "ECE",
        "mean_predicted": "Mean predicted", "k": "Reviewed",
        "top_k_precision": "Top-k precision", "top_k_recall": "Top-k recall"})
    st.dataframe(shown.round(4), hide_index=True)
    st.caption("Lower Brier and ECE are better. Higher AUROC, average precision, and top-k precision "
               "are better. Average precision is the main precision-recall summary in this lesson.")
    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(5, 3.6))
        for name, color in colors.items():
            fpr, tpr, _ = roc_curve(y, result.predictions[name])
            ax.plot(fpr, tpr, color=color, label=f"{name} ({overall.loc[name, 'roc_auc']:.3f})")
        ax.plot([0, 1], [0, 1], "--", color="gray", label="Random")
        ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Validation ROC curve")
        ax.legend(frameon=False, fontsize=8)
        finish(fig, ax)
    with right:
        fig, ax = plt.subplots(figsize=(5, 3.6))
        for name, color in colors.items():
            precision, recall, _ = precision_recall_curve(y, result.predictions[name])
            ax.step(recall, precision, where="post", color=color,
                    label=f"{name} ({overall.loc[name, 'average_precision']:.3f})")
        ax.axhline(y.mean(), ls="--", color="gray", label="Validation readmission rate")
        ax.set(xlabel="Recall", ylabel="Precision", title="Validation precision-recall curve",
               ylim=(0, 1.02))
        ax.legend(frameon=False, fontsize=8)
        finish(fig, ax)
    st.download_button("Download comparison (CSV)", table.to_csv(index=False).encode("utf-8"),
                       file_name="day71_model_comparison.csv", mime="text/csv", key="it_download")

with tabs[1]:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    limit = 0.5
    for name, color in colors.items():
        cal = result.calibration[result.calibration["model"] == name]
        limit = max(limit, float(cal["ci_high"].max()) + 0.03, float(cal["mean_predicted"].max()) + .03)
        ax.errorbar(cal["mean_predicted"], cal["observed"],
                    yerr=[(cal["observed"] - cal["ci_low"]).clip(lower=0),
                          (cal["ci_high"] - cal["observed"]).clip(lower=0)],
                    marker="o", capsize=3, color=color, label=name)
    ax.plot([0, limit], [0, limit], "--", color="gray", label="Perfect calibration")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed readmission rate",
           xlim=(0, limit), ylim=(0, limit), title="Calibration in five validation groups")
    ax.legend(frameon=False, fontsize=8)
    finish(fig, ax)
    st.caption(f"Mean predicted probabilities are {overall.loc[BASELINE, 'mean_predicted']:.1%} for the "
               f"baseline and {overall.loc[selected, 'mean_predicted']:.1%} for {selected}. "
               f"The observed validation rate is {y.mean():.1%}. Error bars are 95% Wilson intervals. "
               "Expected calibration error (ECE) is the weighted average gap across the five groups.")
    st.dataframe(result.calibration[result.calibration["model"].isin([BASELINE, selected])].round(4),
                 hide_index=True)

with tabs[2]:
    st.write(f"At {capacity_pct}% capacity, the team can review **{k} of {len(validation)}** validation "
             "discharges. Each model supplies its own highest-ranked discharges.")
    cols = ["k", "readmitted_in_top_k", "precision", "recall", "lift",
            "precision_ci_low", "precision_ci_high"]
    st.dataframe(capacity_results[cols].reset_index().round(4), hide_index=True)
    rows = []
    for pct in range(5, 31, 5):
        t = capacity_table(validation, {n: result.predictions[n] for n in [BASELINE, selected]}, pct / 100)
        t["percent"] = pct
        rows.append(t)
    curve = pd.concat(rows)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for name, color in colors.items():
        t = curve[curve["model"] == name]
        ax.plot(t["percent"], t["precision"] * 100, marker="o", color=color, label=name)
    ax.axhline(y.mean() * 100, ls="--", color="gray", label="Expected random selection")
    ax.set(xlabel="Review capacity (%)", ylabel="Precision in reviewed discharges (%)", ylim=(0, 100),
           title="Precision at different follow-up capacities")
    ax.legend(frameon=False, fontsize=8)
    finish(fig, ax)

    a = review_list(validation, result.predictions[BASELINE], capacity)
    b = review_list(validation, result.predictions[selected], capacity)
    overlap = len(set(a["encounter_id"]) & set(b["encounter_id"]))
    st.write(f"**{overlap} of {k}** reviewed discharges appear on both lists.")
    st.subheader(f"Retrospective review list: {selected}")
    show_all = st.checkbox("Show every reviewed discharge", value=False, key="it_show_all")
    st.dataframe((b if show_all else b.head(15)).round(4), hide_index=True)
    st.caption("These are historical validation discharges, so the recorded outcome is shown for learning. "
               "In use, the outcome would not be known at discharge. This list is a suggestion for human "
               "review. Every patient still receives standard discharge follow-up.")

with tabs[3]:
    st.subheader("Permutation importance: Both features")
    imp = result.importance.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(imp["feature"], imp["mean_drop"], xerr=imp["std_drop"], color="#1b7877", capsize=3)
    ax.axvline(0, color="#2d3748", lw=.8)
    ax.set_xlabel("Drop in validation average precision")
    finish(fig, ax)
    st.caption("Each original input is shuffled 10 times, and derived features are recalculated from it. "
               "Bars show the average drop; error bars show variation across shuffles, not confidence "
               "intervals. Correlated inputs can share importance. Importance does not show cause.")
    st.subheader("Paired bootstrap difference from the baseline")
    all_models = st.checkbox("Show uncertainty for every candidate", value=False, key="it_all_boot")
    boot = result.bootstrap if all_models else result.bootstrap[result.bootstrap["model"] == selected]
    st.dataframe(boot.round(4), hide_index=True)
    st.caption(f"{int(result.bootstrap['samples'].min())} paired resamples at the default 30% capacity. "
               "An interval containing zero means the difference is uncertain. Models are not retrained "
               "during this bootstrap.")
    st.subheader("Training and validation: check for overfitting")
    st.dataframe(result.comparison[["model", "added_features", "train_roc_auc", "roc_auc",
                                    "train_average_precision", "average_precision"]].round(4),
                 hide_index=True)
    st.caption(f"The feature pipeline learned a sodium median of "
               f"{result.pipelines[selected].named_steps['features'].sodium_median_:.1f} mmol/L "
               "from training discharges. The same steps are used for fitting and prediction.")
