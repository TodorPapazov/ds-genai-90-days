import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from capstone.data import DEPARTMENTS
from capstone.deep_eda import (DIMENSIONS, association_table, SMALL_GROUP, add_groups, compare_candidates,
                               cross_summary, summarize)
from capstone.ui import get_bundle

cohort, trained = get_bundle()


@st.cache_data(show_spinner="Comparing feature candidates on validation data...")
def candidate_comparison():
    _, model = get_bundle()
    return compare_candidates(model.splits["train"], model.splits["validation"])


st.title("Training cohort patterns")
st.info("Simulated data only. This page explores the training split and compares candidate features "
        "on the validation split. It does not analyze test outcomes.")

train = add_groups(trained.splits["train"])
c1, c2 = st.columns(2)
selected = c1.multiselect("Departments", DEPARTMENTS, default=DEPARTMENTS, key="eda_departments")
dimension = c2.selectbox("Compare by", list(DIMENSIONS),
                         index=list(DIMENSIONS).index("sodium_group"),
                         format_func=lambda x: DIMENSIONS[x], key="eda_dimension")
view = train[train["department"].isin(selected)]
if view.empty:
    st.warning("Select at least one department.")
    st.stop()

m1, m2, m3 = st.columns(3)
m1.metric("Training discharges", f"{len(view):,}")
m2.metric("Training readmission rate", f"{view['readmitted_30d'].mean():.1%}")
m3.metric("Missing sodium", f"{view['sodium'].isna().mean():.1%}")

tabs = st.tabs(["Groups", "Two-way comparison", "Time and associations", "Feature candidates"])

with tabs[0]:
    st.subheader(DIMENSIONS[dimension])
    table = summarize(view, [dimension])
    rate = table["readmission_rate"].to_numpy(dtype=float) * 100
    low = table["ci_low"].to_numpy(dtype=float) * 100
    high = table["ci_high"].to_numpy(dtype=float) * 100
    fig, ax = plt.subplots(figsize=(8, 3.8))
    colors = ["#d95f02" if small else "#1f5a96" for small in table["small_group"]]
    ax.bar(table[dimension].astype(str), rate, color=colors)
    ax.errorbar(np.arange(len(table)), rate,
                yerr=[np.maximum(0, rate - low), np.maximum(0, high - rate)],
                fmt="none", ecolor="#2d3748", capsize=4)
    ax.axhline(view["readmitted_30d"].mean() * 100, color="#6a51a3", ls="--",
               label="Selected training discharges")
    ax.set_xticks(np.arange(len(table)),
                  [f"{g}\nn={n}" for g, n in zip(table[dimension], table["discharges"])])
    ax.set_ylabel("Readmitted within 30 days (%)")
    ax.set_ylim(0, min(100, max(20, float(np.nanmax(high)) + 15)))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    shown = table.copy()
    for c in ["readmission_rate", "ci_low", "ci_high"]:
        shown[c] = shown[c].map(lambda v: f"{v:.1%}")
    shown["difference_pp"] = shown["difference_pp"].round(1)
    st.dataframe(shown, hide_index=True)
    st.caption(f"Error bars are 95% Wilson confidence intervals. Orange bars have fewer than {SMALL_GROUP} "
               "discharges. Differences are percentage points relative to the selected training discharges. "
               "These are associations, not evidence of cause.")
    st.download_button("Download this summary (CSV)", table.to_csv(index=False).encode("utf-8"),
                       file_name=f"training_{dimension}.csv", mime="text/csv", key="eda_download")

with tabs[1]:
    options = list(DIMENSIONS)
    a, b = st.columns(2)
    row = a.selectbox("Rows", options, index=options.index("diagnosis"),
                      format_func=lambda x: DIMENSIONS[x], key="eda_rows")
    col_options = [x for x in options if x != row]
    col = b.selectbox("Columns", col_options, index=col_options.index("prior_group") if "prior_group" in col_options else 0,
                      format_func=lambda x: DIMENSIONS[x], key="eda_cols")
    cross = cross_summary(view, row, col)
    rates = cross.pivot(index=row, columns=col, values="readmission_rate")
    counts = cross.pivot(index=row, columns=col, values="discharges")
    if hasattr(view[row], "cat"):
        rates = rates.reindex([str(x) for x in view[row].cat.categories if str(x) in rates.index])
    if hasattr(view[col], "cat"):
        rates = rates[[str(x) for x in view[col].cat.categories if str(x) in rates.columns]]
    counts = counts.reindex(index=rates.index, columns=rates.columns)
    values = rates.to_numpy(dtype=float) * 100
    fig, ax = plt.subplots(figsize=(8.5, max(3.2, 0.62 * len(rates) + 1.2)))
    im = ax.imshow(np.ma.masked_invalid(values), cmap="Blues", vmin=0, vmax=70, aspect="auto")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            n = int(counts.iloc[i, j]) if pd.notna(counts.iloc[i, j]) else 0
            if n == 0:
                text = "no data"
            else:
                star = "*" if n < SMALL_GROUP else ""
                text = f"{values[i, j]:.0f}%{star}\nn={n}"
            dark = n > 0 and values[i, j] > 42
            ax.text(j, i, text, ha="center", va="center", fontsize=8,
                    color="white" if dark else "#1a202c")
    ax.set_xticks(range(len(rates.columns)), rates.columns, rotation=20, ha="right")
    ax.set_yticks(range(len(rates.index)), rates.index)
    ax.set_xlabel(DIMENSIONS[col])
    fig.colorbar(im, ax=ax, label="Readmitted (%)")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption(f"* Fewer than {SMALL_GROUP} discharges. Small groups can show extreme rates by chance.")

with tabs[2]:
    monthly = summarize(view, ["month"])
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(monthly))
    y = monthly["readmission_rate"].to_numpy(dtype=float) * 100
    ax.plot(x, y, marker="o", color="#1b7877", label="Readmission rate")
    ax.fill_between(x, monthly["ci_low"].astype(float) * 100,
                    monthly["ci_high"].astype(float) * 100, color="#1b7877", alpha=.15,
                    label="95% Wilson interval")
    ax.set_xticks(x, [f"{m}\nn={n}" for m, n in zip(monthly["month"], monthly["discharges"])])
    ax.set_ylim(0, max(40, float(monthly["ci_high"].max()) * 100 + 5))
    ax.set_ylabel("Readmitted within 30 days (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption(f"The training period ends on {train['discharge_date'].max()}, so its last month may be partial.")
    monthly = monthly.assign(sodium_missing_rate=monthly["sodium_missing"] / monthly["discharges"])
    st.dataframe(monthly[["month", "discharges", "readmitted", "readmission_rate",
                          "sodium_missing", "sodium_missing_rate"]].round(4), hide_index=True)
    median = trained.report["sodium_train_median"]
    st.subheader("Spearman correlation with readmission")
    st.dataframe(association_table(view, median).round(4), hide_index=True)
    st.caption("Post-discharge calls are shown only to demonstrate leakage. Correlation near zero does not "
               "rule out a curved relationship.")

with tabs[3]:
    st.write("Both the department filter and the comparison selector affect the descriptive tabs only. "
             "The models below always use all training discharges and all validation discharges.")
    result = candidate_comparison()
    rows = [{"model": m["model"], "ROC AUC": m["roc_auc"], "average precision": m["average_precision"],
             "Brier score": m["brier"], "threshold": m["threshold"], "flagged": m["flagged"],
             "precision": m["precision"], "recall": m["recall"]} for m in result["models"]]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.subheader("Difference from the Day 69 baseline")
    st.dataframe(pd.DataFrame(result["differences"]), hide_index=True)
    st.caption(f"Intervals come from {result['bootstrap_samples']} paired bootstrap resamples of validation "
               "discharges. An interval that includes zero means the improvement is uncertain. "
               "The Risk Model and Discharge Assistant pages still use the Day 69 baseline.")
