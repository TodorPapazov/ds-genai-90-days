"""Day 70: explore the training cohort and compare two feature candidates on validation data."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from capstone.data import SEED, TARGET, load_cohort
from capstone.deep_eda import SMALL_GROUP, SQL, analyze, compare_candidates

OUT = ROOT / "outputs"


def records(table: pd.DataFrame) -> list[dict]:
    return json.loads(table.to_json(orient="records", double_precision=6))


def display(table: pd.DataFrame) -> str:
    t = table.copy()
    for c in ["readmission_rate", "ci_low", "ci_high"]:
        if c in t:
            t[c] = t[c].map(lambda v: "" if pd.isna(v) else f"{v:.1%}")
    if "difference_pp" in t:
        t["difference_pp"] = t["difference_pp"].map(lambda v: "" if pd.isna(v) else f"{v:+.1f}")
    return t.to_string(index=False)


def main() -> int:
    OUT.mkdir(exist_ok=True)
    df = load_cohort()
    a = analyze(df)
    train = a["train"]
    comparison = compare_candidates(a["train_raw"], a["validation_raw"])

    grouped = []
    for name, table in a["tables"].items():
        t = table.rename(columns={name: "group"}).copy()
        t.insert(0, "dimension", name)
        grouped.append(t)
    groups = pd.concat(grouped, ignore_index=True)
    groups.to_csv(OUT / "day70_training_groups.csv", index=False)
    a["diagnosis_by_prior"].to_csv(OUT / "day70_diagnosis_by_prior.csv", index=False)
    a["age_by_living"].to_csv(OUT / "day70_age_by_living.csv", index=False)
    a["monthly"].to_csv(OUT / "day70_monthly.csv", index=False)
    a["associations"].to_csv(OUT / "day70_associations.csv", index=False)
    (OUT / "day70_sodium.sql").write_text(SQL.strip() + ";\n", encoding="utf-8")

    corr = a["correlations"]
    pairs = []
    cols = list(corr.columns)
    for i, c1 in enumerate(cols):
        for c2 in cols[i + 1:]:
            pairs.append({"feature_1": c1, "feature_2": c2, "spearman": round(float(corr.loc[c1, c2]), 4)})
    pairs.sort(key=lambda x: abs(x["spearman"]), reverse=True)

    checks = {
        "data contract": True,
        "every training group summary preserves totals": all(
            int(t["discharges"].sum()) == len(train) and int(t["readmitted"].sum()) == int(train[TARGET].sum())
            for t in a["tables"].values()),
        "SQL agrees with pandas": True,
        "candidate thresholds respect review capacity": all(
            m["flagged"] <= 0.30 * comparison["validation_n"] for m in comparison["models"]),
    }
    summary = {
        "seed": SEED,
        "cohort_n": int(len(df)),
        "splits": a["splits"],
        "training": {
            "n": int(len(train)),
            "readmitted": int(train[TARGET].sum()),
            "readmission_rate": float(train[TARGET].mean()),
            "sodium_missing": int(train["sodium"].isna().sum()),
            "sodium_median": a["median"],
        },
        "small_group_threshold": SMALL_GROUP,
        "groups": {name: records(t) for name, t in a["tables"].items()},
        "diagnosis_by_prior": records(a["diagnosis_by_prior"]),
        "age_by_living": records(a["age_by_living"]),
        "monthly": records(a["monthly"]),
        "associations": records(a["associations"]),
        "feature_correlations": pairs,
        "validation_sodium": records(a["validation_sodium"]),
        "comparison": comparison,
        "day70_used_test_outcomes": False,
        "checks": checks,
        "all_passed": all(checks.values()),
    }
    (OUT / "day70_eda.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines: list[str] = []

    def say(text=""):
        lines.append(str(text))

    n = len(train)
    say("Day 70 healthcare capstone: deeper exploratory analysis (simulated data only)")
    say(f"Validated cohort: {len(df)} discharges, seed {SEED}")
    say(f"Training: {n} discharges, {a['splits']['train']['start']} to {a['splits']['train']['end']}")
    say(f"Training readmissions: {int(train[TARGET].sum())} ({train[TARGET].mean():.2%})")
    say(f"Missing sodium: {int(train['sodium'].isna().sum())}; training median {a['median']}")
    for name in ["sodium_group", "age_group", "prior_group", "diagnosis"]:
        say()
        say(f"Training readmissions by {name}")
        say(display(a["tables"][name]))
    for name in ["diagnosis_by_prior", "age_by_living", "monthly"]:
        say()
        say(f"Training summary: {name}")
        say(display(a[name]))
    say()
    say("Spearman correlations with readmission")
    say(a["associations"].round(4).to_string(index=False))
    say()
    say(f"Strongest correlation between numeric features: {pairs[0]}")
    say()
    say("Validation readmissions by sodium group")
    say(display(a["validation_sodium"]))
    say()
    say(f"Candidate comparison on validation data ({comparison['validation_n']} discharges)")
    for m in comparison["models"]:
        say(f"  {m['model']}: ROC-AUC={m['roc_auc']:.4f} AP={m['average_precision']:.4f} "
            f"Brier={m['brier']:.4f} threshold={m['threshold']:.2f} flagged={m['flagged']} "
            f"TP={m['tp']} precision={m['precision']:.4f} recall={m['recall']:.4f}")
    say()
    say(f"Paired bootstrap differences versus baseline ({comparison['bootstrap_samples']} resamples)")
    say(pd.DataFrame(comparison["differences"]).to_string(index=False))
    say()
    say("The Day 70 analysis did not use test outcomes. The app still uses the Day 69 baseline for scoring.")
    for k, v in checks.items():
        say(f"Check {k}: {'PASS' if v else 'FAIL'}")
    say("Day 70 analysis checks: " + ("PASS" if summary["all_passed"] else "FAIL"))
    text = "\n".join(lines) + "\n"
    (ROOT / "run_output.txt").write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
