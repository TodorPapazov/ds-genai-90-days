"""Day 72: declarative, row-level data quality checks for the simulated discharge cohort."""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from capstone.data import (AS_OF_DATE, COLUMNS, CONDITIONS, DATA_PATH, FEATURES, INTEGER_RANGES,
                           LEAKAGE_COLUMNS, NUMERIC, SODIUM_RANGE, TARGET, ContractError,
                           validate_cohort)
from capstone.model import build_pipeline, check_features, temporal_split

# Fixed boundaries from the original Day 69 temporal split.
VALIDATION_START = "2026-06-17"
TEST_START = "2026-08-09"
PERIODS = ["train", "validation", "test"]
DRIFT_FEATURES = [*NUMERIC, "diagnosis"]
SODIUM_MISSING_LIMIT = 0.15
MISSING_CHANGE_LIMIT = 0.05
PSI_MODERATE = 0.10
PSI_LARGE = 0.25
EXPECTED_DEPT = {k: v[0] for k, v in CONDITIONS.items()}

SCENARIOS = {
    "Original cohort": (),
    "Mixed data errors": ("missing", "invalid", "duplicates"),
    "Missing values": ("missing",),
    "Invalid values": ("invalid",),
    "Duplicate records": ("duplicates",),
    "Changed schema": ("schema",),
    "Shifted later period": ("drift",),
    "Possible leakage": ("leakage",),
}

ISSUE_COLUMNS = ["row_number", "encounter_id", "rule", "column", "severity", "observed", "expected"]
CHECK_COLUMNS = ["rule", "dimension", "column", "severity", "status", "failed_count", "expected"]


@dataclass(frozen=True)
class Rule:
    """A named row rule, similar to one check in a Pandera schema."""
    name: str
    dimension: str
    column: str
    kind: str
    expected: str
    options: dict = field(default_factory=dict)


def build_rules() -> list[Rule]:
    rules: list[Rule] = []
    for c in COLUMNS:
        if c != "sodium":
            rules.append(Rule(f"{c}.required", "Completeness", c, "required", "value is present"))
    rules += [
        Rule("encounter_id.format", "Validity", "encounter_id", "pattern",
             "SIM-ENC- followed by at least 4 digits", {"pattern": r"SIM-ENC-\d{4,}"}),
        Rule("patient_id.format", "Validity", "patient_id", "pattern",
             "SIM-PAT- followed by at least 4 digits", {"pattern": r"SIM-PAT-\d{4,}"}),
        Rule("encounter_id.unique", "Uniqueness", "encounter_id", "unique",
             "one row per encounter"),
        Rule("patient_id.unique", "Uniqueness", "patient_id", "unique",
             "one encounter per simulated patient"),
    ]
    for c, (lo, hi) in INTEGER_RANGES.items():
        rules.append(Rule(f"{c}.range", "Validity", c, "number",
                          f"integer from {lo} to {hi}", {"lo": lo, "hi": hi, "integer": True}))
    rules.append(Rule("sodium.range", "Validity", "sodium", "number",
                      f"number from {SODIUM_RANGE[0]} to {SODIUM_RANGE[1]} mmol/L, or missing",
                      {"lo": SODIUM_RANGE[0], "hi": SODIUM_RANGE[1], "integer": False}))
    rules += [
        Rule("diagnosis.allowed", "Validity", "diagnosis", "allowed",
             "one of the five known diagnoses"),
        Rule("department.consistent", "Consistency", "department", "department",
             "department matches the diagnosis"),
        Rule("discharge_date.format", "Validity", "discharge_date", "date", "YYYY-MM-DD"),
        Rule("discharge_date.follow_up", "Timeliness", "discharge_date", "follow_up",
             f"discharge at least 30 days before {AS_OF_DATE:%Y-%m-%d}"),
        Rule("note_text.present", "Completeness", "note_text", "text", "non-empty text"),
        Rule("simulated.only", "Validity", "simulated", "simulated", "simulated = 1"),
    ]
    return rules


RULES = build_rules()


class QualityGateError(ContractError):
    """Raised when a batch fails data quality or leakage checks."""


def load_raw(path=DATA_PATH) -> pd.DataFrame:
    """Read the CSV without rejecting it, so the report can describe every problem."""
    return pd.read_csv(path)


def parse_dates(s: pd.Series) -> pd.Series:
    values = [v if isinstance(v, str) else None for v in s]
    text = pd.Series(values, index=s.index, dtype=object)
    return pd.to_datetime(text, errors="coerce", format="%Y-%m-%d")


def _mask(s: pd.Series, fn) -> pd.Series:
    return pd.Series([bool(fn(v)) for v in s], index=s.index, dtype=bool)


def violations(df: pd.DataFrame, rule: Rule) -> pd.Series:
    s = df[rule.column]
    present = s.notna()
    k = rule.kind
    if k == "required":
        return ~present
    if k == "pattern":
        pattern = re.compile(rule.options["pattern"])
        return present & ~_mask(s, lambda v: isinstance(v, str) and pattern.fullmatch(v) is not None)
    if k == "unique":
        return present & s.duplicated(keep="first")
    if k == "number":
        lo, hi = rule.options["lo"], rule.options["hi"]
        integer = rule.options["integer"]
        if integer:
            v = pd.to_numeric(s, errors="coerce").astype(float)
        else:
            if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                v = s.astype(float)
            else:
                v = pd.Series([float(x) if isinstance(x, (int, float, np.integer, np.floating))
                               and not isinstance(x, (bool, np.bool_)) else np.nan for x in s],
                              index=s.index, dtype=float)
        bad = v.isna() | ~np.isfinite(v) | (v < lo) | (v > hi)
        if integer:
            bad = bad | (v % 1 != 0)
        return present & bad
    if k == "allowed":
        return present & ~s.isin(list(CONDITIONS))
    if k == "department":
        if "diagnosis" not in df:
            return pd.Series(False, index=s.index)
        expected = df["diagnosis"].map(EXPECTED_DEPT)
        known = df["diagnosis"].isin(list(CONDITIONS))
        mismatch = pd.Series([a != b for a, b in zip(expected, s)], index=s.index, dtype=bool)
        return present & known & mismatch
    if k == "date":
        return present & parse_dates(s).isna()
    if k == "follow_up":
        d = parse_dates(s)
        return d.notna() & (d + pd.Timedelta(days=30) > AS_OF_DATE)
    if k == "text":
        return present & ~_mask(s, lambda v: isinstance(v, str) and bool(v.strip()))
    if k == "simulated":
        return present & ~pd.to_numeric(s, errors="coerce").eq(1)
    raise ValueError(f"unknown rule kind: {k}")


@dataclass
class QualityReport:
    checks: pd.DataFrame
    issues: pd.DataFrame
    missingness: pd.DataFrame
    drift: pd.DataFrame
    periods: pd.DataFrame
    leakage: pd.DataFrame
    rows: int
    quarantined_rows: list[int]
    status: str

    def summary(self) -> dict:
        def count(table, col="status"):
            return {str(k): int(v) for k, v in table[col].value_counts().items()}
        return {
            "rows": self.rows,
            "status": self.status,
            "checks": count(self.checks),
            "issues": int(len(self.issues)),
            "rows_with_errors": int(len(self.quarantined_rows)),
            "drift": count(self.drift),
            "leakage": count(self.leakage),
        }


def _overall(statuses) -> str:
    statuses = set(statuses)
    if "FAIL" in statuses:
        return "FAIL"
    if "WARN" in statuses:
        return "WARN"
    return "PASS"


def assign_periods(df: pd.DataFrame) -> pd.Series:
    if "discharge_date" not in df:
        return pd.Series([None] * len(df), index=range(len(df)), dtype=object)
    d = parse_dates(df["discharge_date"].reset_index(drop=True))
    out = pd.Series([None] * len(df), index=range(len(df)), dtype=object)
    out[d < pd.Timestamp(VALIDATION_START)] = "train"
    out[(d >= pd.Timestamp(VALIDATION_START)) & (d < pd.Timestamp(TEST_START))] = "validation"
    out[d >= pd.Timestamp(TEST_START)] = "test"
    return out


def numeric_valid(part: pd.DataFrame, c: str) -> pd.Series:
    """Valid recorded numeric values. Missing and invalid values are excluded."""
    s = pd.to_numeric(part[c], errors="coerce").astype(float)
    lo, hi = SODIUM_RANGE if c == "sodium" else INTEGER_RANGES[c]
    ok = s.notna() & np.isfinite(s) & s.between(lo, hi)
    if c != "sodium":
        ok &= s % 1 == 0
    return s[ok]


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """Population stability index with small smoothing so empty bins are defined."""
    e = np.asarray(expected, dtype=float)
    a = np.asarray(actual, dtype=float)
    if e.sum() == 0 or a.sum() == 0:
        return float("nan")
    e = np.maximum(e / e.sum(), 1e-4)
    a = np.maximum(a / a.sum(), 1e-4)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def feature_bins(train: pd.DataFrame, current: pd.DataFrame, c: str):
    """Count distributions using categories or bin edges learned from training data only."""
    if c == "diagnosis":
        cats = list(CONDITIONS)
        def counts(part):
            return np.array([int((part[c] == v).sum()) for v in cats], dtype=float)
        labels = cats
        return counts(train), counts(current), labels, None

    ref = numeric_valid(train, c)
    cur = numeric_valid(current, c)
    if c == "lives_alone":
        edges = np.array([1.0])
    elif len(ref):
        edges = np.unique(np.quantile(ref.to_numpy(dtype=float), [0.2, 0.4, 0.6, 0.8]))
    else:
        edges = np.array([], dtype=float)

    def counts(part, values):
        idx = np.searchsorted(edges, values.to_numpy(dtype=float), side="right")
        bins = np.bincount(idx, minlength=len(edges) + 1).astype(float)
        # Missing values are a separate bin. Invalid present values are excluded from drift.
        return np.append(bins, float(part[c].isna().sum()))

    bounds = [-np.inf, *edges.tolist(), np.inf]
    labels = []
    for i in range(len(bounds) - 1):
        lo, hi = bounds[i], bounds[i + 1]
        if np.isneginf(lo):
            labels.append(f"< {hi:g}")
        elif np.isposinf(hi):
            labels.append(f">= {lo:g}")
        else:
            labels.append(f"{lo:g} to < {hi:g}")
    labels.append("Missing")
    return counts(train, ref), counts(current, cur), labels, edges


def period_parts(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    d = df.reset_index(drop=True).copy()
    p = assign_periods(d)
    return {name: d[p == name].copy() for name in PERIODS}


def drift_report(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = ["feature", "period", "reference_n", "current_n", "reference_missing",
               "current_missing", "missing_change", "psi", "level", "status"]
    parts = period_parts(df)
    periods = []
    for name, part in parts.items():
        periods.append({
            "period": name,
            "rows": int(len(part)),
            "start": str(part["discharge_date"].min()) if len(part) and "discharge_date" in part else "",
            "end": str(part["discharge_date"].max()) if len(part) and "discharge_date" in part else "",
        })
    rows = []
    train = parts["train"]
    for period in ["validation", "test"]:
        cur = parts[period]
        for c in DRIFT_FEATURES:
            if c not in df or train.empty or cur.empty:
                continue
            e, a, _, _ = feature_bins(train, cur, c)
            value = psi(e, a)
            rm = float(train[c].isna().mean())
            cm = float(cur[c].isna().mean())
            change = cm - rm
            if np.isnan(value):
                level = "Unavailable"
            elif value >= PSI_LARGE:
                level = "Large"
            elif value >= PSI_MODERATE:
                level = "Moderate"
            else:
                level = "Small"
            warn = (np.isnan(value) or value >= PSI_MODERATE
                    or abs(change) > MISSING_CHANGE_LIMIT)
            rows.append({
                "feature": c, "period": period, "reference_n": int(len(train)),
                "current_n": int(len(cur)), "reference_missing": rm, "current_missing": cm,
                "missing_change": change, "psi": value, "level": level,
                "status": "WARN" if warn else "PASS",
            })
    return pd.DataFrame(rows, columns=columns), pd.DataFrame(periods)


def leakage_report(df: pd.DataFrame, features=None) -> pd.DataFrame:
    """Check features and split boundaries without comparing model performance."""
    features = list(FEATURES if features is None else features)
    rows = []

    def add(check, ok, detail):
        rows.append({"check": check, "status": "PASS" if ok else "FAIL", "detail": detail})

    forbidden = [c for c in features if c in LEAKAGE_COLUMNS]
    add("features.forbidden", not forbidden,
        f"forbidden fields: {', '.join(map(str, forbidden))}" if forbidden
        else "no identifiers, outcomes, notes, or post-discharge fields")
    try:
        check_features(features)
        add("features.approved", True, "inputs match the eight approved discharge features")
    except ValueError as e:
        add("features.approved", False, str(e))

    parts = period_parts(df)
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        left, right = parts[a], parts[b]
        if len(left) and len(right):
            ordered = parse_dates(left["discharge_date"]).max() < parse_dates(right["discharge_date"]).min()
            add(f"time.{a}_before_{b}", bool(ordered), f"{a} ends before {b} starts")
        else:
            add(f"time.{a}_before_{b}", False, f"{a} or {b} has no discharges")
        for key in ["encounter_id", "patient_id"]:
            if key in df:
                overlap = len(set(left[key].dropna()) & set(right[key].dropna()))
                add(f"overlap.{key}.{a}_{b}", overlap == 0, f"{overlap} shared values")

    # A renamed copy of the label or of a post-discharge field is still leakage.
    train = parts["train"]
    copied = []
    for f in features:
        if f not in train or train.empty:
            continue
        for source in [TARGET, "post_discharge_calls_30d"]:
            if f == source or source not in train:
                continue
            x = train[f].reset_index(drop=True)
            y = train[source].reset_index(drop=True)
            if len(x) and x.notna().all() and y.notna().all() and x.astype(str).equals(y.astype(str)):
                copied.append(f"{f} copies {source}")
    add("features.copied", not copied,
        "; ".join(copied) if copied else "no approved input exactly copies the label or post-discharge calls")
    return pd.DataFrame(rows)


def check_quality(df: pd.DataFrame, features=None) -> QualityReport:
    """Run every applicable check and collect results. The input frame is not modified."""
    if df.columns.duplicated().any():
        repeated = sorted(set(map(str, df.columns[df.columns.duplicated()])))
        raise QualityGateError(f"duplicate column names: {repeated}")
    d = df.reset_index(drop=True)
    checks, issues = [], []
    missing_cols = [c for c in COLUMNS if c not in d.columns]
    extra_cols = [str(c) for c in d.columns if c not in COLUMNS]

    def table_check(name, dimension, c, n, expected, severity="FAIL", skipped=False):
        status = "SKIPPED" if skipped else (severity if n else "PASS")
        checks.append({"rule": name, "dimension": dimension, "column": c, "severity": severity,
                       "status": status, "failed_count": int(n), "expected": expected})

    table_check("schema.missing_columns", "Schema", "(table)", len(missing_cols),
                f"all {len(COLUMNS)} contract columns" + (f"; missing: {', '.join(missing_cols)}" if missing_cols else ""))
    table_check("schema.unexpected_columns", "Schema", "(table)", len(extra_cols),
                "no unexpected columns" + (f"; found: {', '.join(extra_cols)}" if extra_cols else ""))
    table_check("schema.non_empty", "Schema", "(table)", int(d.empty), "at least one row")

    ids = d["encounter_id"].tolist() if "encounter_id" in d else [None] * len(d)
    if len(d):
        for rule in RULES:
            unavailable = rule.column not in d or (rule.kind == "department" and "diagnosis" not in d)
            if unavailable:
                table_check(rule.name, rule.dimension, rule.column, 0, rule.expected, skipped=True)
                continue
            bad = violations(d, rule).fillna(False).to_numpy(dtype=bool)
            positions = np.flatnonzero(bad)
            table_check(rule.name, rule.dimension, rule.column, len(positions), rule.expected)
            for pos in positions:
                value = d[rule.column].iloc[pos]
                if rule.column == "note_text":
                    observed = "(note omitted)"
                elif pd.isna(value):
                    observed = "(missing)"
                else:
                    observed = str(value)
                ident = ids[pos]
                issues.append({
                    "row_number": int(pos) + 1,
                    "encounter_id": "(missing)" if pd.isna(ident) else str(ident),
                    "rule": rule.name, "column": rule.column, "severity": "FAIL",
                    "observed": observed, "expected": rule.expected,
                })

    if "sodium" in d:
        s = d["sodium"]
        numeric_dtype = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        table_check("sodium.dtype", "Schema", "sodium", int(not numeric_dtype), "numeric column")
        if len(d):
            rate = float(s.isna().mean())
            table_check("sodium.missing_rate", "Completeness", "sodium",
                        int(rate > SODIUM_MISSING_LIMIT),
                        f"missing rate at most {SODIUM_MISSING_LIMIT:.0%}", severity="WARN")
            table_check("sodium.not_all_missing", "Completeness", "sodium",
                        int(s.isna().all()), "at least one recorded sodium value")
    else:
        table_check("sodium.dtype", "Schema", "sodium", 0, "numeric column", skipped=True)

    parts = period_parts(d)
    missing_rows = []
    for c in COLUMNS:
        if c not in d:
            continue
        row = {"column": c, "allowed_to_be_missing": c == "sodium",
               "missing": int(d[c].isna().sum()),
               "missing_rate": float(d[c].isna().mean()) if len(d) else 0.0}
        for name, part in parts.items():
            row[name] = float(part[c].isna().mean()) if len(part) else float("nan")
        missing_rows.append(row)

    drift, periods = drift_report(d)
    leaks = leakage_report(d, features=features)
    check_table = pd.DataFrame(checks, columns=CHECK_COLUMNS)
    issue_table = pd.DataFrame(issues, columns=ISSUE_COLUMNS)

    # The Day 69 contract remains the final authority for accepting a complete table.
    if not missing_cols:
        try:
            validate_cohort(d)
            contract_failure = 0
        except (ContractError, ValueError, TypeError) as e:
            contract_failure = 1
        table_check("contract.day69", "Contract", "(table)", contract_failure,
                    "accepted by the original Day 69 data contract")
        check_table = pd.DataFrame(checks, columns=CHECK_COLUMNS)

    quarantined = sorted(set(int(v) for v in issue_table["row_number"])) if len(issue_table) else []
    status = _overall([*check_table["status"], *drift["status"], *leaks["status"]])
    return QualityReport(check_table, issue_table, pd.DataFrame(missing_rows), drift, periods,
                         leaks, int(len(d)), quarantined, status)


def fit_checked_baseline(df: pd.DataFrame, features=None):
    """Fit the Day 69 baseline only when the batch has no blocking errors."""
    features = list(FEATURES if features is None else features)
    report = check_quality(df, features=features)
    if report.status == "FAIL":
        failed = report.checks.loc[report.checks["status"] == "FAIL", "rule"].tolist()
        failed += report.leakage.loc[report.leakage["status"] == "FAIL", "check"].tolist()
        raise QualityGateError("training blocked: " + ", ".join(failed))
    splits = temporal_split(df)
    train = splits["train"]
    pipe = build_pipeline()
    pipe.fit(train[features], train[TARGET])
    imputer = pipe.named_steps["preprocess"].named_transformers_["num"].named_steps["impute"]
    learned = float(imputer.statistics_[NUMERIC.index("sodium")])
    expected = float(train["sodium"].median())
    if learned != expected:
        raise QualityGateError("sodium imputation did not use the training median")
    return pipe


def inject_problems(df: pd.DataFrame, problems) -> pd.DataFrame:
    """Return a changed copy with reproducible, simulated problems."""
    problems = tuple(problems)
    unknown = set(problems) - {"missing", "invalid", "duplicates", "schema", "drift", "leakage"}
    if unknown:
        raise ValueError(f"unknown problems: {sorted(unknown)}")
    d = df.copy().reset_index(drop=True)
    parts = assign_periods(d)

    if "drift" in problems:
        test = parts == "test"
        d.loc[test, "age"] = (d.loc[test, "age"] + 15).clip(upper=100)
        d.loc[test, "sodium"] = (d.loc[test, "sodium"] - 3.5).clip(lower=115).round(1)

    if "missing" in problems:
        d.loc[[10, 20, 30, 40], "age"] = np.nan
        available = [int(i) for i in d.index[(parts == "test") & d["sodium"].notna()]]
        # Select evenly across the test period to raise its sodium missing rate.
        rng = np.random.default_rng(72)
        chosen = sorted(rng.choice(available, size=min(120, len(available)), replace=False).tolist())
        d.loc[chosen, "sodium"] = np.nan

    if "invalid" in problems:
        d.loc[[100, 200, 300], "age"] = 130
        d.loc[[400, 500, 600], "length_of_stay"] = 0
        d.loc[[700, 800, 900], "sodium"] = 180.0
        d["medication_count"] = d["medication_count"].astype(float)
        d.loc[[1000, 1100], "medication_count"] = 2.5
        for i in [1200, 1300]:
            d.loc[i, "department"] = "Oncology" if d.loc[i, "department"] != "Oncology" else "Cardiology"
        d.loc[[1500, 1600], "discharge_date"] = "2026-11-20"

    if "duplicates" in problems:
        exact = d.iloc[[50, 60, 70, 80]].copy()
        conflict = d.iloc[[150, 250]].copy()
        # Same encounter identifier, new patient identifier, and a changed age.
        for j, idx in enumerate(conflict.index, 1):
            conflict.loc[idx, "patient_id"] = f"SIM-PAT-{9000 + j:04d}"
            conflict.loc[idx, "age"] = 45
        patient = d.iloc[[350]].copy()
        patient["encounter_id"] = "SIM-ENC-9001"
        d = pd.concat([d, exact, conflict, patient], ignore_index=True)

    if "schema" in problems:
        d["insurance_plan"] = "Simulated plan"
        d = d.drop(columns=["medication_count"])

    if "leakage" in problems:
        # Replace an approved input with a copy of the outcome under an approved name.
        d["lives_alone"] = d[TARGET]
    return d


def scenario_frame(df: pd.DataFrame, name: str) -> pd.DataFrame:
    return inject_problems(df, SCENARIOS[name])


DUPLICATE_SQL = """SELECT encounter_id, COUNT(*) AS copies
FROM discharges
WHERE encounter_id IS NOT NULL
GROUP BY encounter_id
HAVING COUNT(*) > 1
ORDER BY encounter_id;"""


def sql_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    with sqlite3.connect(":memory:") as con:
        df[["encounter_id"]].to_sql("discharges", con, index=False)
        return pd.read_sql_query(DUPLICATE_SQL, con)


def missing_by_department(df: pd.DataFrame) -> pd.DataFrame:
    if "department" not in df or "sodium" not in df:
        return pd.DataFrame(columns=["department", "discharges", "missing_sodium", "missing_rate"])
    t = df.assign(_missing=df["sodium"].isna()).groupby("department", dropna=False, sort=True)
    out = t.agg(discharges=("sodium", "size"), missing_sodium=("_missing", "sum")).reset_index()
    out["missing_rate"] = out["missing_sodium"] / out["discharges"]
    return out
