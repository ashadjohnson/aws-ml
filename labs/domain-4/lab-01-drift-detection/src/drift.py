"""Compare production windows with the baseline: constraint violations plus PSI / KS drift scores.

Writes output/<window>/constraint_violations.json (Model Monitor check types, plus a range_check that
Model Monitor does not emit by default; you would add it with a custom monitoring script) and
output/drift_report.json ranking features by severity.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from aws_ml_course.labkit import out, read_json, table, write_json

EPS = 1e-4


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e = np.clip(expected, EPS, None)
    a = np.clip(actual, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def numeric_psi(stat: dict, values: np.ndarray) -> float:
    edges = np.array(stat["distribution"]["bins"]["edges"])
    inner = np.clip(values, edges[0], edges[-1])          # out-of-range values land in the end bins
    hist, _ = np.histogram(inner, bins=edges)
    return psi(np.array(stat["distribution"]["bins"]["proportions"]), hist / max(len(values), 1))


def categorical_psi(stat: dict, s: pd.Series) -> float:
    base = {b["value"]: b["proportion"] for b in stat["distribution"]["categorical"]["buckets"]}
    cur = s.value_counts(normalize=True).to_dict()
    keys = sorted(set(base) | set(cur))
    return psi(np.array([base.get(k, 0.0) for k in keys]), np.array([cur.get(k, 0.0) for k in keys]))


def severity(score: float) -> str:
    return "major" if score >= 0.25 else "moderate" if score >= 0.10 else "none"


def check_window(name: str, df: pd.DataFrame, stats: dict, constraints: dict) -> tuple[list, list]:
    stat_by = {f["name"]: f for f in stats["features"]}
    threshold = constraints["monitoring_config"]["distribution_constraints"]["comparison_threshold"]
    violations, drift_rows = [], []
    for c in constraints["features"]:
        f = c["name"]
        if f not in df.columns:
            violations.append({"feature_name": f, "constraint_check_type": "missing_column_check",
                               "description": f"Column {f} is missing"})
            continue
        s = df[f]
        completeness = float(s.notna().mean())
        if completeness < c["completeness"] - 1e-9:
            violations.append({"feature_name": f, "constraint_check_type": "completeness_check",
                               "description": f"Data completeness {completeness:.4f} is below the baseline {c['completeness']:.4f}"})
        st = stat_by[f]
        if c["inferred_type"] == "String":
            unseen = sorted(set(s.dropna().unique()) - set(c["string_constraints"]["domains"]))
            if unseen:
                share = float(s.isin(unseen).mean())
                violations.append({"feature_name": f, "constraint_check_type": "categorical_values_check",
                                   "description": f"{share:.1%} of values are outside the baseline domain: {unseen}"})
            score, ks_p = categorical_psi(st["string_statistics"], s.dropna()), None
        else:
            x = pd.to_numeric(s, errors="coerce")
            if x.isna().sum() > s.isna().sum():
                violations.append({"feature_name": f, "constraint_check_type": "data_type_check",
                                   "description": "Non-numeric values found"})
            x = x.dropna().to_numpy(dtype=float)
            if c["num_constraints"]["is_non_negative"] and (x < 0).any():
                violations.append({"feature_name": f, "constraint_check_type": "non_negative_check",
                                   "description": f"{int((x < 0).sum())} negative values"})
            ns = st["numerical_statistics"]
            if len(x) and ns["max"] > 0 and x.max() > 10 * ns["max"]:
                share = float((x > ns["max"] * 1.5).mean())
                violations.append({"feature_name": f, "constraint_check_type": "range_check",
                                   "description": f"max {x.max():.0f} is {x.max() / ns['max']:.0f}x the baseline max; "
                                                  f"{share:.1%} of rows above 1.5x baseline max (unit change?)"})
            score = numeric_psi(ns, x)
            ks_p = float(ks_2samp(np.array(ns["baseline_sample"]), x).pvalue)
        if score >= threshold:
            violations.append({"feature_name": f, "constraint_check_type": "baseline_drift_check",
                               "description": f"Baseline drift distance {score:.3f} exceeds threshold {threshold}"})
        drift_rows.append({"window": name, "feature": f, "psi": round(score, 4),
                           "ks_pvalue": None if ks_p is None else round(ks_p, 6), "severity": severity(score)})
    return violations, drift_rows


def main():
    stats, constraints = read_json(out("statistics.json")), read_json(out("constraints.json"))
    report = {}
    for window in ("window_stable", "window_drift"):
        df = pd.read_csv(out("data", f"{window}.csv"))
        violations, rows = check_window(window, df, stats, constraints)
        write_json(out(window, "constraint_violations.json"), {"violations": violations})
        rows.sort(key=lambda r: -r["psi"])
        report[window] = {"violations": len(violations), "features": rows}
        print(f"\n{window}: {len(violations)} violation(s)")
        for v in violations:
            print(f"  [{v['constraint_check_type']}] {v['feature_name']}: {v['description']}")
        table(rows, ["feature", "psi", "ks_pvalue", "severity"], floatfmt=".4f")
    write_json(out("drift_report.json"), report)
    print("\nPSI: < 0.10 no action, 0.10-0.25 investigate, >= 0.25 significant shift. "
          "KS p-values are tiny for any shift at this sample size; use effect size (PSI) for alarms.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
