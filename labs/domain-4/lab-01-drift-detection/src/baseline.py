"""Suggest a baseline: statistics.json + constraints.json, modelled on SageMaker Model Monitor's output.

Model Monitor's suggest_baseline() runs a processing job (Deequ on Spark) over the training data and
writes these two files to S3. The field names below follow the real files where they matter for the exam:
inferred_type, completeness, num_constraints.is_non_negative, string_constraints.domains,
monitoring_config.distribution_constraints.comparison_threshold.
"""
import numpy as np
import pandas as pd

from aws_ml_course.labkit import out, write_json

N_BINS = 10


def inferred_type(s: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(s):
        return "Integral" if (s.dropna() % 1 == 0).all() else "Fractional"
    return "String"


def feature_statistics(name: str, s: pd.Series) -> dict:
    kind = inferred_type(s)
    common = {"num_present": int(s.notna().sum()), "num_missing": int(s.isna().sum())}
    if kind == "String":
        counts = s.value_counts(normalize=True)
        return {"name": name, "inferred_type": kind, "string_statistics": {
            "common": common, "distinct_count": int(s.nunique()),
            "distribution": {"categorical": {"buckets": [{"value": k, "proportion": round(float(v), 6)} for k, v in counts.items()]}}}}
    x = s.dropna().to_numpy(dtype=float)
    edges = np.unique(np.quantile(x, np.linspace(0, 1, N_BINS + 1)))
    hist, _ = np.histogram(x, bins=edges)
    return {"name": name, "inferred_type": kind, "numerical_statistics": {
        "common": common, "mean": float(x.mean()), "sum": float(x.sum()), "std_dev": float(x.std()),
        "min": float(x.min()), "max": float(x.max()),
        "distribution": {"bins": {"edges": [float(e) for e in edges], "proportions": [float(h) / len(x) for h in hist]}},
        "baseline_sample": [float(v) for v in np.random.default_rng(0).choice(x, size=min(len(x), 2000), replace=False)]}}


def feature_constraints(stat: dict) -> dict:
    kind = stat["inferred_type"]
    common = (stat.get("numerical_statistics") or stat["string_statistics"])["common"]
    completeness = common["num_present"] / (common["num_present"] + common["num_missing"])
    c = {"name": stat["name"], "inferred_type": kind, "completeness": round(completeness, 6)}
    if kind == "String":
        c["string_constraints"] = {"domains": [b["value"] for b in stat["string_statistics"]["distribution"]["categorical"]["buckets"]]}
    else:
        c["num_constraints"] = {"is_non_negative": stat["numerical_statistics"]["min"] >= 0}
    return c


def main():
    df = pd.read_csv(out("data", "baseline.csv"))
    stats = {"version": 0.0, "dataset": {"item_count": len(df)},
             "features": [feature_statistics(c, df[c]) for c in df.columns]}
    constraints = {"version": 0.0, "features": [feature_constraints(f) for f in stats["features"]],
                   "monitoring_config": {"evaluate_constraints": "Enabled", "emit_metrics": "Enabled",
                                         "datatype_check_threshold": 1.0, "domain_content_threshold": 1.0,
                                         "distribution_constraints": {"perform_comparison": "Enabled",
                                                                      "comparison_threshold": 0.1,
                                                                      "comparison_method": "Robust"}}}
    write_json(out("statistics.json"), stats)
    write_json(out("constraints.json"), constraints)
    for f in constraints["features"]:
        extra = f.get("string_constraints", f.get("num_constraints"))
        print(f"  {f['name']:<14} {f['inferred_type']:<10} completeness={f['completeness']:.3f}  {extra}")
    print("wrote output/statistics.json and output/constraints.json")


if __name__ == "__main__":
    main()
