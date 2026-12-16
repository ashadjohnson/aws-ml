"""Step 3b - pre-training bias metrics (as in SageMaker Clarify) for age_group = under_30."""
import pandas as pd

from aws_ml_course.labkit import heading, out, table, write_json
from features import add_features, load


def class_imbalance(df, facet_col, facet_value):
    n_d = (df[facet_col] == facet_value).sum()
    n_a = len(df) - n_d
    return (n_a - n_d) / (n_a + n_d)


def dpl(df, facet_col, facet_value, label="churned", positive=0):
    """Difference in proportions of labels: q_a - q_d for the favourable outcome (retained = churned 0)."""
    d = df[df[facet_col] == facet_value]
    a = df[df[facet_col] != facet_value]
    return (a[label] == positive).mean() - (d[label] == positive).mean()


df = add_features(load()).dropna(subset=["age_group"])
facet = "under_30"
before = {"rows": len(df), "facet_share": round(float((df.age_group == facet).mean()), 4),
          "CI": round(float(class_imbalance(df, "age_group", facet)), 4),
          "DPL": round(float(dpl(df, "age_group", facet)), 4)}
minority = df[df.age_group == facet]
oversampled = pd.concat([df, minority.sample(len(df) - 2 * len(minority), replace=True, random_state=0)])
after = {"rows": len(oversampled), "facet_share": round(float((oversampled.age_group == facet).mean()), 4),
         "CI": round(float(class_imbalance(oversampled, "age_group", facet)), 4),
         "DPL": round(float(dpl(oversampled, "age_group", facet)), 4)}
heading(f"Pre-training bias for facet age_group = {facet}")
table([{"dataset": "original"} | before, {"dataset": "random oversampling of facet"} | after])
print("\nCI near 0 = balanced representation. DPL compares label proportions and does not change with"
      "\nrandom oversampling - representation and outcome bias are different problems.")
write_json(out("bias_pretraining.json"), {"facet": facet, "before": before, "after": after})
