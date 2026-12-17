"""Step 2 - classification metrics implemented from first principles."""
import numpy as np
import pandas as pd
from sklearn import metrics as skm

from aws_ml_course.labkit import heading, out, table, write_json

d = pd.read_csv("output/fraud_scores.csv")
y, s = d.y_true.to_numpy(), d.score.to_numpy()


def confusion(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    return tp, fp, fn, tn


def roc_auc(y, s):
    """Probability a random positive scores higher than a random negative (Mann-Whitney U), ties count 1/2."""
    ranks = pd.Series(s).rank().to_numpy()
    n_pos, n_neg = y.sum(), len(y) - y.sum()
    return (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def average_precision(y, s):
    """AP = sum over distinct thresholds of (R_n - R_(n-1)) * P_n  (step-wise area under the PR curve)."""
    ap, prev_recall = 0.0, 0.0
    for t in np.unique(s)[::-1]:                 # thresholds from high to low; ties handled together
        pred = s >= t
        tp = (pred & (y == 1)).sum()
        precision, recall = tp / pred.sum(), tp / y.sum()
        ap += (recall - prev_recall) * precision
        prev_recall = recall
    return float(ap)


pred = (s >= 0.5).astype(int)
tp, fp, fn, tn = confusion(y, pred)
mine = {"accuracy": (tp + tn) / len(y), "precision": tp / max(1, tp + fp), "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn), "roc_auc": roc_auc(y, s), "pr_auc (average precision)": average_precision(y, s)}
ref = {"accuracy": skm.accuracy_score(y, pred), "precision": skm.precision_score(y, pred, zero_division=0),
       "recall": skm.recall_score(y, pred), "f1": skm.f1_score(y, pred), "roc_auc": skm.roc_auc_score(y, s),
       "pr_auc (average precision)": skm.average_precision_score(y, s)}
rows = [{"metric": k, "from_scratch": round(mine[k], 6), "scikit_learn": round(ref[k], 6),
         "match": abs(mine[k] - ref[k]) < 1e-6} for k in mine]
heading(f"Metrics at threshold 0.5 (TP={tp} FP={fp} FN={fn} TN={tn})")
table(rows, floatfmt=".6f")
write_json(out("metrics_scratch.json"), {"confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}, "rows": rows})
