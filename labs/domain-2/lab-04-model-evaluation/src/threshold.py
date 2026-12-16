"""Step 4 - choose the threshold that minimizes expected business cost."""
import argparse

import numpy as np
import pandas as pd

from aws_ml_course.labkit import heading, out, table, write_json

ap = argparse.ArgumentParser()
ap.add_argument("--cost-fn", type=float, default=500, help="cost of a missed fraud")
ap.add_argument("--cost-fp", type=float, default=10, help="cost of reviewing a false alarm")
a = ap.parse_args()
d = pd.read_csv("output/fraud_scores.csv")
y, s = d.y_true.to_numpy(), d.score.to_numpy()
rows = []
for t in np.round(np.arange(0.01, 0.96, 0.01), 2):
    pred = s >= t
    fp, fn = int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
    tp = int((pred & (y == 1)).sum())
    rows.append({"threshold": float(t), "tp": tp, "fp": fp, "fn": fn, "cost": fn * a.cost_fn + fp * a.cost_fp,
                 "precision": round(tp / max(1, tp + fp), 3), "recall": round(tp / max(1, y.sum()), 3)})
best = min(rows, key=lambda r: r["cost"])
at_half = next(r for r in rows if r["threshold"] == 0.5)
heading(f"Cost-based threshold (FN costs {a.cost_fn:g}, FP costs {a.cost_fp:g})")
table([r for r in rows if r["threshold"] in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7) or r is best])
print(f"\nbest threshold {best['threshold']}: cost {best['cost']:,.0f} vs {at_half['cost']:,.0f} at 0.5 "
      f"({1 - best['cost'] / at_half['cost']:.0%} lower)")
tn = int(((s < best["threshold"]) & (y == 0)).sum())
print(f"confusion matrix at {best['threshold']}:\n              pred 0  pred 1\n  actual 0  {tn:>8} {best['fp']:>7}\n"
      f"  actual 1  {best['fn']:>8} {best['tp']:>7}")
write_json(out("threshold.json"), {"cost_fn": a.cost_fn, "cost_fp": a.cost_fp, "best": best, "at_0_5": at_half})
