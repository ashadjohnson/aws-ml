"""Step 6 - permutation importance and post-training bias metrics for the churn model (facet age_group=under_30)."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from aws_ml_course.datasets import make_churn
from aws_ml_course.labkit import heading, out, table, write_json

df = make_churn(n=8000, seed=12, dirty=False)
df["age_group"] = pd.cut(df.age, [0, 29, 49, 200], labels=["under_30", "30_49", "50_plus"]).astype(str)
features = ["tenure_months", "monthly_fee", "usage_hours", "support_calls", "age"]
tr, te = train_test_split(df, test_size=0.3, random_state=0, stratify=df.churned)
model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0).fit(tr[features], tr.churned)
imp = permutation_importance(model, te[features], te.churned, scoring="roc_auc", n_repeats=10, random_state=0)
importance = sorted(({"feature": f, "auc_drop": round(m, 4), "std": round(s, 4)}
                     for f, m, s in zip(features, imp.importances_mean, imp.importances_std)), key=lambda r: -r["auc_drop"])
heading("Permutation importance (drop in ROC AUC when a feature is shuffled)")
table(importance)

# Favourable outcome = predicted to stay (churned=0). Facet d = under_30, a = everyone else.
pred = (model.predict_proba(te[features])[:, 1] >= 0.3).astype(int)
te = te.assign(pred=pred)
d, a = te[te.age_group == "under_30"], te[te.age_group != "under_30"]
fav = lambda g: (g.pred == 0).mean()
recall = lambda g: ((g.pred == 1) & (g.churned == 1)).sum() / max(1, (g.churned == 1).sum())
acc = lambda g: (g.pred == g.churned).mean()
bias = {"DPPL": fav(a) - fav(d),                       # difference in positive proportions in predicted labels
        "DI": fav(d) / fav(a),                         # disparate impact (ratio); ~0.8 rule of thumb
        "RD": recall(a) - recall(d),                   # recall difference
        "AD": acc(a) - acc(d)}                         # accuracy difference
bias = {k: round(float(v), 4) for k, v in bias.items()}
heading("Post-training bias (facet age_group = under_30, threshold 0.3)")
for k, v in bias.items():
    print(f"  {k:<5} {v:+.4f}")
print("DPPL/RD/AD near 0 and DI near 1 indicate parity. SageMaker Clarify computes these (and more) for you.")
write_json(out("explain_bias.json"), {"permutation_importance": importance, "post_training_bias": bias,
                                       "facet": "age_group=under_30", "bias_threshold": 0.3})
