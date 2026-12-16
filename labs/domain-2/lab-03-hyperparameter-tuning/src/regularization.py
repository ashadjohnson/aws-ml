"""Step 4 - L1 (lasso) vs L2 (ridge) logistic regression as regularization strength changes."""
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from aws_ml_course.labkit import heading, logistic_regression, out, table, write_json
from common import churn_xy

X, y = churn_xy()
rng = np.random.default_rng(0)
for i in range(8):                                    # irrelevant features L1 should zero out
    X[f"noise_{i}"] = rng.normal(size=len(X))
Xtr, Xte, ytr, yte = train_test_split(StandardScaler().fit_transform(X), y, test_size=0.3, random_state=0, stratify=y)
rows = []
for C in [0.001, 0.003, 0.01, 0.03, 0.1, 1.0]:
    for penalty in ("l1", "l2"):
        m = logistic_regression(C=C, l1=(penalty == "l1")).fit(Xtr, ytr)
        coef = m.coef_[0]
        rows.append({"C": C, "penalty": penalty, "nonzero_coefs": int((np.abs(coef) > 1e-6).sum()),
                     "sum_abs_coef": round(float(np.abs(coef).sum()), 3),
                     "test_auc": round(roc_auc_score(yte, m.predict_proba(Xte)[:, 1]), 4)})
heading(f"Regularization path ({X.shape[1]} features incl. 8 pure-noise columns; smaller C = stronger penalty)")
table(rows)
print("\nL1 sets coefficients exactly to zero (built-in feature selection); L2 shrinks all of them smoothly.")
write_json(out("regularization.json"), rows)
