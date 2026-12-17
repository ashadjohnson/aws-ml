"""Step 3 - grid vs random vs successive halving; every trial is appended to output/trials.jsonl."""
import json
import time

from scipy.stats import loguniform, randint
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import GridSearchCV, HalvingRandomSearchCV, RandomizedSearchCV

from aws_ml_course.labkit import heading, out, table, write_json
from common import churn_xy

X, y = churn_xy()
base = HistGradientBoostingClassifier(max_iter=150, random_state=0)
grid = {"learning_rate": [0.01, 0.03, 0.1, 0.3], "max_depth": [2, 3, 5, None], "min_samples_leaf": [10, 40]}
dist = {"learning_rate": loguniform(0.005, 0.5), "max_depth": randint(2, 8), "min_samples_leaf": randint(5, 80)}
searches = {
    "grid": GridSearchCV(base, grid, cv=3, scoring="roc_auc", n_jobs=-1),
    "random (n_iter=12)": RandomizedSearchCV(base, dist, n_iter=12, cv=3, scoring="roc_auc", n_jobs=-1, random_state=0),
    "successive halving": HalvingRandomSearchCV(base, dist, n_candidates=32, factor=3, resource="n_samples",
                                                min_resources=300, cv=3, scoring="roc_auc", n_jobs=-1, random_state=0),
}
trials = out("trials.jsonl")
trials.write_text("")
rows = []
for name, s in searches.items():
    t0 = time.perf_counter()
    s.fit(X, y)
    res = s.cv_results_
    with trials.open("a") as f:
        for i in range(len(res["params"])):
            f.write(json.dumps({"strategy": name, "params": {k: (float(v) if hasattr(v, "__float__") and v is not None else v)
                                                              for k, v in res["params"][i].items()},
                                "mean_auc": round(float(res["mean_test_score"][i]), 5),
                                "n_samples": int(res["n_resources"][i]) if "n_resources" in res else len(y)}) + "\n")
    if hasattr(s, "n_candidates_"):          # successive halving: many candidates on small samples
        candidates = int(sum(s.n_candidates_))
        work = int(sum(c * r for c, r in zip(s.n_candidates_, s.n_resources_)))
    else:
        candidates, work = len(res["params"]), len(res["params"]) * len(y)
    rows.append({"strategy": name, "candidates": candidates, "work_rows_x_fits": work,
                 "best_auc": round(s.best_score_, 4), "seconds": round(time.perf_counter() - t0, 1),
                 "best_params": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.best_params_.items()}})
heading("Search strategies (3-fold CV ROC AUC)")
table(rows, ["strategy", "candidates", "work_rows_x_fits", "best_auc", "seconds"])
for r in rows:
    print(f"  {r['strategy']}: {r['best_params']}")
print("\nSageMaker AMT offers the same ideas: Grid, Random, Bayesian and Hyperband (early stopping of poor trials).")
write_json(out("search_compare.json"), rows)
