"""Random-search hyperparameter tuning on the validation split (what SageMaker AMT does at scale).

Each trial is logged as an experiment run. The objective is validation PR-AUC, the right metric for a
2%-positive problem.
"""
import json
import math
import random

from sklearn.ensemble import HistGradientBoostingClassifier

from aws_ml_course.labkit import table, write_json
from common import load, log_run, runs, scores

SPACE = {
    "learning_rate": ("log", 0.01, 0.3),
    "max_leaf_nodes": ("int", 8, 64),
    "min_samples_leaf": ("int", 10, 200),
    "l2_regularization": ("log", 1e-3, 10.0),
    "max_iter": ("int", 100, 600),
    "class_weight": ("cat", [None, "balanced"]),
}


def sample(rng: random.Random) -> dict:
    out = {}
    for k, spec in SPACE.items():
        if spec[0] == "log":
            out[k] = round(math.exp(rng.uniform(math.log(spec[1]), math.log(spec[2]))), 5)
        elif spec[0] == "int":
            out[k] = rng.randint(spec[1], spec[2])
        else:
            out[k] = rng.choice(spec[1])
    return out


def main(trials: int = 24):
    X, y = load("train")
    Xv, yv = load("validation")
    rng = random.Random(7)
    results = []
    for i in range(trials):
        params = sample(rng)
        model = HistGradientBoostingClassifier(**params, early_stopping=True, validation_fraction=0.1,
                                               n_iter_no_change=20, random_state=0)
        model.fit(X, y)
        m = scores(yv, model.predict_proba(Xv)[:, 1]) | {"iterations_used": int(model.n_iter_)}
        log_run(f"tune-{i:02d}", params, m, "tuning")
        results.append({"trial": i, **params, **m})
    results.sort(key=lambda r: -r["pr_auc"])
    table(results[:5], ["trial", "pr_auc", "roc_auc", "learning_rate", "max_leaf_nodes", "min_samples_leaf",
                        "l2_regularization", "class_weight", "iterations_used"], floatfmt=".4f")
    baseline = max((r for r in runs() if r["stage"] == "baseline"), key=lambda r: r["metrics"]["pr_auc"])
    best = results[0]
    params = {k: best[k] for k in SPACE}
    write_json("output/best_params.json", {"params": params, "validation": {"pr_auc": best["pr_auc"], "roc_auc": best["roc_auc"]},
                                           "baseline": {"name": baseline["name"], **baseline["metrics"]}, "trials": trials})
    print(f"\nbest trial {best['trial']}: validation PR-AUC {best['pr_auc']:.4f} vs best baseline "
          f"{baseline['name']} {baseline['metrics']['pr_auc']:.4f}")
    print("Note: with a 2,201-row validation set (34 frauds), PR-AUC differences under ~0.03 are within noise.")
    print(json.dumps(params))


if __name__ == "__main__":
    main()
