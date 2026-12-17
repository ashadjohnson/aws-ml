"""Final evaluation: train with the best parameters, choose a cost-based threshold on validation,
evaluate ONCE on the test split, check calibration, feature importance and subgroup behaviour."""
import json

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import brier_score_loss, confusion_matrix

from aws_ml_course.labkit import out, read_json, table, write_json
from common import COST_FN, COST_FP, FEATURES, load, log_run, scores


def cost(y, p, t):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": round(float(t), 4), "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "recall": round(tp / max(tp + fn, 1), 4), "precision": round(tp / max(tp + fp, 1), 4),
            "cost": float(fn * COST_FN + fp * COST_FP)}


def main():
    best = read_json("output/best_params.json")["params"]
    X, y = load("train")
    Xv, yv = load("validation")
    Xt, yt = load("test")
    model = HistGradientBoostingClassifier(**best, early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
                                           random_state=0).fit(X, y)
    pv, pt = model.predict_proba(Xv)[:, 1], model.predict_proba(Xt)[:, 1]
    grid = np.unique(np.quantile(pv, np.linspace(0.5, 0.999, 300)))
    chosen = min((cost(yv, pv, t) for t in grid), key=lambda r: r["cost"])
    t = chosen["threshold"]
    test_at_t, test_at_half = cost(yt, pt, t), cost(yt, pt, 0.5)
    flag_none = {"threshold": "none", "cost": float(yt.sum() * COST_FN), "recall": 0.0}
    print(f"threshold chosen on validation (min cost, FN=${COST_FN:.0f}, FP=${COST_FP:.0f}): {t}")
    rows = [{"policy": f"cost-optimal t={t}", **test_at_t}, {"policy": "default t=0.5", **test_at_half},
            {"policy": "flag nothing", "cost": flag_none["cost"], "recall": 0.0}]
    table(rows, ["policy", "recall", "precision", "tp", "fp", "fn", "cost"], floatfmt=".3f")
    test_scores = scores(yt, pt)
    brier = round(float(brier_score_loss(yt, pt)), 5)
    bins = np.clip((pt * 10).astype(int), 0, 9)
    calib = [{"bin": f"{b / 10:.1f}-{(b + 1) / 10:.1f}", "n": int((bins == b).sum()), "mean_pred": round(float(pt[bins == b].mean()), 3),
              "fraud_rate": round(float(yt[bins == b].mean()), 3)} for b in range(10) if (bins == b).sum() >= 20]
    print(f"\ntest PR-AUC {test_scores['pr_auc']}  ROC-AUC {test_scores['roc_auc']}  Brier {brier}")
    print("calibration (class_weight='balanced' inflates probabilities: use scores for ranking, or calibrate):")
    table(calib, ["bin", "n", "mean_pred", "fraud_rate"])
    imp = permutation_importance(model, Xv, yv, scoring="average_precision", n_repeats=5, random_state=0)
    importance = sorted(({"feature": f, "pr_auc_drop": round(float(m), 4)} for f, m in zip(FEATURES, imp.importances_mean)),
                        key=lambda r: -r["pr_auc_drop"])
    print("\npermutation importance on validation (drop in PR-AUC when shuffled):")
    table(importance[:6], ["feature", "pr_auc_drop"])
    pred = (pt >= t).astype(int)
    groups = []
    for name, mask in [("online merchants", Xt["merchant_online"] == 1), ("other merchants", Xt["merchant_online"] == 0),
                       ("night", Xt["is_night"] == 1), ("day", Xt["is_night"] == 0)]:
        m = mask.to_numpy()
        pos = yt[m] == 1
        groups.append({"group": name, "rows": int(m.sum()), "flag_rate": round(float(pred[m].mean()), 4),
                       "recall": round(float(pred[m][pos].mean()) if pos.any() else float("nan"), 4)})
    print("\nsubgroup check at the chosen threshold (flag rate = share of customers sent to review):")
    table(groups, ["group", "rows", "flag_rate", "recall"])
    joblib.dump(model, out("model", "model.joblib"))
    (out("model", "inference_config.json")).write_text(json.dumps({"features": FEATURES, "threshold": t,
                                                                   "content_type": "text/csv"}, indent=2))
    report = {"params": best, "threshold": t, "test": test_scores | {"brier": brier}, "test_at_threshold": test_at_t,
              "test_at_0_5": test_at_half, "flag_nothing_cost": flag_none["cost"], "calibration": calib,
              "importance": importance, "subgroups": groups, "validation_threshold_search": chosen}
    write_json(out("evaluation.json"), report)
    log_run("final", best, test_scores | {"cost_at_threshold": test_at_t["cost"]}, "final")


if __name__ == "__main__":
    main()
