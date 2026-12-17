"""Operate the fraud model for 12 months under three retraining policies and compare fraud losses with the cost of
retraining. Monitoring follows SageMaker Model Monitor: a data quality monitor compares captured inputs with the
training baseline every month (PSI), and a model quality monitor scores last month's predictions once chargeback
labels arrive (ground truth is ~30 days late). CloudWatch alarms fire on either; the 'triggered' policy retrains
when an alarm is in ALARM, with a cool-down, and a reviewer approves each new version.

Policies: never retrain | retrain every month | retrain when an alarm fires."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from world import FEATURES, month

from aws_ml_course.labkit import out, table, write_json

COST_FN, COST_FP = 100.0, 5.0             # missed fraud, unnecessary review
RETRAIN_COST = 250.0                      # training + evaluation jobs (~$1) and, mostly, reviewer and release time
MONITORING_COST = 4.0                     # daily data quality + model quality jobs, per month
PSI_ALARM, QUALITY_DROP_ALARM = 0.2, 0.25 # alarm thresholds: max feature PSI; relative PR-AUC drop vs baseline
COOLDOWN = 1                              # months between triggered retrains
MONTHS = 12


def psi(e, a, bins=10):
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        cats = np.union1d(np.unique(e), np.unique(a))
        pe, pa = np.array([(e == c).mean() for c in cats]), np.array([(a == c).mean() for c in cats])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        pe, pa = np.histogram(e, edges)[0] / len(e), np.histogram(a, edges)[0] / len(a)
    pe, pa = np.clip(pe, 1e-4, None), np.clip(pa, 1e-4, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def train(frames):
    data = np.vstack([f[FEATURES].to_numpy() for f in frames]), np.concatenate([f["is_fraud"].to_numpy() for f in frames])
    n = len(data[1])
    cut = int(n * 0.8)
    model = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, class_weight="balanced", random_state=0)
    model.fit(data[0][:cut], data[1][:cut])
    pv, yv = model.predict_proba(data[0][cut:])[:, 1], data[1][cut:]
    grid = np.linspace(0.05, 0.95, 91)
    t = grid[int(np.argmin([COST_FN * ((pv < g) & (yv == 1)).sum() + COST_FP * (pv >= g).sum() for g in grid]))]
    baseline = {"features": frames[-1][FEATURES].to_numpy(), "pr_auc": float(average_precision_score(yv, pv))}
    return model, float(t), baseline


def run(policy: str, data: dict) -> dict:
    model, t, base = train([data[0]])
    last_retrain, timeline, loss_total, retrains = 0, [], 0.0, 0
    for m in range(1, MONTHS + 1):
        df = data[m]
        X, y = df[FEATURES].to_numpy(), df["is_fraud"].to_numpy()
        p = model.predict_proba(X)[:, 1]
        fn, fp = int(((p < t) & (y == 1)).sum()), int((p >= t).sum())
        loss = COST_FN * fn + COST_FP * fp
        loss_total += loss
        drift = max(psi(base["features"][:, i], X[:, i]) for i in range(len(FEATURES)))
        # model quality: last month's labels arrive now
        quality = None
        if m >= 2:
            prev = data[m - 1]
            quality = float(average_precision_score(prev["is_fraud"], model.predict_proba(prev[FEATURES].to_numpy())[:, 1]))
        drift_alarm = drift > PSI_ALARM
        quality_alarm = quality is not None and quality < base["pr_auc"] * (1 - QUALITY_DROP_ALARM)
        action = ""
        if policy == "monthly" or (policy == "triggered" and (drift_alarm or quality_alarm) and m - last_retrain >= COOLDOWN):
            labelled = [data[k] for k in range(max(0, m - 2), m)]    # only months whose labels have arrived
            model, t, base = train(labelled)
            last_retrain, retrains = m, retrains + 1
            action = f"retrain on months {max(0, m - 2)}-{m - 1}"
        timeline.append({"month": m, "missed_fraud": fn, "reviews": fp, "loss_usd": round(loss), "max_psi": round(drift, 3),
                         "pr_auc_last_month": None if quality is None else round(quality, 3),
                         "alarms": ",".join(a for a, on in (("drift", drift_alarm), ("quality", quality_alarm)) if on) or "-",
                         "action": action or "-"})
    ops = retrains * RETRAIN_COST + (MONITORING_COST * MONTHS if policy == "triggered" else 0)
    return {"policy": policy, "fraud_and_review_loss": round(loss_total), "retrains": retrains, "retrain_and_monitoring_cost": round(ops),
            "total_cost": round(loss_total + ops), "timeline": timeline}


def main():
    data = {m: month(m) for m in range(MONTHS + 1)}
    results = [run(p, data) for p in ("never", "monthly", "triggered")]
    print("12 months of operations (15,000 transactions a month):")
    table([{k: v for k, v in r.items() if k != "timeline"} for r in results],
          ["policy", "fraud_and_review_loss", "retrains", "retrain_and_monitoring_cost", "total_cost"], floatfmt=".0f")
    print("\ntriggered policy, month by month (CloudWatch alarm states from Model Monitor metrics):")
    table(results[2]["timeline"], ["month", "max_psi", "pr_auc_last_month", "alarms", "action", "missed_fraud", "reviews", "loss_usd"])
    best = min(results, key=lambda r: r["total_cost"])
    never = results[0]
    print(f"\nlowest total cost: {best['policy']} (${best['total_cost']:,}); never retraining costs ${never['total_cost'] - best['total_cost']:,} more.")
    sensitivity = []
    for cost in (250, 2000, 5000, 10000):
        totals = {r["policy"]: r["fraud_and_review_loss"] + r["retrains"] * cost + (MONITORING_COST * MONTHS if r["policy"] == "triggered" else 0)
                  for r in results}
        sensitivity.append({"cost_per_retrain": cost, **{k: round(v) for k, v in totals.items()}, "cheapest": min(totals, key=totals.get)})
    print("\nwhich policy wins depends on what a retrain really costs (jobs + review + release + risk):")
    table(sensitivity, ["cost_per_retrain", "never", "monthly", "triggered", "cheapest"], floatfmt=".0f")
    print("Note the label delay: the quality alarm can only fire a month after the damage starts, so the drift alarm is the early warning.")
    write_json(out("operations.json"), {"policies": results, "sensitivity": sensitivity})


if __name__ == "__main__":
    main()
