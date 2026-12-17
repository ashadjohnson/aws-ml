"""Label quality: five annotators label 600 transactions as fraud / not fraud (as in a Ground Truth job).

Compares a single annotator, majority vote, and accuracy-weighted voting (weights learned from a 100-item
gold set reviewed by an expert), measures agreement with Cohen's kappa, and routes disagreements to
human review (the role Amazon A2I or a Ground Truth verification job plays).
"""
import math

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from aws_ml_course.labkit import out, table, write_json

# (recall on fraud, accuracy on legit): three careful annotators and two careless ones
ANNOTATORS = {"ann_a": (0.90, 0.94), "ann_b": (0.86, 0.93), "ann_c": (0.84, 0.91), "ann_d": (0.55, 0.72), "ann_e": (0.50, 0.75)}


def cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    po = float(np.mean(a == b))
    pe = sum(float(np.mean(a == k)) * float(np.mean(b == k)) for k in (0, 1))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main():
    df = ds.dataset("output/s3/local-bucket/curated/transactions", format="parquet", partitioning="hive").to_table().to_pandas()
    rng = np.random.default_rng(42)
    fraud = df[df.is_fraud == 1].sample(150, random_state=1)
    legit = df[df.is_fraud == 0].sample(450, random_state=1)
    items = pd.concat([fraud, legit]).sample(frac=1, random_state=3).reset_index(drop=True)
    truth = items["is_fraud"].to_numpy()
    labels = {}
    for name, (recall, spec) in ANNOTATORS.items():
        r = rng.random(len(items))
        labels[name] = np.where(truth == 1, (r < recall).astype(int), (r >= spec).astype(int))
    gold = np.zeros(len(items), dtype=bool)
    gold[:100] = True                                   # expert-reviewed subset with known labels
    acc = {n: float(np.mean(l[gold] == truth[gold])) for n, l in labels.items()}
    weights = {n: math.log(max(a, 1e-3) / max(1 - a, 1e-3)) for n, a in acc.items()}
    stack = np.vstack(list(labels.values()))
    majority = (stack.sum(axis=0) * 2 > len(labels)).astype(int)
    score = sum(weights[n] * (2 * l - 1) for n, l in labels.items())
    weighted = (score > 0).astype(int)
    eval_mask = ~gold
    def metrics(pred):
        p, t = pred[eval_mask], truth[eval_mask]
        tp = int(((p == 1) & (t == 1)).sum())
        return {"accuracy": round(float(np.mean(p == t)), 4), "fraud_recall": round(tp / max(int((t == 1).sum()), 1), 4),
                "fraud_precision": round(tp / max(int((p == 1).sum()), 1), 4)}
    results = {name: metrics(l) for name, l in labels.items()}
    results["majority_vote"] = metrics(majority)
    results["weighted_vote"] = metrics(weighted)
    rows = [{"method": k, **v} for k, v in results.items()]
    print("Label accuracy on the 500 non-gold items:")
    table(rows, ["method", "accuracy", "fraud_recall", "fraud_precision"], floatfmt=".3f")
    names = list(labels)
    kappas = {f"{a}~{b}": round(cohen_kappa(labels[a], labels[b]), 3) for i, a in enumerate(names) for b in names[i + 1:]}
    print("\nCohen's kappa (agreement beyond chance; > 0.8 strong, < 0.4 weak):")
    for pair, k in kappas.items():
        print(f"  {pair:<12} {k}")
    print("\nAnnotator accuracy on the gold set -> vote weight:")
    for n in names:
        print(f"  {n}: accuracy {acc[n]:.2f} -> weight {weights[n]:.2f}")
    margin = np.abs(score)
    review_margin = 0.25 * sum(weights.values())            # weighted vote is within 25% of the total weight
    disagree = (margin < review_margin) & eval_mask
    items_out = items[["transaction_id"]].assign(label=weighted, needs_review=disagree.astype(int), gold=gold.astype(int),
                                                 **{n: l for n, l in labels.items()})
    items_out.to_csv(out("consolidated_labels.csv"), index=False)
    write_json(out("label_quality.json"), {"methods": results, "kappa": kappas, "gold_accuracy": acc, "weights": weights,
                                          "sent_to_review": int(disagree.sum()), "review_margin": review_margin, "items": len(items)})
    wrong_after = int(((weighted != truth) & eval_mask).sum())
    caught = int(((weighted != truth) & disagree).sum())
    print(f"\n{int(disagree.sum())} low-margin items routed to expert review; they contain {caught} of the "
          f"{wrong_after} remaining label errors (output/consolidated_labels.csv)")


if __name__ == "__main__":
    main()
