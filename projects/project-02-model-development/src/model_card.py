"""Write a model card and register the model version (local registry with SageMaker Model Registry semantics)."""
import json
from datetime import datetime, timezone

from aws_ml_course.labkit import out, read_json, write_json
from common import COST_FN, COST_FP, data_hash, runs


def main():
    ev = read_json("output/evaluation.json")
    manifest = json.loads(open("output/data/manifest.json").read())
    tuning = [r for r in runs() if r["stage"] == "tuning"]
    t = ev["test_at_threshold"]
    card = f"""# Model card: card-fraud-detector

**Status:** PendingManualApproval  ·  **Created:** {datetime.now(timezone.utc):%Y-%m-%d}  ·  **Data hash:** {data_hash()}

## Intended use
Rank card transactions by fraud risk and send those above the threshold ({ev['threshold']}) to a human review queue.
Not intended for automatic card blocking without review.

## Training data
Capstone 1 curated transactions, time-based split:
{chr(10).join(f"- {k}: {v['rows']} rows, fraud rate {v['fraud_rate']:.2%}, {v['from'][:10]} to {v['to'][:10]}" for k, v in manifest['splits'].items())}

## Model
HistGradientBoostingClassifier, parameters selected by {len(tuning)} random-search trials on validation PR-AUC:
`{json.dumps(ev['params'])}`

## Performance (test split, evaluated once)
| Metric | Value |
|---|---|
| PR-AUC | {ev['test']['pr_auc']} |
| ROC-AUC | {ev['test']['roc_auc']} |
| Brier score | {ev['test']['brier']} |
| Recall at threshold | {t['recall']} |
| Precision at threshold | {t['precision']} |
| Business cost at threshold (FN ${COST_FN:.0f}, FP ${COST_FP:.0f}) | ${t['cost']:,.0f} (flag nothing: ${ev['flag_nothing_cost']:,.0f}) |

## Explainability
Top features by permutation importance: {", ".join(f"{i['feature']} ({i['pr_auc_drop']})" for i in ev['importance'][:4])}.

## Subgroups and fairness considerations
{chr(10).join(f"- {g['group']}: flag rate {g['flag_rate']:.1%}, recall {g['recall']:.1%} ({g['rows']} rows)" for g in ev['subgroups'])}

Recall is lower for online merchants; review whether additional online-specific features are needed before approval.

## Limitations
- Probabilities are not calibrated (class weighting inflates them); use them for ranking or calibrate before reading them as probabilities.
- The test set contains about {round(manifest['splits']['test']['rows'] * manifest['splits']['test']['fraud_rate'])} frauds; metrics have wide confidence intervals.
- Synthetic data generated for the course.
"""
    out("model_card.md").write_text(card)
    reg_path = out("registry.json")
    reg = json.loads(reg_path.read_text()) if reg_path.exists() else {"ModelPackageGroupName": "card-fraud-detector", "versions": []}
    version = len(reg["versions"]) + 1
    reg["versions"].append({"version": version, "status": "PendingManualApproval", "artifact": "output/model/model.joblib",
                            "metrics": ev["test"], "threshold": ev["threshold"], "data_hash": data_hash(),
                            "model_card": "output/model_card.md", "created": datetime.now(timezone.utc).isoformat()})
    write_json(reg_path, reg)
    print(card)
    print(f"registered card-fraud-detector version {version} (PendingManualApproval) in output/registry.json")


if __name__ == "__main__":
    main()
