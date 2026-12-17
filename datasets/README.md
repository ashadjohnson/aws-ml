# Datasets

All course data is synthetic and generated deterministically by `aws_ml_course.datasets`; nothing here comes from
real people or real transactions.

```bash
uv run aws-ml-course datasets        # writes datasets/generated/ (git-ignored)
```

| File | Used by | Description |
|---|---|---|
| `churn.csv` | Domain 1-3 labs | Subscription customers with deliberate quality issues (missing values, duplicates, outliers) |
| `churn_drifted.csv` | D4 labs | The same population after a distribution shift, without quality issues |
| `transactions.csv` | D1 labs, capstones P1-P5 | Card transactions with ~2% fraud (imbalanced classification) |
| `house_prices.csv` | D2 labs | A regression dataset |
| `sensors.csv` | D1/D4 labs | Time series from 20 devices |
| `support_docs.jsonl` | D1-L10-LAB | Short support documents for RAG chunking and retrieval evaluation |

Labs generate what they need themselves, so running this command is optional.
