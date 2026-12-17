"""Step 3a - target leakage from a future-derived aggregate vs a point-in-time correct feature."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from aws_ml_course.labkit import heading, out, table, write_json
from features import load

df = load()
rng = np.random.default_rng(5)
snapshot = pd.Timestamp("2025-06-30")
labels = df[["customer_id", "churned", "tenure_months", "support_calls"]].copy()
labels["snapshot_time"] = snapshot

# Support-ticket events: history before the snapshot follows support_calls; customers who churn
# open cancellation tickets AFTER the snapshot - information unavailable at prediction time.
events = []
for row in labels.itertuples():
    for _ in range(row.support_calls):
        events.append((row.customer_id, snapshot - pd.Timedelta(days=int(rng.integers(1, 365)))))
    for _ in range(rng.poisson(2.5 if row.churned else 0.2)):
        events.append((row.customer_id, snapshot + pd.Timedelta(days=int(rng.integers(1, 90)))))
tickets = pd.DataFrame(events, columns=["customer_id", "ticket_time"]).sort_values("ticket_time")
tickets["tickets_to_date"] = tickets.groupby("customer_id").cumcount() + 1

leaky = tickets.groupby("customer_id").size().rename("tickets_all_time")            # uses the future
pit = pd.merge_asof(labels.sort_values("snapshot_time"), tickets[["customer_id", "ticket_time", "tickets_to_date"]],
                    left_on="snapshot_time", right_on="ticket_time", by="customer_id", direction="backward")
data = pit.drop(columns="ticket_time").merge(leaky, on="customer_id", how="left").fillna(
    {"tickets_to_date": 0, "tickets_all_time": 0})

tr, te = train_test_split(data, test_size=0.3, random_state=0, stratify=data.churned)
rows = []
for name, cols in [("tenure only", ["tenure_months"]),
                   ("+ tickets_to_date (point-in-time)", ["tenure_months", "tickets_to_date"]),
                   ("+ tickets_all_time (LEAKY)", ["tenure_months", "tickets_all_time"])]:
    m = LogisticRegression(max_iter=1000).fit(tr[cols], tr.churned)
    rows.append({"features": name, "test_auc": round(roc_auc_score(te.churned, m.predict_proba(te[cols])[:, 1]), 4)})
heading("Leakage demo")
table(rows)
print("\nThe leaky feature counts tickets opened after the snapshot (often cancellation requests),"
      "\nso validation AUC is inflated and the model would fail in production."
      "\nmerge_asof(..., direction='backward') only joins events at or before each label's snapshot_time.")
write_json(out("leakage.json"), rows)
