"""Step 4 - customer segmentation with k-means; pick k by silhouette."""
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from aws_ml_course.datasets import make_churn
from aws_ml_course.labkit import heading, out, table, write_json

df = make_churn(n=3000, seed=4, dirty=False)
X = StandardScaler().fit_transform(df[["tenure_months", "monthly_fee", "usage_hours", "support_calls"]])
rows = []
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    rows.append({"k": k, "inertia": round(km.inertia_, 1), "silhouette": round(silhouette_score(X, km.labels_), 4)})
best = max(rows, key=lambda r: r["silhouette"])
heading("k-means (features scaled first - k-means uses Euclidean distance)")
table(rows)
print(f"\nhighest silhouette at k={best['k']}. Inertia always falls with k (elbow method needs judgment).")
km = KMeans(n_clusters=best["k"], n_init=10, random_state=0).fit(X)
df["cluster"] = km.labels_
print("\ncluster profiles:\n", df.groupby("cluster")[["tenure_months", "monthly_fee", "usage_hours", "support_calls",
                                                       "churned"]].mean().round(2).to_string())
write_json(out("clustering.json"), {"rows": rows, "best_k": best["k"]})
