"""Step 2 - filter (mutual information), embedded (L1) and wrapper-like (permutation) selection."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aws_ml_course.labkit import heading, logistic_regression, out, table, write_json
from features import ENGINEERED, RAW_NUMERIC, add_features, load, time_split

df = add_features(load())
rng = np.random.default_rng(0)
df["noise_1"], df["noise_2"] = rng.normal(size=len(df)), rng.normal(size=len(df))   # should be dropped
cols = RAW_NUMERIC + ENGINEERED + ["noise_1", "noise_2"]
train, test = time_split(df)
imp = SimpleImputer(strategy="median").fit(train[cols])
Xtr, Xte = pd.DataFrame(imp.transform(train[cols]), columns=cols), pd.DataFrame(imp.transform(test[cols]), columns=cols)
ytr, yte = train.churned.to_numpy(), test.churned.to_numpy()

mi = pd.Series(mutual_info_classif(Xtr, ytr, random_state=0), index=cols)
l1 = make_pipeline(StandardScaler(), logistic_regression(C=0.05, l1=True)).fit(Xtr, ytr)
coef = pd.Series(np.abs(l1[-1].coef_[0]), index=cols)
rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=20, random_state=0, n_jobs=-1).fit(Xtr, ytr)
perm = permutation_importance(rf, Xte, yte, scoring="roc_auc", n_repeats=5, random_state=0)
perm_s = pd.Series(perm.importances_mean, index=cols)

ranking = pd.DataFrame({"mutual_info": mi, "l1_abs_coef": coef, "permutation_auc_drop": perm_s})
ranking["votes"] = (ranking.mutual_info > 0.002).astype(int) + (ranking.l1_abs_coef > 0).astype(int) + \
                   (ranking.permutation_auc_drop > 0.001).astype(int)
ranking = ranking.sort_values(["votes", "permutation_auc_drop"], ascending=False)
heading("Feature ranking (computed on TRAIN; permutation on held-out data)")
table([{"feature": i, **{k: float(v) for k, v in r.items()}} for i, r in ranking.iterrows()], floatfmt=".4f")
selected = ranking[ranking.votes >= 2].index.tolist()


def auc(features):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xtr[features], ytr)
    return round(roc_auc_score(yte, m.predict_proba(Xte[features])[:, 1]), 4)


result = {"selected": selected, "dropped": [c for c in cols if c not in selected],
          "auc_all": auc(cols), "auc_selected": auc(selected)}
print(f"\nselected ({len(selected)}): {selected}\nAUC all={result['auc_all']} selected={result['auc_selected']}")
write_json(out("selection.json"), result | {"ranking": ranking.reset_index(names="feature").to_dict("records")})
