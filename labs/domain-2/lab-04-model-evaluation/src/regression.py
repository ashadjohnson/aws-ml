"""Step 5 - regression metrics on house prices."""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from aws_ml_course.datasets import make_house_prices
from aws_ml_course.labkit import heading, out, table, write_json

df = make_house_prices()
X = pd.get_dummies(df.drop(columns="price"), columns=["neighborhood"], dtype=float)
Xtr, Xte, ytr, yte = train_test_split(X, df.price, test_size=0.25, random_state=0)
rows = []
for name, m in {"mean baseline": DummyRegressor(), "linear regression": LinearRegression(),
                "gradient boosting": HistGradientBoostingRegressor(random_state=0)}.items():
    p = m.fit(Xtr, ytr).predict(Xte)
    rows.append({"model": name, "MAE": round(mean_absolute_error(yte, p)), "RMSE": round(float(np.sqrt(mean_squared_error(yte, p)))),
                 "R2": round(r2_score(yte, p), 4), "MAPE_%": round(float(np.mean(np.abs((yte - p) / yte)) * 100), 2)})
heading("House price regression")
table(rows)
print("\nRMSE >= MAE always; a large gap means a few big errors. R2 = 1 - SSE/SST (0 = mean baseline).")
write_json(out("regression.json"), rows)
