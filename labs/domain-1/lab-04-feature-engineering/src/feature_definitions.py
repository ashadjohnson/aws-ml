"""Step 4 - SageMaker Feature Store feature definitions from the engineered DataFrame."""
import pandas as pd

from aws_ml_course.labkit import heading, out, table, write_json
from features import ENGINEERED, add_features, load


def feature_type(dtype) -> str:
    if pd.api.types.is_integer_dtype(dtype):
        return "Integral"
    if pd.api.types.is_float_dtype(dtype):
        return "Fractional"
    return "String"     # Feature Store has three types; timestamps are stored as String or Fractional


df = add_features(load())
cols = ["customer_id", "tenure_months", "plan", "monthly_fee", "support_calls", "region", "channel"] + ENGINEERED
frame = df[cols].copy()
frame["event_time"] = pd.Timestamp("2025-06-30T00:00:00Z").timestamp()
definitions = [{"FeatureName": c, "FeatureType": feature_type(frame[c].dtype)} for c in frame.columns]
spec = {"FeatureGroupName": "<prefix>-d1l06-customers", "RecordIdentifierFeatureName": "customer_id",
        "EventTimeFeatureName": "event_time", "FeatureDefinitions": definitions,
        "OnlineStoreConfig": {"EnableOnlineStore": True}}
write_json(out("feature_definitions.json"), spec)
frame.head(50).to_csv(out("feature_sample.csv"), index=False)
heading("Feature definitions (CreateFeatureGroup request body)")
table(definitions)
