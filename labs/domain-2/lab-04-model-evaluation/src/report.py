"""Write output/evaluation.json."""
from aws_ml_course.labkit import heading, out, read_json, write_json

report = {"classification_metrics": read_json("output/metrics_scratch.json"), "imbalance": read_json("output/imbalance.json"),
          "threshold": read_json("output/threshold.json"), "regression": read_json("output/regression.json"),
          **read_json("output/explain_bias.json")}
write_json(out("evaluation.json"), report)
heading("Evaluation report")
print("wrote output/evaluation.json")
