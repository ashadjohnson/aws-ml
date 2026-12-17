"""Step 5 - combine results into output/model_comparison.json."""
from aws_ml_course.labkit import heading, out, read_json, write_json

cv = read_json("output/cv_results.json")
best = max((r for r in cv if not r["model"].startswith("baseline")), key=lambda r: r["roc_auc"])
report = {"problem_types": read_json("output/problem_types.json"), "cross_validation": cv,
          "best_model": best["model"], "depth_curve": read_json("output/depth_curve.json"),
          "clustering": read_json("output/clustering.json")}
write_json(out("model_comparison.json"), report)
heading("Summary")
print(f"best model by CV ROC AUC: {best['model']} ({best['roc_auc']})")
print("wrote output/model_comparison.json")
