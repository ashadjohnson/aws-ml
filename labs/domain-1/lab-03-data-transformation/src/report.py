"""Combine everything into output/quality_report.json."""
from aws_ml_course.labkit import heading, out, read_json, write_json

report = {
    "profile": {k: v for k, v in read_json("output/profile.json").items() if k != "columns"},
    "raw_validation_failed_rules": [r["rule"] for r in read_json("output/validation_raw.json")["results"] if not r["passed"]],
    "clean_validation_failed_rules": [r["rule"] for r in read_json("output/validation_clean.json")["results"] if not r["passed"]],
    "cleaning_stats": read_json("output/cleaning_stats.json"),
    "outlier_detectors": read_json("output/outliers.json"),
}
write_json(out("quality_report.json"), report)
heading("Quality report")
print(f"raw failures: {report['raw_validation_failed_rules']}")
print(f"clean failures: {report['clean_validation_failed_rules'] or 'none'}")
print("wrote output/quality_report.json")
