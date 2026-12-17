"""Validate capstone P1 outputs."""
import json
from pathlib import Path

from aws_ml_course.labkit import Checks

c = Checks("P1")
o = Path("output")
if c.file(o / "ingestion_report.json", "ingestion validator ran", hint="run step 2"):
    res = json.loads((o / "ingestion_report.json").read_text())["results"]
    bad = sorted(Path(r["key"]).name for r in res if not r["valid"])
    c.require(bad == ["events-partial.jsonl", "events-v2.jsonl"], "both broken deliveries quarantined, nothing else")
if c.file(o / "etl_report.json", "ETL job ran", hint="run step 3"):
    etl = json.loads((o / "etl_report.json").read_text())
    c.require(etl["duplicates_removed"] == 150 and etl["rows_out"] == 20000, "150 duplicates removed, 20,000 rows curated")
    c.require(etl["curated_bytes"] < 0.3 * etl["raw_bytes"], "curated Parquet under 30% of raw size")
    c.file(o / "athena_ddl.sql", "Athena DDL with partition projection written")
if c.file(o / "query_report.json", "curated table queried", hint="run step 3"):
    scans = json.loads((o / "query_report.json").read_text())["scans"]
    c.require(scans[1]["bytes"] < 0.2 * scans[0]["bytes"], "partition + column pruning reads < 20% of a full scan")
if c.file(o / "label_quality.json", "label quality analysed", hint="run step 4"):
    lq = json.loads((o / "label_quality.json").read_text())
    m = lq["methods"]
    best_single = max(v["accuracy"] for k, v in m.items() if k.startswith("ann_"))
    c.require(m["weighted_vote"]["accuracy"] >= m["majority_vote"]["accuracy"], "weighted vote at least as accurate as majority vote")
    c.require(m["majority_vote"]["accuracy"] > min(v["accuracy"] for k, v in m.items() if k.startswith("ann_")),
              "consolidation beats the weakest annotators")
    c.require(m["weighted_vote"]["accuracy"] >= best_single, "weighted vote matches or beats the best single annotator")
    c.require(0 < lq["sent_to_review"] < 0.2 * lq["items"], "fewer than 20% of items routed to expert review")
man = o / "processing/manifest.json"
if c.file(man, "processing job produced splits", hint="run step 5"):
    splits = json.loads(man.read_text())["splits"]
    c.require(set(splits) == {"train", "validation", "test"} and splits["train"]["rows"] > splits["test"]["rows"], "train/validation/test written")
    dq = json.loads((o / "processing/data_quality.json").read_text())
    c.require(dq["time_ordered"] and dq["id_overlap_train_test"] == 0, "time-ordered split with no ID overlap")
    first = (o / "processing/train/train.csv").read_text().splitlines()[0].split(",")
    c.require(first[0] in ("0", "1") and len(first) == 11, "XGBoost CSV format (label first, no header, 10 features)")
c.finish()
