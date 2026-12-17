"""Athena-style queries on the curated table, showing partition pruning and column projection.

Locally pyarrow.dataset plays Athena: a filter on the partition column skips whole folders and selecting
columns reads only those column chunks. Bytes read approximate what Athena would bill.
"""
import pyarrow.dataset as ds

from aws_ml_course.labkit import table, write_json

PATH = "output/s3/local-bucket/curated/transactions"


def bytes_for(dataset, columns, flt):
    frags = list(dataset.get_fragments(filter=flt))
    total = 0
    for f in frags:
        md = f.metadata
        for rg in range(md.num_row_groups):
            for ci in range(md.num_columns):
                col = md.row_group(rg).column(ci)
                if columns is None or col.path_in_schema in columns:
                    total += col.total_compressed_size
    return len(frags), total


def main():
    dataset = ds.dataset(PATH, format="parquet", partitioning="hive")
    queries = [
        ("SELECT * (full scan)", None, None),
        ("SELECT amount, is_fraud WHERE month = '2025-07'", ["amount", "is_fraud"], ds.field("month") == "2025-07"),
        ("SELECT merchant_category, is_fraud (all months)", ["merchant_category", "is_fraud"], None),
    ]
    rows, full = [], None
    for sql, cols, flt in queries:
        files, nbytes = bytes_for(dataset, cols, flt)
        full = full or nbytes
        rows.append({"query": sql, "files": files, "bytes": nbytes, "of full scan": f"{nbytes / full:.1%}"})
    table(rows, ["query", "files", "bytes", "of full scan"])
    t = dataset.to_table(columns=["merchant_category", "is_fraud"])
    by = t.group_by("merchant_category").aggregate([("is_fraud", "mean"), ("is_fraud", "count")])
    fraud = sorted(({"merchant": m, "fraud_rate": round(r, 4), "rows": n} for m, r, n in
                    zip(by["merchant_category"].to_pylist(), by["is_fraud_mean"].to_pylist(), by["is_fraud_count"].to_pylist())),
                   key=lambda r: -r["fraud_rate"])
    print()
    table(fraud, ["merchant", "fraud_rate", "rows"])
    write_json("output/query_report.json", {"scans": rows, "fraud_by_merchant": fraud})


if __name__ == "__main__":
    main()
