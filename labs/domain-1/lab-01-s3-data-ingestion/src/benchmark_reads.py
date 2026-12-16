"""Step 3 - compare bytes read and time for three access patterns."""
import time

import pyarrow.dataset as ds

from aws_ml_course.labkit import heading, out, table, write_json

root = out("parquet", "churn")
dataset = ds.dataset(str(root), format="parquet", partitioning="hive")
all_files = {f: __import__("os").path.getsize(f) for f in dataset.files}


def measure(name, columns=None, filt=None, repeat=5):
    start = time.perf_counter()
    for _ in range(repeat):
        tbl = dataset.to_table(columns=columns, filter=filt)
    elapsed = (time.perf_counter() - start) / repeat
    frags = list(dataset.get_fragments(filter=filt)) if filt is not None else list(dataset.get_fragments())
    files_bytes = sum(all_files[f.path] for f in frags)
    # column projection: approximate bytes as share of column chunks actually read
    if columns:
        import pyarrow.parquet as pq
        read = 0
        for f in frags:
            meta = pq.ParquetFile(f.path).metadata
            for rg in range(meta.num_row_groups):
                for c in range(meta.num_columns):
                    col = meta.row_group(rg).column(c)
                    if col.path_in_schema in columns:
                        read += col.total_compressed_size
        bytes_read = read
    else:
        bytes_read = files_bytes
    return {"pattern": name, "rows": tbl.num_rows, "files": len(frags), "bytes_read": bytes_read,
            "ms": round(elapsed * 1000, 2)}


latest = sorted({p.split("signup_month=")[1].split("/")[0] for p in all_files})[-1]
rows = [
    measure("full scan (SELECT *)"),
    measure("column projection (2 columns)", columns=["plan", "churned"]),
    measure(f"partition pruning (month = {latest})", filt=ds.field("signup_month") == latest),
    measure("projection + pruning", columns=["plan", "churned"], filt=ds.field("signup_month") == latest),
]
heading("Read benchmark (Athena bills by bytes scanned)")
table(rows)
write_json(out("read_benchmark.json"), rows)
full = rows[0]["bytes_read"]
print(f"\nprojection+pruning reads {100*rows[3]['bytes_read']/full:.1f}% of the bytes of a full scan")
