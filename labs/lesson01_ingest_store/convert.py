"""Step 2: convert the CSV into gzip CSV and into date-partitioned Parquet.

    python convert.py

Prints a size comparison so you can see what columnar storage and compression buy you.
"""
from __future__ import annotations

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from _paths import CSV_GZ_PATH, CSV_PATH, JSON_PATH, PARQUET_DIR, dir_size, human

# An explicit schema is the contract between producers and consumers.
# CSV has no types; Parquet stores these types in the file footer.
SCHEMA = pa.schema(
    [
        ("event_id", pa.int64()),
        ("customer_id", pa.int64()),
        ("event_ts", pa.timestamp("ms", tz="UTC")),  # Athena reads millisecond timestamps
        ("event_type", pa.string()),
        ("plan", pa.string()),
        ("region", pa.string()),
        ("device", pa.string()),
        ("session_minutes", pa.float64()),
        ("amount_usd", pa.float64()),
        ("event_date", pa.string()),  # becomes the partition key (a directory, not a column in the files)
    ]
)


def load_csv(path=CSV_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"event_date": "string"})
    df["event_ts"] = pd.to_datetime(df["event_ts"], utc=True)
    return df


def write_parquet(df: pd.DataFrame, out_dir=PARQUET_DIR) -> None:
    table = pa.Table.from_pandas(df, schema=SCHEMA, preserve_index=False, safe=False)
    pq.write_to_dataset(
        table,
        root_path=str(out_dir),
        partition_cols=["event_date"],     # Hive-style folders: event_date=2026-01-01/
        compression="snappy",              # fast, splittable-friendly default for analytics
        existing_data_behavior="delete_matching",
    )


def main() -> None:
    df = load_csv()

    CSV_GZ_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSV_GZ_PATH, index=False, compression="gzip")
    write_parquet(df)

    rows = [
        ("CSV (raw)", dir_size(CSV_PATH)),
        ("JSON Lines (raw)", dir_size(JSON_PATH)),
        ("CSV + gzip", dir_size(CSV_GZ_PATH)),
        ("Parquet + snappy, partitioned", dir_size(PARQUET_DIR)),
    ]
    base = rows[0][1]
    print(f"{'format':32} {'size':>12} {'vs CSV':>8}")
    for name, size in rows:
        print(f"{name:32} {human(size):>12} {size / base:>7.0%}")
    n_parts = len(list(PARQUET_DIR.glob("event_date=*")))
    print(f"\nParquet partitions written: {n_parts}")


if __name__ == "__main__":
    main()
