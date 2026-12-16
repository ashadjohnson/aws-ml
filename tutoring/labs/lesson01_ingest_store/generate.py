"""Step 1: generate the raw StreamCo event log as CSV and JSON Lines.

    python generate.py --rows 1000000
"""
from __future__ import annotations

import argparse

from _paths import CSV_PATH, JSON_PATH, dir_size, human
from common.churn_data import generate_events


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = generate_events(n_rows=args.rows, seed=args.seed)
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

    # CSV: row-oriented text, no types, header row. What most source systems export.
    df.to_csv(CSV_PATH, index=False)
    # JSON Lines: one self-describing object per line. What APIs and Firehose usually deliver.
    df.to_json(JSON_PATH, orient="records", lines=True, date_format="iso")

    print(f"rows written : {len(df):,}")
    print(f"CSV          : {human(dir_size(CSV_PATH))}  {CSV_PATH}")
    print(f"JSON Lines   : {human(dir_size(JSON_PATH))}  {JSON_PATH}")


if __name__ == "__main__":
    main()
