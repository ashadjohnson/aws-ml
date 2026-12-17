"""Step 4a - monthly cost for one traffic profile under each option. Prices are inputs: check AWS pricing."""
import argparse

from aws_ml_course.labkit import heading, out, table, write_json

ap = argparse.ArgumentParser()
ap.add_argument("--requests-per-day", type=int, default=20_000)
ap.add_argument("--avg-ms", type=float, default=120)
ap.add_argument("--instance-hourly", type=float, default=0.115, help="e.g. ml.m5.large on-demand (us-east-1)")
ap.add_argument("--serverless-gb-second", type=float, default=0.00002, help="serverless compute price per GB-second")
ap.add_argument("--serverless-memory-gb", type=float, default=2)
a = ap.parse_args()
HOURS, DAYS = 730, 30.4
req_month = a.requests_per_day * DAYS
rows = [
    {"option": "real-time, 2 instances (multi-AZ)", "monthly_usd": round(a.instance_hourly * 2 * HOURS, 2),
     "note": "always on; best latency"},
    {"option": "real-time, 1 instance", "monthly_usd": round(a.instance_hourly * HOURS, 2), "note": "no AZ redundancy"},
    {"option": "serverless", "monthly_usd": round(req_month * a.avg_ms / 1000 * a.serverless_memory_gb * a.serverless_gb_second, 2),
     "note": "pay per use; cold starts"},
    {"option": "async, scale to zero (busy 4 h/day)", "monthly_usd": round(a.instance_hourly * 4 * DAYS, 2),
     "note": "queue + S3 I/O; minutes of latency"},
    {"option": "batch transform (1 h/day job)", "monthly_usd": round(a.instance_hourly * 1 * DAYS, 2),
     "note": "no endpoint; results once a day"},
]
heading(f"Monthly cost for {a.requests_per_day:,} requests/day at {a.avg_ms:.0f} ms (inputs are placeholders)")
table(rows, floatfmt=".2f")
write_json(out("cost_estimates.json"), {"inputs": vars(a), "rows": rows})
