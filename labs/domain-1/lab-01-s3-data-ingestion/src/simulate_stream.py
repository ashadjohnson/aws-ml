"""Simulate Amazon Data Firehose buffering: flush when size OR time threshold is reached.

Events are written as JSON Lines under a time-partitioned prefix
(year=/month=/day=/hour=), exactly like Firehose's default S3 prefix scheme.
"""
import argparse
import json
from datetime import datetime, timedelta, timezone

import numpy as np

from aws_ml_course.labkit import heading, out, write_json

p = argparse.ArgumentParser()
p.add_argument("--buffer-seconds", type=int, default=300, help="Firehose buffering interval (60-900)")
p.add_argument("--buffer-mb", type=float, default=5.0, help="Firehose buffering size in MB (1-128)")
p.add_argument("--events-per-second", type=float, default=20.0)
p.add_argument("--duration-minutes", type=int, default=30)
p.add_argument("--tag", default="small")
a = p.parse_args()

rng = np.random.default_rng(1)
start = datetime(2026, 1, 15, 9, 0, tzinfo=timezone.utc)
base = out("stream", a.tag)
buffer, buffer_bytes, buffer_start, files, reasons = [], 0, start, [], {"size": 0, "time": 0}
limit = a.buffer_mb * 1024 * 1024


def flush(now, reason):
    global buffer, buffer_bytes, buffer_start
    if not buffer:
        return
    prefix = base / f"year={now:%Y}/month={now:%m}/day={now:%d}/hour={now:%H}"
    prefix.mkdir(parents=True, exist_ok=True)
    path = prefix / f"events-{now:%Y%m%d%H%M%S}-{len(files):05d}.jsonl"
    path.write_text("".join(buffer))
    files.append({"file": str(path), "records": len(buffer), "bytes": buffer_bytes, "reason": reason})
    reasons[reason] += 1
    buffer, buffer_bytes, buffer_start = [], 0, now


t = start
end = start + timedelta(minutes=a.duration_minutes)
step = timedelta(seconds=1)
event_id = 0
while t < end:
    rate = a.events_per_second * (1.6 if t.minute >= 15 else 1.0)   # traffic rises after 09:15
    for _ in range(rng.poisson(rate)):
        event = {"event_id": event_id, "ts": t.isoformat(), "customer_id": f"C{rng.integers(100000, 105000)}",
                 "action": str(rng.choice(["login", "play", "pause", "search", "logout"])),
                 "duration_s": round(float(rng.exponential(30)), 2), "payload": "x" * int(rng.integers(20, 120))}
        line = json.dumps(event) + "\n"
        buffer.append(line)
        buffer_bytes += len(line)
        event_id += 1
        if buffer_bytes >= limit:
            flush(t, "size")
    if (t - buffer_start).total_seconds() >= a.buffer_seconds:
        flush(t, "time")
    t += step
flush(t, "time")

sizes = [f["bytes"] for f in files]
summary = {"buffer_seconds": a.buffer_seconds, "buffer_mb": a.buffer_mb, "events": event_id,
           "files": len(files), "flush_reasons": reasons,
           "avg_file_kb": round(sum(sizes) / len(sizes) / 1024, 1), "max_file_kb": round(max(sizes) / 1024, 1)}
write_json(out(f"stream_summary_{a.tag}.json"), summary)
heading(f"Firehose simulation ({a.tag}: {a.buffer_seconds}s / {a.buffer_mb} MB)")
for k, v in summary.items():
    print(f"{k:>15}: {v}")
print("Smaller buffers = lower latency to S3 but more, smaller objects (more PUT requests, slower scans).")
