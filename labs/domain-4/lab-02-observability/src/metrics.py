"""Turn EMF log lines into 5-minute metrics: request count, p50/p99 latency, error rate (what CloudWatch
extracts automatically from EMF). Writes output/metrics.json."""
import numpy as np

from logs import read_records
from aws_ml_course.labkit import table, write_json

BIN_MIN = 5


def main():
    recs = read_records()
    start = recs[0]["@timestamp"].replace(second=0, microsecond=0)
    bins: dict[int, list] = {}
    for r in recs:
        b = int((r["@timestamp"] - start).total_seconds() // (BIN_MIN * 60))
        bins.setdefault(b, []).append(r)
    series = []
    for b in sorted(bins):
        rs = bins[b]
        lat = np.array([r["LatencyMs"] for r in rs])
        versions = sorted({r["ModelVersion"] for r in rs})
        series.append({"bin": b, "time": (start.timestamp() + b * BIN_MIN * 60), "label": f"+{b * BIN_MIN:03d}m",
                       "requests": len(rs), "p50_ms": float(np.percentile(lat, 50)), "p99_ms": float(np.percentile(lat, 99)),
                       "error_rate": sum(r["Error"] for r in rs) / len(rs), "versions": ",".join(versions)})
    write_json("output/metrics.json", {"bin_minutes": BIN_MIN, "start": start.isoformat(), "series": series})
    show = [s for s in series if s["bin"] % 3 == 0 or 17 <= s["bin"] <= 21]
    table([{**s, "error_rate": f"{s['error_rate']:.1%}"} for s in show],
          ["label", "requests", "p50_ms", "p99_ms", "error_rate", "versions"], floatfmt=".0f")
    print(f"\n{len(series)} bins of {BIN_MIN} minutes written to output/metrics.json (table shows every third bin "
          "plus the deployment window)")


if __name__ == "__main__":
    main()
