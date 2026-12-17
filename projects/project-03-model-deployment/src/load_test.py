"""Load-test the local server: latency percentiles and throughput at several concurrency levels, plus the effect
of batching rows per request. The numbers size the endpoint and its auto scaling target in choose_deployment.py."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")   # one math thread per request thread, as model-server workers do

import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from common import FEATURES, test_rows
from serve_local import start_background

from aws_ml_course.labkit import out, table, write_json


def call(url: str, body: bytes) -> float:
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "text/csv", "Accept": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=10) as resp:
        resp.read()
        if resp.status != 200:
            raise RuntimeError(resp.status)
    return (time.perf_counter() - t0) * 1000


def run(url: str, bodies: list[bytes], concurrency: int, requests: int) -> dict:
    t0 = time.perf_counter()
    with ThreadPoolExecutor(concurrency) as pool:
        lat = np.array(list(pool.map(lambda i: call(url, bodies[i % len(bodies)]), range(requests))))
    wall = time.perf_counter() - t0
    return {"p50_ms": round(float(np.percentile(lat, 50)), 2), "p90_ms": round(float(np.percentile(lat, 90)), 2),
            "p99_ms": round(float(np.percentile(lat, 99)), 2), "rps": round(requests / wall, 1)}


def main():
    server = start_background()
    url = f"http://127.0.0.1:{server.server_port}/invocations"
    with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/ping") as r:
        assert r.status == 200
    rows = test_rows(2000)[FEATURES]
    singles = [rows.iloc[[i]].to_csv(header=False, index=False).encode() for i in range(200)]
    call(url, singles[0])                                  # warm-up (first request loads code paths)
    levels = []
    for c in (1, 4, 8, 16):
        r = run(url, singles, c, 400) | {"concurrency": c, "rows_per_request": 1}
        r["rows_per_s"] = r["rps"]
        levels.append(r)
    print("single-row requests:")
    table(levels, ["concurrency", "p50_ms", "p90_ms", "p99_ms", "rps"])
    batches = []
    for size in (1, 10, 100, 500):
        bodies = [rows.iloc[i:i + size].to_csv(header=False, index=False).encode() for i in range(0, 2000 - size + 1, size)][:50]
        r = run(url, bodies, 4, 200) | {"rows_per_request": size}
        r["rows_per_s"] = round(r["rps"] * size)
        batches.append(r)
    print("\nbatching (concurrency 4): more rows per request = far more rows per second, higher per-request latency")
    table(batches, ["rows_per_request", "p50_ms", "p99_ms", "rps", "rows_per_s"])
    server.shutdown()
    best = max(levels, key=lambda r: r["rps"])
    sla = [r for r in levels if r["p99_ms"] <= 100]
    sustainable = max(sla, key=lambda r: r["rps"]) if sla else levels[0]
    print(f"\npeak {best['rps']} req/s at concurrency {best['concurrency']}; "
          f"highest rate with p99 <= 100 ms: {sustainable['rps']} req/s (concurrency {sustainable['concurrency']})")
    print("Throughput stops growing past concurrency 1 because this server is ONE Python process (the GIL serialises "
          "predictions);\nmore clients only queue and raise latency. SageMaker's model server runs one worker per vCPU "
          "(SAGEMAKER_MODEL_SERVER_WORKERS) to use every core.")
    print("This laptop is not an ml.m5.large: rerun against the real endpoint (or SageMaker Inference Recommender) before sizing production.")
    write_json(out("load_test.json"), {"concurrency": levels, "batching": batches, "peak_rps": best["rps"],
                                       "sustainable_rps_p99_100ms": sustainable["rps"]})


if __name__ == "__main__":
    main()
