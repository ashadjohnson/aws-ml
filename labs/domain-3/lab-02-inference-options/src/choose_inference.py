"""Step 1 - the inference-option decision table as code, checked against 12 scenarios."""
from dataclasses import dataclass

from aws_ml_course.labkit import heading, table, write_json


@dataclass
class Workload:
    payload_mb: float
    latency_s: float            # how long the caller can wait for a response
    processing_s: float         # model time per request
    requests_per_day: int
    needs_gpu: bool = False
    whole_dataset_offline: bool = False
    tolerates_cold_start: bool = True
    steady_traffic: bool = False


def choose(w: Workload) -> str:
    if w.whole_dataset_offline:
        return "batch transform"
    if w.payload_mb > 6 or w.processing_s > 60 or w.latency_s > 60:
        return "asynchronous" if w.payload_mb <= 1024 and w.processing_s <= 3600 else "batch transform"
    if w.needs_gpu or not w.tolerates_cold_start or w.steady_traffic:
        return "real-time"
    if w.payload_mb <= 4 and w.requests_per_day < 50_000:
        return "serverless"
    return "real-time"


SCENARIOS = [
    ("Score 40M customers every night into S3", Workload(0.01, 86400, 0.01, 1, whole_dataset_offline=True), "batch transform"),
    ("Fraud check at checkout, < 100 ms, steady 300 TPS", Workload(0.002, 0.1, 0.02, 26_000_000, steady_traffic=True), "real-time"),
    ("Internal tool, 200 requests/day, cold start OK", Workload(0.01, 5, 0.1, 200), "serverless"),
    ("Transcribe 300 MB audio files, results within 20 minutes", Workload(300, 1200, 600, 2000), "asynchronous"),
    ("Image segmentation, 15 MB images, 45 s per image", Workload(15, 600, 45, 5000), "asynchronous"),
    ("LLM chat with streaming tokens on GPU", Workload(0.05, 2, 8, 100_000, needs_gpu=True), "real-time"),
    ("Dev/test endpoint used a few hours a week", Workload(0.1, 10, 0.2, 50), "serverless"),
    ("Monthly re-scoring of a 2 TB data lake", Workload(0.01, 86400 * 3, 0.01, 1, whole_dataset_offline=True), "batch transform"),
    ("Spiky API, 1,000 requests/day, needs p99 < 200 ms always", Workload(0.01, 0.2, 0.03, 1000, tolerates_cold_start=False), "real-time"),
    ("Document OCR taking 5 minutes per PDF (20 MB)", Workload(20, 3600, 300, 800), "asynchronous"),
    ("Recommendation API, 5 MB payloads, 2M requests/day", Workload(5, 0.5, 0.05, 2_000_000), "real-time"),
    ("Small 3 MB payload, 30 s model, 100 requests/day", Workload(3, 40, 30, 100), "serverless"),
]
rows, passed = [], 0
for desc, w, expected in SCENARIOS:
    got = choose(w)
    passed += got == expected
    rows.append({"scenario": desc, "expected": expected, "chosen": got, "ok": "yes" if got == expected else "NO"})
heading("Inference option decisions")
table(rows)
print(f"\n{passed}/{len(SCENARIOS)} scenarios match. Limits: real-time payload < 6 MB and 60 s; serverless 4 MB, 60 s, "
      "no GPU; async 1 GB and 1 hour; batch for whole datasets.")
write_json("output/decision_tests.json", {"passed": passed, "total": len(SCENARIOS), "rows": rows})
