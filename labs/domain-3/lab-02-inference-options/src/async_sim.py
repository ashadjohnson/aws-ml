"""Step 3 - asynchronous inference: S3-like inbox -> queue -> worker -> outbox + SNS-like notifications."""
import json
import shutil
from collections import deque

import pandas as pd

from aws_ml_course.labkit import heading, out, table, write_json
from model_utils import FEATURES, get_model

MAX_PAYLOAD_BYTES = 1024 ** 3          # 1 GB async limit (scaled-down files here)
model = get_model()
root = out("async")
shutil.rmtree(root, ignore_errors=True)
inbox, outbox, notes = root / "inbox", root / "outbox", out("notifications")
shutil.rmtree(notes, ignore_errors=True)
for d in (inbox, outbox, notes):
    d.mkdir(parents=True, exist_ok=True)

requests = []
for i in range(12):                                            # client uploads, then InvokeEndpointAsync(InputLocation=...)
    p = inbox / f"req-{i:03d}.json"
    if i == 4:
        p.write_text("{not json")                              # corrupt input -> error notification
    elif i == 9:
        p.write_text(json.dumps({"instances": [[1, 2, 3]]}))   # wrong feature count -> error
    else:
        p.write_text(json.dumps({"instances": [[12 + i, 39.0, 20.0 + i, i % 4]]}))
    requests.append(p)

queue, timeline, instances = deque(requests), [], 0
minute = 0
while queue or instances:
    backlog = len(queue)
    has_backlog_without_capacity = int(backlog > 0 and instances == 0)
    if has_backlog_without_capacity:
        instances = 1                                          # step scaling from zero on HasBacklogWithoutCapacity
    elif backlog / max(1, instances) > 3 and instances < 3:
        instances += 1                                         # target tracking on ApproximateBacklogSizePerInstance
    for _ in range(instances * 2):                             # each instance handles 2 requests per minute
        if not queue:
            break
        req = queue.popleft()
        out_path = outbox / (req.stem + ".out")
        try:
            payload = json.loads(req.read_text())
            frame = pd.DataFrame(payload["instances"], columns=FEATURES)
            out_path.write_text(json.dumps({"predictions": model.predict_proba(frame)[:, 1].round(4).tolist()}))
            (notes / f"{req.stem}.success.json").write_text(json.dumps({"invocationStatus": "Completed",
                                                                         "responseParameters": {"outputLocation": str(out_path)}}))
        except Exception as exc:
            (notes / f"{req.stem}.error.json").write_text(json.dumps({"invocationStatus": "Failed",
                                                                       "failureReason": f"{type(exc).__name__}: {exc}"}))
    timeline.append({"minute": minute, "backlog_before": backlog, "instances": instances,
                     "HasBacklogWithoutCapacity": has_backlog_without_capacity})
    if not queue:
        instances = 0                                          # scale in to zero when idle
    minute += 1
heading("Async inference timeline")
table(timeline)
ok, err = len(list(notes.glob("*.success.json"))), len(list(notes.glob("*.error.json")))
print(f"\n{ok} succeeded, {err} failed (see output/notifications/*.error.json). Endpoint scaled back to 0 instances.")
write_json(out("async_summary.json"), {"succeeded": ok, "failed": err, "timeline": timeline})
