"""Step 4 - start serve.py on a free port, call it like SageMaker and a client would, then stop it."""
import json
import socket
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, "src")
from serve import make_server  # noqa: E402

from aws_ml_course.labkit import heading, write_json  # noqa: E402

with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
server = make_server(port)
threading.Thread(target=server.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{port}"


def call(path, body=None, ctype=None, accept=None):
    req = urllib.request.Request(base + path, data=body, method="POST" if body is not None else "GET")
    if ctype:
        req.add_header("Content-Type", ctype)
    if accept:
        req.add_header("Accept", accept)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


heading(f"Local serving on {base}")
results = {
    "ping": call("/ping"),
    "csv": call("/invocations", Path("output/sample.csv").read_bytes(), "text/csv"),
    "json": call("/invocations", json.dumps({"instances": [{"tenure_months": 2, "monthly_fee": 69, "usage_hours": 3,
                 "support_calls": 5, "plan": "premium", "region": "us-west", "channel": "partner"}]}).encode(),
                 "application/json", "text/csv"),
    "bad_content_type": call("/invocations", b"abc", "application/x-parquet"),
}
for k, (code, body) in results.items():
    print(f"{k:<17} HTTP {code}  {body[:90]}")
server.shutdown()
write_json("output/serve_smoke.json", {k: {"status": c, "body": b} for k, (c, b) in results.items()})
