"""Step 2 - local batch transform with the same knobs as CreateTransformJob.

SplitType=Line            each line of each input file is a record
BatchStrategy=MultiRecord records are packed into mini-batches up to MaxPayloadInMB
InputFilter="$[1:]"       drop the customer_id column before sending to the model
JoinSource=Input          append the prediction to the original record
OutputFilter="$[0,-1]"    keep only customer_id and the prediction
"""
import csv
import io

import numpy as np
import pandas as pd

from aws_ml_course.datasets import make_churn
from aws_ml_course.labkit import heading, out, write_json
from model_utils import FEATURES, get_model

MAX_PAYLOAD_BYTES = 6 * 1024          # tiny on purpose so you can see several mini-batches
model = get_model()
inputs = out("batch", "input")
inputs.mkdir(parents=True, exist_ok=True)
df = make_churn(n=1200, seed=5, dirty=False)
frame = df[["customer_id"] + FEATURES]
for i, idx in enumerate(np.array_split(np.arange(len(frame)), 3)):
    frame.iloc[idx].to_csv(inputs / f"part-{i}.csv", index=False, header=False)

out_dir = out("batch", "output")
out_dir.mkdir(parents=True, exist_ok=True)
stats = {"files": 0, "records": 0, "mini_batches": 0}
for f in sorted(inputs.glob("*.csv")):
    records = f.read_text().splitlines()                       # SplitType=Line
    batches, current, size = [], [], 0
    for r in records:                                          # BatchStrategy=MultiRecord
        if current and size + len(r) + 1 > MAX_PAYLOAD_BYTES:
            batches.append(current); current, size = [], 0
        current.append(r); size += len(r) + 1
    batches.append(current)
    lines = []
    for batch in batches:
        rows = list(csv.reader(io.StringIO("\n".join(batch))))
        model_input = [[float(v) for v in row[1:]] for row in rows]                 # InputFilter $[1:]
        preds = model.predict_proba(pd.DataFrame(model_input, columns=FEATURES))[:, 1]
        for row, p in zip(rows, preds):
            joined = row + [f"{p:.6f}"]                                             # JoinSource=Input
            lines.append(",".join([joined[0], joined[-1]]))                         # OutputFilter $[0,-1]
    (out_dir / f"{f.name}.out").write_text("\n".join(lines) + "\n")                 # <input>.out like S3 output
    stats["files"] += 1; stats["records"] += len(records); stats["mini_batches"] += len(batches)
heading("Batch transform")
print(f"{stats['files']} files, {stats['records']} records, {stats['mini_batches']} mini-batches of <= {MAX_PAYLOAD_BYTES} bytes")
print("first output lines:", (out_dir / "part-0.csv.out").read_text().splitlines()[:3])
write_json(out("batch_stats.json"), stats)
