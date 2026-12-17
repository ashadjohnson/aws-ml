"""Shared: read the EMF log file into records with @timestamp."""
import json
from datetime import datetime, timezone

from aws_ml_course.labkit import out


def read_records() -> list[dict]:
    recs = []
    for line in out("logs", "inference.log").read_text().splitlines():
        r = json.loads(line)
        r["@timestamp"] = datetime.fromtimestamp(r["_aws"]["Timestamp"] / 1000, tz=timezone.utc)
        recs.append(r)
    return recs
