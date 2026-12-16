#!/usr/bin/env bash
# Remove everything Lesson 1 created. Keeps the bootstrap stack (bucket, workgroup, database, budget)
# because later lessons reuse it.
#   ./cleanup.sh <lab-bucket>
set -euo pipefail
BUCKET="${1:?usage: ./cleanup.sh <lab-bucket>}"
WG="${WORKGROUP:-mla-lab}"
DB="${DATABASE:-mla_lab}"

for t in events_csv events_json events_parquet; do
  aws athena start-query-execution --work-group "$WG" \
    --query-string "DROP TABLE IF EXISTS ${DB}.${t}" >/dev/null
done
aws s3 rm "s3://${BUCKET}/lesson01/" --recursive
aws s3 rm "s3://${BUCKET}/athena-results/" --recursive
rm -rf "$(dirname "$0")/../../data/lesson01"  # tutoring/data/lesson01
echo "Lesson 1 resources removed."
