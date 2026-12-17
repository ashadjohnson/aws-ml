"""Security and operations posture check for the fraud endpoint's account (MLA-C02 tasks 4.1-4.3).

Reads a declarative description of the account (config/*.yaml) and evaluates 21 controls across IAM, KMS, VPC,
S3, CloudTrail, CloudWatch, Model Monitor and operations. Each finding says why it matters and how to fix it.

  python src/posture_check.py config/account-insecure.yaml
  python src/posture_check.py config/account-secure.yaml
"""
import argparse
import sys
from pathlib import Path

import yaml

from aws_ml_course.labkit import out, table, write_json

REQUIRED_VPC_ENDPOINTS = {"sagemaker.runtime", "sagemaker.api", "s3", "logs", "kms", "sts"}
SEVERITY_ORDER = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}


def controls(a: dict) -> list[tuple]:
    role, inv = a["iam"]["sagemaker_execution_role"], a["iam"]["app_invoke_policy"]
    kms, net, s3, ct, mon, ops = a["kms"], a["network"], a["s3"]["artifact_bucket"], a["logging"]["cloudtrail"], a["monitoring"], a["operations"]
    return [
        ("IAM-01", "IAM", "HIGH", not any(x.endswith(":*") or x == "*" for x in role["inline_actions"]),
         "execution role uses wildcard actions", "list the exact actions the job needs; scope resources to the project bucket and key"),
        ("IAM-02", "IAM", "HIGH", not {"AdministratorAccess", "AmazonSageMakerFullAccess"} & set(role["managed_policies"]),
         "broad managed policies on the execution role", "detach them; use a least-privilege inline or customer managed policy"),
        ("IAM-03", "IAM", "MEDIUM", "*" not in inv["resources"], "the app can invoke ANY endpoint",
         "scope sagemaker:InvokeEndpoint to the endpoint ARN"),
        ("KMS-01", "KMS", "MEDIUM", bool(kms["endpoint_volume_key"]), "endpoint ML storage volume not encrypted with your key",
         "set KmsKeyId on the endpoint config"),
        ("KMS-02", "KMS", "HIGH", bool(kms["data_capture_key"]) or mon["data_capture_percent"] == 0,
         "captured requests (card data) stored without a customer managed key", "set DataCaptureConfig.KmsKeyId"),
        ("KMS-03", "KMS", "MEDIUM", kms["artifact_bucket_key"] not in (None, "aws/s3"),
         "model artefacts use the AWS managed key: no key policy control or cross-account sharing", "use SSE-KMS with a customer managed key"),
        ("KMS-04", "KMS", "LOW", kms["key_rotation"], "automatic key rotation is off", "enable rotation on the customer managed key"),
        ("NET-01", "VPC", "HIGH", bool(net["endpoint_vpc"]), "endpoint runs outside your VPC",
         "set VpcConfig with private subnets and a security group"),
        ("NET-02", "VPC", "MEDIUM", REQUIRED_VPC_ENDPOINTS <= set(net["vpc_endpoints"]),
         "missing interface/gateway VPC endpoints: traffic needs a NAT or fails", "add endpoints for " + ", ".join(sorted(REQUIRED_VPC_ENDPOINTS))),
        ("NET-03", "VPC", "MEDIUM", net["training_network_isolation"], "training containers can reach the internet",
         "EnableNetworkIsolation=True on training jobs"),
        ("NET-04", "VPC", "LOW", net["inter_container_encryption"], "distributed training traffic between nodes is unencrypted",
         "EnableInterContainerTrafficEncryption=True"),
        ("S3-01", "S3", "HIGH", s3["deny_insecure_transport"], "bucket accepts plain HTTP", "bucket policy: Deny when aws:SecureTransport is false"),
        ("S3-02", "S3", "HIGH", s3["block_public_access"], "public access not blocked", "enable all four Block Public Access settings"),
        ("S3-03", "S3", "LOW", s3["versioning"], "no versioning: overwritten training data or models are lost", "enable versioning"),
        ("LOG-01", "CloudTrail", "HIGH", ct["enabled"] and ct["multi_region"] and ct["log_file_validation"],
         "trail is single-region or tamper-evidence is off", "multi-region trail with log file validation"),
        ("LOG-02", "CloudTrail", "MEDIUM", ct["data_events_on_model_bucket"], "no record of who read or replaced model artefacts",
         "enable S3 data events for the model bucket"),
        ("LOG-03", "CloudWatch", "MEDIUM", ct["cloudwatch_logs"] and len(ct["metric_filters"]) >= 3,
         "nobody is alerted when the endpoint config, the key or the trail itself changes",
         "send the trail to CloudWatch Logs with metric filters and alarms"),
        ("MON-01", "Model Monitor", "HIGH", mon["data_capture_percent"] > 0 and mon["data_quality_schedule"],
         "no data capture / data quality monitoring: drift goes unnoticed", "capture 10-20% and schedule a data quality monitor"),
        ("MON-02", "Model Monitor", "MEDIUM", mon["model_quality_schedule"] and mon["ground_truth_labels"],
         "no model quality monitoring: accuracy decay is invisible", "ingest chargeback labels as ground truth; schedule model quality"),
        ("MON-03", "CloudWatch", "HIGH", {"ModelLatency", "Invocation5XXErrors"} <= set(mon["alarms"]),
         "no alarms on latency and server errors", "alarm on ModelLatency p99 and Invocation5XXErrors"),
        ("OPS-01", "Operations", "MEDIUM", ops["autoscaling"] and bool(ops["deployment_auto_rollback_alarms"]),
         "no auto scaling or no auto-rollback alarms for deployments", "target tracking + blue/green with AutoRollbackConfiguration"),
    ]


def evaluate(path: Path) -> list[dict]:
    account = yaml.safe_load(path.read_text())
    rows = []
    for cid, service, sev, ok, problem, fix in controls(account):
        rows.append({"id": cid, "service": service, "severity": sev, "status": "PASS" if ok else "FAIL",
                     "problem": "" if ok else problem, "fix": "" if ok else fix})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="+", type=Path)
    a = ap.parse_args()
    report = {}
    for path in a.config:
        rows = evaluate(path)
        failed = sorted((r for r in rows if r["status"] == "FAIL"), key=lambda r: SEVERITY_ORDER[r["severity"]])
        print(f"{path}: {len(rows) - len(failed)}/{len(rows)} controls pass")
        if failed:
            table(failed, ["id", "service", "severity", "problem", "fix"])
        counts = {s: sum(r["severity"] == s for r in failed) for s in SEVERITY_ORDER}
        print(f"  failing: {counts['HIGH']} high, {counts['MEDIUM']} medium, {counts['LOW']} low\n")
        report[path.stem] = {"controls": rows, "failing": counts}
    write_json(out("posture.json"), report)


if __name__ == "__main__":
    sys.exit(main())
