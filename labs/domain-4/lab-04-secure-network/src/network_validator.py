"""Validate an ML environment description against network-isolation and encryption rules.

  python src/network_validator.py config/secure.json
  python src/network_validator.py config/insecure.json --expect-findings
  python src/network_validator.py --practice      # copies insecure.json to output/my_config.json and scores your fixes
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

from aws_ml_course.labkit import out, write_json

REQUIRED_ENDPOINTS = {"s3", "sagemaker.api", "sagemaker.runtime", "sts", "logs", "ecr.api", "ecr.dkr"}


def as_list(v):
    return v if isinstance(v, list) else [v] if v is not None else []


def check(cfg: dict) -> list[dict]:
    f = []
    def add(rule, sev, where, msg):
        f.append({"rule": rule, "severity": sev, "resource": where, "finding": msg})
    vpc = cfg["vpc"]
    subnets = {s["name"]: s for s in vpc["subnets"]}
    public = {n for n, s in subnets.items() if s.get("route_to_igw")}
    if not vpc.get("flow_logs"):
        add("NET-01", "WARNING", "vpc", "VPC Flow Logs disabled (no record of traffic for investigations)")
    have = {e["service"] for e in vpc.get("endpoints", [])}
    missing = sorted(REQUIRED_ENDPOINTS - have)
    if missing:
        add("NET-02", "ERROR", "vpc", f"missing VPC endpoints {missing}: private subnets cannot reach these services without NAT/internet")
    for e in vpc.get("endpoints", []):
        if e["type"] == "Interface" and not e.get("private_dns"):
            add("NET-03", "WARNING", f"endpoint {e['service']}", "private DNS disabled: SDKs still resolve the public endpoint")
    if any(s.get("nat_gateway") for s in subnets.values()):
        add("NET-04", "WARNING", "vpc", "NAT gateway present: workloads can reach the internet (exfiltration path)")
    sgs = {g["id"]: g for g in cfg["security_groups"]}
    for g in sgs.values():
        for r in g["ingress"]:
            if r.get("cidr") == "0.0.0.0/0":
                add("SG-01", "ERROR", g["id"], f"ingress from 0.0.0.0/0 on port {r['port']}")
        for r in g["egress"]:
            if r.get("cidr") == "0.0.0.0/0" and r.get("port") == "all":
                add("SG-02", "WARNING", g["id"], "unrestricted egress (all ports to 0.0.0.0/0)")
    for j in cfg.get("training_jobs", []):
        w = f"training job {j['name']}"
        if not j.get("subnets"):
            add("SM-01", "ERROR", w, "no VpcConfig: job runs in the SageMaker service network")
        elif set(j["subnets"]) & public:
            add("SM-02", "ERROR", w, f"runs in public subnet(s) {sorted(set(j['subnets']) & public)}")
        if not j.get("enable_network_isolation"):
            add("SM-03", "WARNING", w, "EnableNetworkIsolation is false: the container can make outbound calls")
        if not j.get("volume_kms_key") or not j.get("output_kms_key"):
            add("SM-04", "ERROR", w, "no customer managed KMS key for the ML storage volume and/or output artifacts")
        if j.get("distributed") and not j.get("inter_container_encryption"):
            add("SM-05", "WARNING", w, "distributed job without EnableInterContainerTrafficEncryption")
    for e in cfg.get("endpoints", []):
        w = f"endpoint {e['name']}"
        if not e.get("subnets"):
            add("SM-01", "ERROR", w, "model has no VpcConfig")
        if not e.get("kms_key"):
            add("SM-04", "ERROR", w, "endpoint config has no KmsKeyId for the attached volume")
        if not e.get("data_capture_kms_key"):
            add("SM-06", "WARNING", w, "data capture not encrypted with a customer managed key")
    for n in cfg.get("notebooks", []):
        w = f"notebook {n['name']}"
        if n.get("direct_internet_access") == "Enabled":
            add("SM-07", "ERROR", w, "DirectInternetAccess is Enabled")
        if n.get("root_access") == "Enabled":
            add("SM-08", "WARNING", w, "RootAccess is Enabled")
        if n.get("subnet") in public:
            add("SM-02", "ERROR", w, "notebook in a public subnet")
        if not n.get("kms_key"):
            add("SM-04", "WARNING", w, "notebook volume not encrypted with a customer managed key")
    if cfg.get("studio_domain", {}).get("app_network_access_type") != "VpcOnly":
        add("SM-09", "ERROR", "studio domain", "AppNetworkAccessType is PublicInternetOnly (use VpcOnly)")
    for b in cfg.get("buckets", []):
        w = f"bucket {b['name']}"
        if not b.get("block_public_access"):
            add("S3-01", "ERROR", w, "Block Public Access is off")
        if b.get("default_encryption") != "aws:kms":
            add("S3-02", "WARNING", w, f"default encryption is {b.get('default_encryption')} (use SSE-KMS with a CMK)")
        stmts = as_list(b.get("policy", {}).get("Statement"))
        def denies(key):
            return any(s.get("Effect") == "Deny" and key in json.dumps(s.get("Condition", {})).lower() for s in stmts)
        if not denies("aws:securetransport"):
            add("S3-03", "ERROR", w, "bucket policy does not deny aws:SecureTransport = false (TLS not enforced)")
        if not denies("aws:sourcevpce"):
            add("S3-04", "WARNING", w, "bucket policy does not restrict access to the VPC endpoint (aws:SourceVpce)")
    return f


def report(path: Path) -> list[dict]:
    cfg = json.loads(path.read_text())
    findings = check(cfg)
    errors = sum(x["severity"] == "ERROR" for x in findings)
    print(f"{cfg.get('name', path.name)}: {errors} error(s), {len(findings) - errors} warning(s)")
    for x in findings:
        print(f"  {x['severity']:<7} {x['rule']}  {x['resource']}: {x['finding']}")
    return findings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?")
    ap.add_argument("--expect-findings", action="store_true")
    ap.add_argument("--practice", action="store_true")
    a = ap.parse_args()
    if a.practice:
        mine = out("my_config.json")
        if not mine.exists():
            shutil.copy("config/insecure.json", mine)
            print(f"Copied config/insecure.json to {mine}. Edit it and rerun this step until it reports 0 findings.")
        baseline = len(check(json.loads(Path("config/insecure.json").read_text())))
        findings = report(mine)
        print(f"\nProgress: fixed {baseline - len(findings)} of {baseline} findings.")
        write_json(out("practice_progress.json"), {"total": baseline, "remaining": len(findings)})
        return 0
    findings = report(Path(a.config))
    name = Path(a.config).stem
    write_json(out(f"findings_{name}.json"), findings)
    if a.expect_findings:
        return 0 if findings else 1
    return 1 if any(x["severity"] == "ERROR" for x in findings) else 0


if __name__ == "__main__":
    sys.exit(main())
