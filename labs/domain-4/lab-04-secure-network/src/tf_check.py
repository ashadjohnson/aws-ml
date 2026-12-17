"""Check the Terraform module against the same rules as the validator (static, no AWS calls).

This reads terraform/main.tf as text: enough for the rules below, not a full HCL parser. If Terraform is
installed and `terraform init` can reach the registry, it also runs `terraform validate` [Advanced].
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

from network_validator import REQUIRED_ENDPOINTS
from aws_ml_course.labkit import out, write_json


def resources(tf: str, kind: str) -> list[str]:
    """Return the bodies of every `resource "<kind>" "<name>" { ... }` block (brace-matched)."""
    bodies = []
    for m in re.finditer(rf'resource\s+"{kind}"\s+"\w+"\s*\{{', tf):
        depth, i = 1, m.end()
        while depth:
            depth += {"{": 1, "}": -1}.get(tf[i], 0)
            i += 1
        bodies.append(tf[m.end():i - 1])
    return bodies


def check(tf: str) -> list[dict]:
    results = []
    def rule(rid, ok, text):
        results.append({"rule": rid, "passed": bool(ok), "check": text})
    rule("NET-00", not resources(tf, "aws_internet_gateway") and not resources(tf, "aws_nat_gateway"),
         "no internet gateway or NAT gateway")
    rule("NET-01", resources(tf, "aws_flow_log"), "VPC Flow Logs enabled")
    m = re.search(r"interface_endpoints\s*=\s*\[([^\]]*)\]", tf)
    interface = set(re.findall(r'"([\w.]+)"', m.group(1))) if m else set()
    gateway_s3 = any('"Gateway"' in b and ".s3" in b for b in resources(tf, "aws_vpc_endpoint"))
    have = interface | ({"s3"} if gateway_s3 else set())
    rule("NET-02", REQUIRED_ENDPOINTS <= have, f"required endpoints present (missing: {sorted(REQUIRED_ENDPOINTS - have)})")
    rule("NET-03", all("private_dns_enabled = true" in b for b in resources(tf, "aws_vpc_endpoint") if "Interface" in b),
         "interface endpoints use private DNS")
    rule("SG-01", "0.0.0.0/0" not in tf, "no 0.0.0.0/0 anywhere (ingress or egress)")
    rule("KMS-01", any("enable_key_rotation     = true" in b or re.search(r"enable_key_rotation\s*=\s*true", b)
                       for b in resources(tf, "aws_kms_key")), "customer managed KMS key with rotation")
    bpa = resources(tf, "aws_s3_bucket_public_access_block")
    rule("S3-01", bpa and all(len(re.findall(r"=\s*true", b)) >= 4 for b in bpa), "Block Public Access (all four settings)")
    rule("S3-02", any('"aws:kms"' in b for b in resources(tf, "aws_s3_bucket_server_side_encryption_configuration")),
         "default encryption SSE-KMS")
    pol = " ".join(resources(tf, "aws_s3_bucket_policy"))
    rule("S3-03", "aws:SecureTransport" in pol, "bucket policy denies non-TLS requests")
    rule("S3-04", "aws:SourceVpce" in pol, "bucket policy restricts object access to the VPC endpoint")
    return results


def main():
    # drop comments so explanatory text ("no 0.0.0.0/0 route") is not mistaken for configuration
    tf = re.sub(r"#[^\n]*", "", Path("terraform/main.tf").read_text())
    results = check(tf)
    for r in results:
        print(f"  {'PASS' if r['passed'] else 'FAIL'}  {r['rule']}  {r['check']}")
    validate = "skipped (Terraform not installed)"
    if shutil.which("terraform"):
        init = subprocess.run(["terraform", "init", "-backend=false", "-input=false"], cwd="terraform",
                              capture_output=True, text=True)
        if init.returncode == 0:
            v = subprocess.run(["terraform", "validate", "-no-color"], cwd="terraform", capture_output=True, text=True)
            validate = "passed" if v.returncode == 0 else "failed:\n" + v.stdout + v.stderr
        else:
            validate = "skipped (terraform init could not download providers)"
    print(f"terraform validate: {validate}")
    write_json(out("terraform_check.json"), {"rules": results, "terraform_validate": validate})
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
