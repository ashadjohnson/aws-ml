"""AWS integration helpers with safety rails.

Principles enforced here and by every lab script:

1. Credentials come only from the standard boto3 chain. Nothing is hardcoded
   or written to disk by the course.
2. No AWS API call happens during normal course navigation. ``doctor`` only
   inspects *whether* credentials exist unless ``--aws`` is passed, which calls
   the free ``sts:GetCallerIdentity`` API.
3. Creating billable resources or deleting anything requires an explicit,
   typed confirmation listing what will happen.
4. Every resource a lab creates carries the tags ``Project=mla-academy`` and
   ``ManagedBy=aws-ml-course`` plus the configurable name prefix, so cleanup
   can find it and you can audit cost in Cost Explorer by tag.
"""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from typing import Callable

DEFAULT_TAGS = {"Project": "mla-academy", "ManagedBy": "aws-ml-course"}


class AwsNotConfirmed(RuntimeError):
    pass


@dataclass
class CredentialStatus:
    available: bool
    method: str | None
    profile: str | None
    region: str | None
    message: str


def boto3_session(profile: str | None = None, region: str | None = None):
    import boto3  # imported lazily so navigation never pays the import cost

    kwargs = {}
    if profile:
        kwargs["profile_name"] = profile
    if region:
        kwargs["region_name"] = region
    return boto3.Session(**kwargs)


def credential_status(profile: str | None, region: str | None) -> CredentialStatus:
    """Check for credentials *without* making a network call."""
    try:
        session = boto3_session(profile or None, region or None)
        creds = session.get_credentials()
    except Exception as exc:  # botocore raises ProfileNotFound etc.
        return CredentialStatus(False, None, profile, region, f"{type(exc).__name__}: {exc}")
    if creds is None:
        return CredentialStatus(False, None, profile, region, "No credentials found in the boto3 credential chain")
    return CredentialStatus(True, getattr(creds, "method", "unknown"), profile, session.region_name, "Credentials found")


def caller_identity(profile: str | None, region: str | None) -> dict:
    """Call sts:GetCallerIdentity (free, read-only)."""
    session = boto3_session(profile or None, region or None)
    identity = session.client("sts").get_caller_identity()
    return {"Account": identity["Account"], "Arn": identity["Arn"], "UserId": identity["UserId"]}


def tool_available(name: str) -> str | None:
    return shutil.which(name)


def tags_list(extra: dict[str, str] | None = None) -> list[dict[str, str]]:
    tags = dict(DEFAULT_TAGS)
    tags.update(extra or {})
    return [{"Key": k, "Value": v} for k, v in tags.items()]


def confirm_action(
    summary: str,
    resources: list[str],
    ask: Callable[[str], str] = input,
    phrase: str = "yes",
    out: Callable[[str], None] = print,
) -> bool:
    """Ask the learner to type a confirmation phrase before a billable/destructive action."""
    out("")
    out("=" * 72)
    out(summary)
    for resource in resources:
        out(f"  • {resource}")
    out("=" * 72)
    answer = ask(f"Type '{phrase}' to proceed, anything else to cancel: ").strip()
    return answer == phrase


def require_aws_confirmation(summary: str, resources: list[str], destructive: bool = False) -> None:
    """Guard used at the top of every lab script that calls AWS.

    The CLI sets ``MLA_AWS_CONFIRMED=1`` after the learner confirms a step.
    When a script is run directly, it asks for confirmation itself. Deletions
    always ask, regardless of the environment variable.
    """
    if os.environ.get("MLA_AWS_CONFIRMED") == "1" and not destructive:
        return
    if not sys.stdin.isatty():
        raise AwsNotConfirmed(
            "Refusing to call AWS without confirmation. Run this step via "
            "`aws-ml-course lab run <ID> --aws` or from an interactive terminal."
        )
    phrase = "delete" if destructive else "yes"
    if not confirm_action(summary, resources, phrase=phrase):
        raise AwsNotConfirmed("Cancelled by user; no AWS resources were changed.")


# Approximate on-demand prices (USD, us-east-1) used only to warn learners.
# Always check the AWS pricing pages for current figures.
COST_HINTS = {
    "s3": "S3 Standard ≈ $0.023/GB-month; lab data is a few MB (well under $0.01).",
    "glue-crawler": "Glue crawler ≈ $0.44 per DPU-hour, 10-minute minimum per run (≈ $0.07 per run).",
    "athena": "Athena ≈ $5 per TB scanned, 10 MB minimum per query (lab queries ≈ $0.0001).",
    "sagemaker-training-ml.m5.large": "ml.m5.large training ≈ $0.115/hour, billed per second.",
    "sagemaker-endpoint-ml.m5.large": "ml.m5.large real-time endpoint ≈ $0.115/hour while it exists — delete it!",
    "sagemaker-serverless": "Serverless inference bills per ms of compute and data processed; idle cost is $0.",
    "kms-key": "Customer managed KMS key ≈ $1/month (prorated) + $0.03 per 10k requests.",
    "vpc-interface-endpoint": "Interface VPC endpoint ≈ $0.01/hour per AZ + data processing.",
    "nat-gateway": "NAT gateway ≈ $0.045/hour + data processing — the labs avoid NAT on purpose.",
    "bedrock": "Bedrock bills per input/output token; lab calls cost fractions of a cent.",
}
