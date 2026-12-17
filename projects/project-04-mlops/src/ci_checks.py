"""The CI stage (what CodeBuild or GitHub Actions runs on every commit; see ci/). Fails the build on any error.

Checks: Python compiles, unit tests, JSON/ASL/EventBridge files, Terraform guardrails (static, plus `terraform fmt`
when the binary is installed), no secrets in the project, and the release prompt passes its regression suite."""
import json
import py_compile
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import orchestration  # noqa: E402
import prompt_regression  # noqa: E402

SECRET_PATTERNS = [re.compile(r"AKIA[0-9A-Z]{16}"), re.compile(r"aws_secret_access_key\s*=\s*\S+", re.I),
                   re.compile(r"-----BEGIN (RSA |EC )?PRIVATE KEY-----")]


def check_compile() -> tuple[bool, str]:
    files = sorted(Path("src").rglob("*.py")) + sorted(Path("tests").glob("*.py"))
    for f in files:
        try:
            py_compile.compile(str(f), doraise=True)
        except py_compile.PyCompileError as exc:
            return False, str(exc)
    return True, f"{len(files)} files compile"


def check_tests() -> tuple[bool, str]:
    try:
        import pytest  # noqa: F401
    except ImportError:                                      # learners who installed without the dev group
        import importlib.util
        import inspect

        ran = skipped = 0
        for path in sorted(Path("tests").glob("test_*.py")):
            spec = importlib.util.spec_from_file_location(path.stem, path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            for name in (n for n in dir(mod) if n.startswith("test_")):
                fn = getattr(mod, name)
                if inspect.signature(fn).parameters:       # needs pytest fixtures
                    skipped += 1
                    continue
                fn()
                ran += 1
        return True, f"{ran} tests passed, {skipped} skipped (pytest not installed: uv sync installs it)"
    r = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider", "-o", "addopts="],
                       capture_output=True, text=True)
    last = (r.stdout.strip().splitlines() or ["no output"])[-1]
    return r.returncode == 0, last


def check_json() -> tuple[bool, str]:
    asl = orchestration.load_template("statemachine/retraining.asl.json")
    problems = orchestration.validate_asl(asl)
    for p in Path("events").rglob("*.json"):
        orchestration.load_template(p)
    return not problems, "state machine and event files valid" if not problems else "; ".join(problems)


def check_terraform() -> tuple[bool, str]:
    tf = Path("terraform/main.tf").read_text()
    code = "\n".join(line.split("#", 1)[0] for line in tf.splitlines())
    problems = []
    if re.search(r'Action\s*=\s*\[?\s*"\*"', code) or re.search(r'"[a-z0-9-]+:\*"', code):
        problems.append("wildcard IAM action")
    for needed, why in [("default_tags", "provider default_tags"), ("aws_s3_bucket_public_access_block", "S3 public access block"),
                        ("aws_s3_bucket_server_side_encryption_configuration", "S3 encryption"),
                        ("aws_s3_bucket_versioning", "S3 versioning (reproducible training data)")]:
        if needed not in code:
            problems.append(f"missing {why}")
    fmt = "terraform fmt skipped (binary not installed)"
    if shutil.which("terraform"):
        r = subprocess.run(["terraform", "fmt", "-check", "-diff", "terraform"], capture_output=True, text=True)
        if r.returncode != 0:
            problems.append("terraform fmt -check failed")
        fmt = "terraform fmt OK" if r.returncode == 0 else fmt
    return not problems, "; ".join(problems) if problems else f"guardrails OK; {fmt}"


def check_secrets() -> tuple[bool, str]:
    hits = []
    for p in Path(".").rglob("*"):
        if p.is_file() and "output" not in p.parts and ".terraform" not in p.parts and p.suffix in {".py", ".tf", ".json", ".yaml", ".yml", ".txt", ".md", ".sh"}:
            text = p.read_text(errors="ignore")
            hits += [str(p) for pat in SECRET_PATTERNS if pat.search(text)]
    return not hits, "no secrets found" if not hits else f"possible secrets in {sorted(set(hits))}"


def check_prompt() -> tuple[bool, str]:
    import yaml

    release = json.loads(Path("prompts/release.json").read_text())
    cases = yaml.safe_load(Path("prompts/cases.yaml").read_text())
    s = prompt_regression.run_suite(release["current"], cases, prompt_regression.offline_model)["summary"]
    ok = s["pass_rate"] >= release["gate"]["min_pass_rate"] and s["pii_leaks"] == 0 and s["injection_failures"] == 0
    return ok, f"{release['current']}: pass rate {s['pass_rate']}, PII leaks {s['pii_leaks']}"


CHECKS = [("compile", check_compile), ("unit tests", check_tests), ("state machine + events", check_json),
          ("terraform guardrails", check_terraform), ("secret scan", check_secrets), ("prompt regression", check_prompt)]


def run() -> list[dict]:
    results = []
    for name, fn in CHECKS:
        try:
            ok, detail = fn()
        except Exception as exc:  # a crashing check is a failed check
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        results.append({"check": name, "ok": ok, "detail": detail})
    return results


def main():
    results = run()
    for r in results:
        print(f"  {'PASS' if r['ok'] else 'FAIL'}  {r['check']:<24} {r['detail']}")
    Path("output").mkdir(exist_ok=True)
    Path("output/ci_report.json").write_text(json.dumps(results, indent=2))
    sys.exit(0 if all(r["ok"] for r in results) else 1)


if __name__ == "__main__":
    main()
