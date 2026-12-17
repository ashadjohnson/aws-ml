#!/usr/bin/env python3
"""Check every external link in the course: lessons, resources, the syllabus, the question bank and READMEs.

Run it on a machine with normal internet access (some networks block docs.aws.amazon.com for scripts):

    uv run python scripts/check_links.py             # all links
    uv run python scripts/check_links.py --only aws  # only *.aws.amazon.com / *.amazon.com links
    uv run python scripts/check_links.py --json out.json

Exit code 1 if any link is broken (HTTP 404/410 or a connection error). Redirects are followed and reported.
"""
import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL_RE = re.compile(r"https?://[^\s)>\]\"'`|,]+")
GLOBS = ["curriculum/**/*.md", "curriculum/*.yaml", "assessments/**/*.yaml", "labs/**/README.md", "projects/**/README.md",
         "docs/**/*.md", "README.md"]
SKIP = re.compile(r"(example\.com|localhost|127\.0\.0\.1|111122223333|<|\{|\.\.\.$)")
HEADERS = {"User-Agent": "aws-ml-course-link-check/1.0"}


def collect() -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for pattern in GLOBS:
        for path in ROOT.glob(pattern):
            if "output" in path.parts:
                continue
            for url in URL_RE.findall(path.read_text(errors="ignore")):
                url = url.rstrip(".;:")
                if not SKIP.search(url):
                    found.setdefault(url, set()).add(str(path.relative_to(ROOT)))
    return found


def check(url: str) -> dict:
    for method in ("HEAD", "GET"):
        try:
            req = urllib.request.Request(url, method=method, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=20) as resp:
                final = resp.geturl()
                return {"url": url, "status": resp.status, "redirect": final if final.rstrip("/") != url.rstrip("/") else ""}
        except urllib.error.HTTPError as exc:
            if method == "HEAD" and exc.code in (403, 405, 429, 501):
                continue                    # some sites reject HEAD; retry with GET
            return {"url": url, "status": exc.code, "redirect": ""}
        except Exception as exc:            # DNS, TLS, timeout
            if method == "HEAD":
                continue
            return {"url": url, "status": 0, "redirect": "", "error": type(exc).__name__}
    return {"url": url, "status": 0, "redirect": "", "error": "unreachable"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["aws"], help="only check AWS links")
    ap.add_argument("--json", type=Path, help="write the full report here")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    links = collect()
    urls = sorted(u for u in links if not a.only or "amazon.com" in u)
    print(f"checking {len(urls)} unique links from {len({f for v in links.values() for f in v})} files ...")
    with ThreadPoolExecutor(a.workers) as pool:
        results = list(pool.map(check, urls))
    broken = [r for r in results if r["status"] in (0, 404, 410)]
    blocked = [r for r in results if r["status"] in (401, 403, 429)]
    redirected = [r for r in results if r["redirect"] and r not in broken]
    for r in broken:
        print(f"BROKEN {r['status'] or r.get('error')}: {r['url']}\n    in {', '.join(sorted(links[r['url']]))}")
    for r in blocked:
        print(f"BLOCKED {r['status']} (check by hand): {r['url']}")
    for r in redirected:
        print(f"REDIRECT: {r['url']}\n    -> {r['redirect']}")
    print(f"\n{len(results) - len(broken) - len(blocked)} ok, {len(redirected)} redirected, {len(blocked)} blocked, {len(broken)} broken")
    if results and len([r for r in broken if r["status"] == 0]) > 0.8 * len(results):
        print("Almost every link failed to connect: your network or proxy probably blocks these hosts. Run this on a "
              "machine with normal internet access.")
    if a.json:
        a.json.write_text(json.dumps({"results": results, "sources": {k: sorted(v) for k, v in links.items()}}, indent=2))
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
