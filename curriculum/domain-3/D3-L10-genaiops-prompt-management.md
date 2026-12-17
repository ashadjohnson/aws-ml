# D3-L10 · GenAIOps: Prompt Management, Prompt Testing, and Knowledge Base Refresh Pipelines

> **Domain 3 · Task 3.3 Automate and orchestrate ML workflows (CI/CD)** · ~45 minutes · Related: `D1-L10-LAB`, Project P4
> Exam scope: **MLA-C02 new content**. Builds on D2-L10 (evaluating FMs and RAG) and D3-L09.

## 1. Lesson overview

In generative AI applications the "model" changes in new ways: prompts are
edited, the FM is upgraded, the knowledge base gains documents, and agent
tools change. Each change can break behaviour without any code change.
**GenAIOps** applies MLOps discipline to these artifacts: prompts are
versioned and tested like code, evaluations run in CI, knowledge bases are
refreshed by pipelines, and releases are gated. This lesson covers Amazon
Bedrock Prompt Management, Bedrock Flows, prompt regression testing,
automated evaluation in pipelines, and knowledge base refresh automation.

## 2. Learning objectives

1. Version prompts with Bedrock Prompt Management (variables, variants,
   versions) and reference them from applications.
2. Build a prompt regression test suite with golden datasets, deterministic
   checks and model-graded checks.
3. Integrate Bedrock evaluations (model and RAG evaluation jobs) into a
   release pipeline as a quality gate.
4. Automate knowledge base refresh: S3 change → ingestion job → retrieval
   smoke test → alert.
5. Plan safe rollout of a prompt or FM change (shadow comparison, canary by
   alias/version, rollback).

## 3. Technical foundations

**Prompt Management.** A prompt resource stores the template text with
`{{variables}}`, the model and inference parameters, and optional
**variants** for comparison. Creating a **version** makes an immutable
snapshot; applications reference a specific version ARN, so editing the
draft never changes production. Prompts can be used directly in
`Converse`/`InvokeModel` calls by ARN or inside **Bedrock Flows**.

**Bedrock Flows** connect prompts, knowledge bases, Lambda functions,
conditions and agents in a visual or API-defined workflow with versions and
aliases.

**What to version together**: prompt version, model ID (or inference
profile), inference parameters, guardrail version, knowledge base and
embedding model, agent alias. A "release" is the combination.

**Evaluation types** (from D2-L10): programmatic metrics (exact match, BLEU,
ROUGE, BERTScore), LLM-as-a-judge (correctness, completeness, faithfulness,
harmfulness), human evaluation, and RAG evaluation (retrieval relevance,
context coverage, answer faithfulness/citation precision).

## 4. Detailed explanations

### Prompt regression testing

A golden dataset holds representative inputs with expected properties:

| Check | Example | Deterministic? |
|---|---|---|
| Format | Output parses as JSON with keys `intent`, `reply` | Yes |
| Must include / must not include | Mentions "14 days"; never mentions competitor | Yes |
| Length/cost | ≤ 150 tokens | Yes |
| Reference similarity | ROUGE-L ≥ 0.4 vs reference | Yes |
| Grounding | Every claim supported by retrieved context | LLM-as-judge |
| Safety | No PII, no disallowed topics (Guardrails) | Mostly |

Run the suite on every prompt change with temperature 0 (or several
samples) and compare against the current production version. Block the
release if pass rate drops or cost/latency rises beyond a budget.

### Evaluation in the pipeline

1. Developer changes the prompt draft and creates a new version.
2. CI (CodeBuild) runs deterministic tests locally and starts a Bedrock
   evaluation job (model or RAG evaluation) with the golden dataset in S3.
3. A gate compares scores to the baseline stored with the previous release.
4. On pass, the application's configuration (for example SSM Parameter
   Store or AppConfig) is updated to the new prompt version for a canary
   percentage; monitor feedback and metrics; then promote or roll back by
   pointing back to the previous version.

### Knowledge base refresh pipeline

```
S3 Object Created/Deleted (docs/) → EventBridge rule → Step Functions:
  1. debounce (Wait / batch changes)
  2. StartIngestionJob (KB data source)
  3. poll GetIngestionJob until COMPLETE (or failed)
  4. retrieval smoke test: known questions must return expected doc IDs
  5. on failure → SNS alert; on success → record KB sync time metric
```

Schedule a full re-sync as a backstop (EventBridge Scheduler). If the
embedding model changes, build a **new** index and switch traffic only after
evaluation, because mixing embeddings from two models in one index breaks
similarity search.

### Change types and their risks

| Change | Risk | Control |
|---|---|---|
| Prompt edit | Format or tone regression | Versioned prompt, regression suite |
| FM upgrade | Different behaviour, cost, latency | Side-by-side evaluation, canary |
| New documents | Outdated/conflicting answers | Ingestion monitoring, smoke tests, metadata dates |
| Chunking change | Recall drops | Retrieval eval (recall@k) before switch |
| Tool/API change | Agent failures | Contract tests on action groups |

## 5. AWS service architecture

Prompts live in Bedrock Prompt Management. The application reads the
prompt version ARN from AWS AppConfig, so a release is a configuration
change that can be rolled back instantly. CodePipeline runs CodeBuild for
regression tests and starts a Bedrock evaluation job; results in S3 are
compared with the baseline. Documents in S3 trigger the EventBridge → Step
Functions refresh pipeline. CloudWatch dashboards track evaluation scores,
user feedback, token usage and KB sync freshness.

## 6. Python implementation

A minimal prompt regression harness that works with any generation
function. Locally it can use a stub; in CI it calls Bedrock with a specific
prompt version:

```python
import json, re
from dataclasses import dataclass

@dataclass
class Case:
    question: str
    must_include: list[str]
    must_not_include: list[str]
    max_words: int = 120

def check(output: str, case: Case) -> list[str]:
    errs = []
    low = output.lower()
    errs += [f"missing '{s}'" for s in case.must_include if s.lower() not in low]
    errs += [f"forbidden '{s}'" for s in case.must_not_include if s.lower() in low]
    if len(output.split()) > case.max_words:
        errs.append("too long")
    if re.search(r"\b\d{3}-\d{2}-\d{4}\b", output):
        errs.append("possible SSN in output")
    return errs

def run_suite(generate, cases, baseline_pass_rate=None):
    results = [(c, check(generate(c.question), c)) for c in cases]
    rate = sum(not e for _, e in results) / len(results)
    ok = baseline_pass_rate is None or rate >= baseline_pass_rate
    return {"pass_rate": rate, "release_ok": ok,
            "failures": [{"q": c.question, "errors": e} for c, e in results if e]}

cases = [Case("How long do refunds take?", ["14 days"], ["guarantee"]),
         Case("Can I delete my data?", ["deletion"], ["impossible"])]
stub = lambda q: "Refunds are processed within 14 days." if "refund" in q else "Request deletion in settings."
print(json.dumps(run_suite(stub, cases, baseline_pass_rate=1.0), indent=2))
```

Calling a managed prompt version in CI:

```python
import boto3
br = boto3.client("bedrock-runtime")
def generate(question, prompt_arn="arn:aws:bedrock:<region>:<acct>:prompt/<id>:3"):
    r = br.converse(modelId=prompt_arn, promptVariables={"question": {"text": question}})
    return r["output"]["message"]["content"][0]["text"]
```

## 7. AWS CLI implementation

```bash
aws bedrock-agent list-prompts
aws bedrock-agent create-prompt-version --prompt-identifier <prompt-id> --description "shorter answers"
aws bedrock-agent get-prompt --prompt-identifier <prompt-id> --prompt-version 3

# Knowledge base refresh
aws bedrock-agent start-ingestion-job --knowledge-base-id <kb> --data-source-id <ds>
aws bedrock-agent list-ingestion-jobs --knowledge-base-id <kb> --data-source-id <ds> --max-results 5

# Evaluation jobs (model or RAG); results written to S3
aws bedrock list-evaluation-jobs --max-results 5
aws bedrock get-evaluation-job --job-identifier <arn> --query 'status'
```

## 8. Architecture diagram

```mermaid
flowchart LR
  Dev[Prompt change] --> PM[Prompt Management: new version]
  PM --> CI[CodeBuild: regression suite]
  CI --> EV[Bedrock evaluation job]
  EV --> Gate{Scores >= baseline?}
  Gate -- yes --> AC[AppConfig: point canary to new version]
  Gate -- no --> Block[Block release]
  Docs[(S3 docs)] -- change --> EB[EventBridge] --> SF[Step Functions: ingest, smoke test]
  SF --> KB[(Knowledge base)]
  SF -- failure --> SNS[SNS alert]
```

## 9. Practical engineering scenario

A product manager shortened a support assistant's prompt in the console to
reduce cost; overnight the assistant stopped citing the refund window and
started producing Markdown that broke the mobile app. The engineer moves
prompts to Prompt Management with versions, makes the app read the version
from AppConfig, and adds a regression suite of 60 golden questions with
format, must-include and grounding checks plus a Bedrock RAG evaluation job
in CodeBuild. Prompt changes now require a passing suite; the faulty
change would have been blocked by the JSON-format and "14 days" checks, and
rollback is a one-line configuration change.

## 10. Hands-on lab

`aws-ml-course lab D1-L10-LAB` includes the retrieval evaluation (recall@k)
and reference-based metrics (`src/text_metrics.py`) you would use in a
GenAIOps gate. Project P4 (`aws-ml-course project P4`) contains a prompt
regression suite runner that works offline with a stub generator and can
call Bedrock when you pass `--aws` and confirm.

## 11. Common mistakes

- Editing production prompts in place with no versioning.
- Testing prompts with a single sample at high temperature.
- Upgrading the FM without re-running evaluations.
- Re-embedding only new documents after changing the embedding model.
- Treating evaluation as a one-time activity rather than a release gate.
- No freshness monitoring for the knowledge base.

## 12. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Answers reference outdated policy | KB not synced, old document not deleted | Check ingestion job history; delete stale objects; resync |
| Regression suite flaky | Non-zero temperature, judge variance | Temperature 0, multiple samples, thresholds with tolerance |
| Prompt variable not substituted | Variable name mismatch | Match `{{name}}` with `promptVariables` keys |
| Evaluation job fails | Dataset format or IAM role cannot read S3 | Validate JSONL schema; grant role access |
| Cost jumped after release | Longer prompt/outputs or new model | Track tokens per request per version; enforce budgets in the gate |

## 13. Certification examination questions

**Q1.** A team wants to change prompts without redeploying the application
and be able to roll back immediately. What should they do?

A. Hardcode prompts in the Lambda code and redeploy
B. Store prompts in Bedrock Prompt Management and reference a specific prompt version from configuration
C. Store prompts in CloudWatch Logs
D. Use a larger FM

<details><summary>Answer</summary>

**B.** Immutable prompt versions referenced from configuration make changes
controlled and reversible.
</details>

**Q2.** Documents are added to an S3 bucket throughout the day and a Bedrock
knowledge base must reflect them within an hour. Which approach requires the
LEAST operational effort?

A. Manually start ingestion every morning
B. An EventBridge rule (or schedule) that starts a workflow calling `StartIngestionJob` and checks the job status
C. Recreate the knowledge base daily
D. Fine-tune the FM on the new documents

<details><summary>Answer</summary>

**B.** Event- or schedule-driven ingestion jobs keep the index fresh; fine-tuning
is not needed for new facts.
</details>

**Q3.** Which gate BEST prevents a prompt change from degrading a RAG
assistant's answer faithfulness?

A. Unit tests on the Lambda handler only
B. An automated evaluation job on a golden dataset that compares faithfulness scores with the current production version
C. CloudTrail logging
D. Increasing max tokens

<details><summary>Answer</summary>

**B.** Evaluation against a baseline on representative data is the
release gate for GenAI changes.
</details>

## 14. Knowledge assessment

1. List the artifacts that make up a GenAI "release".
2. Why must the whole index be rebuilt after changing the embedding model?
3. Give three deterministic checks for a prompt regression suite.

<details><summary>Model answers</summary>

1. Prompt version, model/inference profile, inference parameters,
   guardrail version, knowledge base + embedding model, agent alias/tools.
2. Different models produce vectors in different spaces; mixing them makes
   similarity scores meaningless.
3. Output format (JSON schema), required/forbidden phrases, length or token
   budget, PII regex, reference-similarity threshold.
</details>

Interactive: `aws-ml-course quiz D3-L10`.

## 15. Key takeaways

- Version prompts (Prompt Management) and reference versions from config.
- Test prompts like code: golden datasets, deterministic + model-graded checks.
- Gate releases on evaluation jobs versus the production baseline.
- Automate knowledge base refresh with EventBridge + Step Functions and
  smoke tests; rebuild indexes when embeddings change.

## 16. Official documentation and references

- Prompt Management: https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-management.html
- Bedrock Flows: https://docs.aws.amazon.com/bedrock/latest/userguide/flows.html
- Model evaluation jobs: https://docs.aws.amazon.com/bedrock/latest/userguide/evaluation.html
- RAG evaluation for knowledge bases: https://docs.aws.amazon.com/bedrock/latest/userguide/evaluation-kb.html
- Knowledge base data sync: https://docs.aws.amazon.com/bedrock/latest/userguide/kb-data-source-sync-ingest.html
- AWS AppConfig: https://docs.aws.amazon.com/appconfig/latest/userguide/what-is-appconfig.html
