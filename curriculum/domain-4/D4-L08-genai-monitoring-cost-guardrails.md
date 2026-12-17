# D4-L08 · Monitoring, Cost Control, and Guardrails for FM and Agent Workloads

> **Domain 4 · Tasks 4.1, 4.2 and 4.3** · ~75 minutes · Related: `D1-L10-LAB`, Project P5
> Exam scope: **MLA-C02 new content**. Builds on D3-L09 and D3-L10.

## 1. Lesson overview

Generative AI applications fail in new ways: they hallucinate, leak
sensitive data, follow malicious instructions hidden in documents, call the
wrong tool, or quietly multiply token spend. This lesson covers operating FM
and agent workloads on AWS: **Amazon Bedrock Guardrails** (content filters,
denied topics, word filters, sensitive information filters, contextual
grounding checks, automated reasoning checks, prompt attack detection),
model invocation logging, CloudWatch metrics for Bedrock and AgentCore,
quality monitoring for RAG and agents, token-cost management, and security
controls against prompt injection and data exfiltration.

## 2. Learning objectives

1. Configure Bedrock Guardrails policies and apply them to model calls,
   knowledge bases and agents, or standalone with `ApplyGuardrail`.
2. Enable model invocation logging and use Bedrock CloudWatch metrics
   (invocations, latency, token counts, throttles) to monitor workloads.
3. Monitor quality in production: groundedness, retrieval relevance, user
   feedback, agent task success, and trace-level observability.
4. Control cost: token budgets, model selection/routing, prompt caching,
   batch inference, Provisioned Throughput sizing, and tagging with
   application inference profiles.
5. Mitigate GenAI security risks (prompt injection, sensitive data
   disclosure, excessive agency) with layered controls.

## 3. Technical foundations

**Bedrock Guardrails policies.**

| Policy | Purpose |
|---|---|
| Content filters | Block hate, insults, sexual, violence, misconduct at configurable strength, for prompts and responses (text and images) |
| Prompt attack filter | Detect jailbreaks and prompt injection in user input |
| Denied topics | Natural-language definitions of topics to refuse (e.g. investment advice) |
| Word filters | Exact words/phrases, profanity |
| Sensitive information filters | Detect PII types (block or mask/anonymise) and custom regex |
| Contextual grounding check | Score whether a response is grounded in the provided source and relevant to the query; block below thresholds |
| Automated Reasoning checks | Validate responses against formal policy rules |

A guardrail has versions; applications reference a guardrail ID + version
in `Converse`/`InvokeModel`, knowledge base `RetrieveAndGenerate`, or agent
configuration. `ApplyGuardrail` evaluates text without calling a model (for
self-hosted models or other providers).

**Model invocation logging** sends full request/response bodies (and
metadata) to CloudWatch Logs and/or S3. It is off by default and is
configured per account and Region. Because it may contain sensitive data,
encrypt destinations with KMS and restrict access.

**Bedrock CloudWatch metrics** (namespace `AWS/Bedrock`, by `ModelId`):
`Invocations`, `InvocationLatency`, `InputTokenCount`, `OutputTokenCount`,
`InvocationClientErrors`, `InvocationServerErrors`, `InvocationThrottles`.
Guardrail interventions are also published as metrics.
AgentCore Observability provides traces/spans for agent steps, tool calls
and memory operations through CloudWatch (OpenTelemetry compatible).

## 4. Detailed explanations

### Quality monitoring for RAG and agents

| Signal | How |
|---|---|
| Groundedness / hallucination | Contextual grounding check scores; sampled LLM-as-judge evaluations on logged traffic |
| Retrieval quality | Log retrieved chunk IDs and scores; track "no relevant result" rate; periodic RAG evaluation jobs |
| User satisfaction | Thumbs up/down, escalation-to-human rate |
| Agent success | Task completion rate, steps per task, tool error rate, loops (max iterations hit) |
| Safety | Guardrail intervention rate by policy; spikes may indicate an attack or a too-strict policy |
| Drift | Changes in query topics (embedding cluster distribution), new document types |

### Cost control

- **Measure**: `InputTokenCount`/`OutputTokenCount` per application; create
  **application inference profiles** to tag and attribute usage per team or
  application, then use cost allocation tags.
- **Reduce tokens**: shorter system prompts, retrieve fewer but better
  chunks, cap `maxTokens`, summarise conversation history.
- **Prompt caching**: cache long, repeated prompt prefixes (system prompt,
  large documents) on supported models to reduce cost and latency.
- **Model routing**: smaller/cheaper models for easy requests; Bedrock
  Intelligent Prompt Routing can route within a model family.
- **Batch inference** for offline work; **Provisioned Throughput** only when
  utilisation is high and steady.
- **Guard against runaway agents**: maximum iterations, timeouts, per-user
  quotas (API Gateway usage plans), Budgets and anomaly alerts.

### Security: layered defence

| Risk | Controls |
|---|---|
| Direct prompt injection / jailbreak | Guardrails prompt attack filter, input validation, system prompt hardening |
| Indirect prompt injection (malicious text in retrieved docs or web pages) | Treat retrieved content as data (tag it, don't execute instructions), guardrails on tool inputs/outputs, restrict tool permissions |
| Sensitive data disclosure | PII filters (mask/block), metadata filtering per tenant in KBs, least-privilege tool roles |
| Excessive agency | Narrow action groups, human confirmation for destructive actions (Bedrock Agents user confirmation, return of control), AgentCore Policy |
| Data exfiltration | VPC endpoints, egress controls, no arbitrary URL fetch tools |
| Credential misuse | IAM roles, scoped model ARNs, `bedrock:GuardrailIdentifier` IAM condition to require guardrails |
| Audit | CloudTrail for Bedrock API calls; invocation logs with KMS and restricted access |

## 5. AWS service architecture

The application calls Bedrock through a VPC endpoint with a guardrail
version attached. Model invocation logging writes to a KMS-encrypted S3
bucket (retained 90 days) and CloudWatch Logs (14 days, restricted access).
A CloudWatch dashboard shows invocations, p95 latency, token counts,
throttles and guardrail interventions per application inference profile.
A nightly job samples 200 conversations from the logs and runs an LLM-as-
judge evaluation for groundedness and helpfulness; scores are published as
custom metrics with alarms. AWS Budgets and Cost Anomaly Detection track
Bedrock spend per tag. AgentCore Observability traces agent sessions.

## 6. Python implementation

Using a guardrail with the Converse API and checking interventions:

```python
import boto3
br = boto3.client("bedrock-runtime")

resp = br.converse(
    modelId="<model-or-inference-profile-id>",
    messages=[{"role": "user", "content": [{"text": "My card is 4111 1111 1111 1111, why was I charged?"}]}],
    guardrailConfig={"guardrailIdentifier": "<guardrail-id>", "guardrailVersion": "3", "trace": "enabled"})
print(resp["stopReason"])            # 'guardrail_intervened' when blocked
print(resp.get("trace", {}).get("guardrail", {}).keys())

# Standalone check (e.g., for a self-hosted model's output)
check = br.apply_guardrail(guardrailIdentifier="<guardrail-id>", guardrailVersion="3", source="OUTPUT",
                           content=[{"text": {"text": "Call me at 555-0100"}}])
print(check["action"], check["outputs"])
```

A token budget tracker that runs locally on logged usage:

```python
from collections import defaultdict

def spend(usage_records, prices):            # prices per 1K tokens: {"model": (in, out)}
    by_app = defaultdict(float)
    for r in usage_records:
        p_in, p_out = prices[r["model"]]
        by_app[r["app"]] += r["input_tokens"] / 1000 * p_in + r["output_tokens"] / 1000 * p_out
    return dict(by_app)

def over_budget(by_app, budgets):
    return {a: round(v, 2) for a, v in by_app.items() if v > budgets.get(a, float("inf"))}
```

## 7. AWS CLI implementation

```bash
aws bedrock create-guardrail --name mla-support --blocked-input-messaging "Sorry, I can't help with that." \
  --blocked-outputs-messaging "Sorry, I can't share that." \
  --content-policy-config file://content.json --sensitive-information-policy-config file://pii.json \
  --contextual-grounding-policy-config '{"filtersConfig":[{"type":"GROUNDING","threshold":0.75},{"type":"RELEVANCE","threshold":0.5}]}'
aws bedrock create-guardrail-version --guardrail-identifier <id>

aws bedrock put-model-invocation-logging-configuration --logging-config file://logging.json
aws bedrock get-model-invocation-logging-configuration

aws cloudwatch get-metric-statistics --namespace AWS/Bedrock --metric-name OutputTokenCount \
  --dimensions Name=ModelId,Value=<model-id> --start-time 2026-12-15T00:00:00Z \
  --end-time 2026-12-16T00:00:00Z --period 3600 --statistics Sum

aws bedrock create-inference-profile --inference-profile-name support-app \
  --model-source copyFrom=<foundation-model-or-profile-arn> --tags key=Project,value=support
```

## 8. Architecture diagram

```mermaid
flowchart LR
  U[User] --> APIGW[API Gateway: auth, quotas]
  APIGW --> App[App / Agent runtime]
  App -- guardrail id+version --> BR[Bedrock via VPC endpoint]
  BR --> GR{Guardrails: prompt attack, PII, topics, grounding}
  GR --> FM[FM]
  BR --> Log[(Invocation logs: S3 + CW Logs, KMS)]
  BR --> CW[CloudWatch AWS/Bedrock metrics]
  App --> OBS[AgentCore Observability traces]
  Log --> Eval[Nightly sampled evaluation] --> CW
  CW --> Al[Alarms + Budgets + Anomaly Detection]
```

## 9. Practical engineering scenario

A customer-support agent went live and within a week: one user tricked it
into revealing another customer's order (a tool returned data without a
tenant check), spend tripled because a loop called the same tool 30 times,
and some answers cited policies that did not exist. The engineer adds a
guardrail with the prompt attack filter, PII masking and a contextual
grounding threshold of 0.75; fixes the tool to scope queries by the
authenticated customer ID and requires user confirmation for refunds;
caps agent iterations and adds per-user quotas; enables invocation logging
with KMS; and creates alarms on guardrail interventions, tokens per
session and nightly groundedness scores. A tagged application inference
profile shows the support app's cost separately in Cost Explorer.

## 10. Hands-on lab

`aws-ml-course lab D1-L10-LAB` provides local retrieval and text metrics
used for groundedness checks, and a JSONL validator with PII detection.
Project P5 (`aws-ml-course project P5`) includes a local "guardrail"
simulation (PII masking, denied topics, prompt-injection heuristics,
grounding score via token overlap) applied to sample conversations, a
token-spend report, and – with `--aws` and confirmation – a call to
`ApplyGuardrail` on a guardrail you specify.

## 11. Common mistakes

- Relying on the system prompt alone for safety.
- Enabling invocation logging without KMS and access restrictions (logs
  contain user prompts and outputs).
- Giving agent tools broad IAM permissions or no tenant scoping.
- Using thresholds so strict that guardrails block legitimate requests
  (monitor intervention rates and sample blocked requests).
- Tracking cost per account only, with no per-application attribution.
- No iteration/time limits on agents.

## 12. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Many legitimate answers blocked | Grounding threshold or content filter too strict | Review traces, tune per policy, test on golden set |
| PII appearing in logs | Invocation logging captures raw prompts | Mask before sending, restrict log access, shorter retention |
| `ThrottlingException` spikes | Bursts beyond quota | Backoff, cross-Region profiles, quota increase, queueing |
| Token cost jump | Longer contexts, more chunks, agent loops | Token metrics per app; cap chunks/maxTokens; iteration limits; prompt caching |
| Guardrail not applied | App not passing guardrail config | Enforce with IAM condition `bedrock:GuardrailIdentifier` |

## 13. Certification examination questions

**Q1.** A RAG assistant sometimes produces answers that are not supported by
the retrieved documents. Which Bedrock feature can detect and block such
responses at run time?

A. Content filters
B. Contextual grounding check in Bedrock Guardrails
C. Word filters
D. Model invocation logging

<details><summary>Answer</summary>

**B.** Contextual grounding scores responses against the source and query and
blocks those below thresholds.
</details>

**Q2.** A company must keep a record of every prompt and response sent to
Bedrock models for audit, with encryption. What should it configure?

A. CloudTrail management events only
B. Bedrock model invocation logging to S3/CloudWatch Logs encrypted with KMS
C. AWS X-Ray
D. CloudWatch metrics

<details><summary>Answer</summary>

**B.** CloudTrail records API calls but not prompt/response bodies;
invocation logging captures them.
</details>

**Q3.** Finance needs Bedrock spend broken down by application, with the
LEAST effort. What should the engineer use?

A. One AWS account per application
B. Application inference profiles with cost allocation tags
C. A Lambda function that estimates tokens
D. Provisioned Throughput

<details><summary>Answer</summary>

**B.** Application inference profiles can be tagged so usage is attributed in
cost reports.
</details>

## 14. Knowledge assessment

1. Name five Bedrock Guardrails policy types.
2. What is indirect prompt injection and one mitigation?
3. List three ways to reduce token cost without changing the use case.

<details><summary>Model answers</summary>

1. Content filters, prompt attack filter, denied topics, word filters,
   sensitive information filters, contextual grounding, automated reasoning.
2. Malicious instructions embedded in retrieved content or tool output that
   the model follows; mitigate by treating retrieved text as data,
   applying guardrails to tool outputs, and limiting tool permissions.
3. Shorter prompts/history summarisation, fewer/better chunks, `maxTokens`
   caps, prompt caching, smaller model routing, batch inference for offline
   jobs.
</details>

Interactive: `aws-ml-course quiz D4-L08`.

## 15. Key takeaways

- Guardrails provide layered, versioned safety policies for inputs and outputs.
- Invocation logging (with KMS) + `AWS/Bedrock` metrics + traces give
  observability; CloudTrail gives API audit.
- Monitor groundedness, retrieval quality, feedback and agent success.
- Control cost with token metrics, application inference profiles, caching,
  routing, batch and limits.
- Defend against prompt injection and excessive agency with least privilege
  and human confirmation.

## 16. Official documentation and references

- Bedrock Guardrails: https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails.html
- Contextual grounding check: https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails-contextual-grounding-check.html
- ApplyGuardrail API: https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails-use-independent-api.html
- Model invocation logging: https://docs.aws.amazon.com/bedrock/latest/userguide/model-invocation-logging.html
- Bedrock CloudWatch metrics: https://docs.aws.amazon.com/bedrock/latest/userguide/monitoring.html
- Application inference profiles: https://docs.aws.amazon.com/bedrock/latest/userguide/inference-profiles.html
- Prompt caching: https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html
- AgentCore Observability: https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability.html
- Prompt injection security: https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-injection.html
