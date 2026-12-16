# D2-L09 · Foundation Models on Amazon Bedrock: Selection, Prompt Engineering, RAG Patterns, and Fine-tuning

> **Domain 2 · Tasks 2.1, 2.2** · ~90 minutes · Related lab: `D1-L10-LAB`
> Exam scope: **new in MLA-C02** (skills 2.1.1, 2.1.2, 2.1.4, 2.1.5, 2.1.7, 2.2.8, 2.2.9).

## 1. Lesson overview

Foundation models (FMs) are large models pre-trained on broad data that can
be adapted to many tasks. Amazon Bedrock provides serverless access to FMs
from Amazon and other providers through a single API, plus managed RAG
(Knowledge Bases), agents, guardrails, evaluations and customisation. An ML
engineer must choose a model, decide between prompting, RAG and fine-tuning,
and engineer prompts and retrieval for quality, latency and cost. This lesson
covers those decisions.

## 2. Learning objectives

1. Select an FM using task fit, modality, context window, latency, cost,
   language support, customisability and evaluation results.
2. Apply prompt-engineering techniques: system prompts, instructions,
   zero/few-shot examples, structured output, chain-of-thought style
   reasoning, prompt templates; tune inference parameters.
3. Choose among prompting, RAG, fine-tuning, continued pre-training and
   distillation (customisation decision tree).
4. Select RAG architecture patterns: basic retrieve-then-generate, hybrid
   search, metadata filtering, reranking, query reformulation, agentic RAG.
5. Optimise retrieval components and embedding models (skill 2.2.9).

## 3. Technical foundations

**Tokens and context.** FMs read and write *tokens* (sub-word pieces; roughly
¾ of an English word). Each model has a **context window** (max input +
output tokens). Bedrock on-demand pricing is per input and output token;
output tokens are usually more expensive.

**Inference parameters.**

| Parameter | Effect |
|---|---|
| `temperature` | Randomness of sampling; 0–0.3 for factual/extraction, higher for creative |
| `topP` (nucleus) | Sample from the smallest token set with cumulative probability P |
| `topK` (some models) | Sample from the K most likely tokens |
| `maxTokens` | Upper bound on output length (cost/latency control) |
| `stopSequences` | Strings that end generation |

**Hallucination.** FMs generate plausible text, not verified facts. Grounding
with retrieved context (RAG), instructing the model to answer only from
context, requiring citations, low temperature, and contextual grounding
checks in Guardrails reduce it.

## 4. Detailed explanations

### Model selection (skill 2.1.1, 2.1.7)

1. **Task and modality:** text generation, chat, summarisation, code,
   embeddings, image generation, multimodal input (images/documents).
2. **Quality:** run Bedrock model evaluations (automatic metrics or
   LLM-as-a-judge or human) on *your* task data (D2-L10).
3. **Latency:** smaller models (e.g., "lite/micro/haiku"-class models) respond
   faster; streaming improves perceived latency; latency-optimised inference
   options exist for some models.
4. **Cost:** tokens × price; consider prompt caching, batch inference
   (discounted, asynchronous), smaller models, or distillation.
5. **Context window** for long documents; **languages**; **customisation
   support**; **data governance** (Bedrock does not use your prompts to train
   base models; traffic stays in AWS; Regions and cross-Region inference
   profiles).

### Customisation decision tree (skill 2.1.2, 2.2.8)

| Approach | Changes | Needs | Use when |
|---|---|---|---|
| Prompt engineering | Nothing in the model | Examples, templates | Always first; behaviour/format fixes |
| RAG | Context supplied at runtime | Documents + vector store | Knowledge is private, large or changes often; need citations |
| Fine-tuning (supervised) | Model weights (often adapter/LoRA style) | Labelled prompt–response pairs | Consistent style/format/task behaviour prompts can't achieve; domain-specific tasks |
| Continued pre-training | Weights on unlabelled domain text | Large domain corpus | Specialised vocabulary (legal, medical) |
| Distillation | Smaller student learns from teacher | Prompts (teacher generates responses) | Cut cost/latency while keeping quality on a task |

Rule of thumb: **knowledge → RAG; behaviour/format → fine-tune; start with
prompts**. Fine-tuning doesn't reliably add fresh facts and must be redone
when knowledge changes; RAG updates by re-indexing. Customised Bedrock models
are served via Provisioned Throughput or, for supported models, on-demand
custom model deployment — factor that cost in. On SageMaker JumpStart you can
fine-tune open models yourself, including parameter-efficient fine-tuning
(**PEFT**, e.g. **LoRA**: train small low-rank adapter matrices instead of all
weights — less memory, less catastrophic forgetting).

### Prompt engineering techniques

- **System prompt** sets role, rules, tone and output format.
- **Clear instructions + delimiters** (XML tags or headings) separate
  instructions from data — also a defence against prompt injection.
- **Few-shot examples** demonstrate format and edge cases.
- **Structured output:** request JSON matching a schema; validate it; Bedrock
  Converse API **tool use** can enforce structured arguments.
- **Step-by-step reasoning** for complex tasks; ask for the final answer in a
  fixed field.
- **Prompt templates** with variables, versioned in **Bedrock Prompt
  Management** (D3-L10).

### RAG architecture patterns (skill 2.1.5)

1. **Basic RAG:** embed query → top-k vector search → stuff chunks into
   prompt → generate (Knowledge Bases `RetrieveAndGenerate`).
2. **Hybrid search:** combine semantic vectors with keyword (BM25) scoring —
   better for IDs, product codes, rare terms (OpenSearch supports hybrid).
3. **Metadata filtering:** restrict by tenant, product, date, permissions.
4. **Reranking:** retrieve 50 candidates, rerank with a cross-encoder
   reranker model (Bedrock offers rerank models), keep top 5 — higher
   precision.
5. **Query reformulation / decomposition:** rewrite conversational follow-ups
   into standalone queries; split multi-part questions (Knowledge Bases
   supports query decomposition).
6. **Agentic RAG:** an agent decides when and which knowledge base or tool to
   call (D3-L09).
7. **GraphRAG** **[Advanced]:** use entity relationships (Neptune Analytics).

### Optimising retrieval (skill 2.2.9)

Tune: chunk size/overlap/strategy (D1-L10), embedding model and dimension,
number of results (k), hybrid weighting, reranker on/off, metadata, and prompt
template that instructs the FM how to use the context. Measure with a fixed
evaluation set: **context recall/precision** for retrieval, **faithfulness**
and **answer relevance** for generation (D2-L10).

## 5. AWS service architecture

```
App ──Converse / InvokeModel──► Amazon Bedrock (FM: Amazon Nova, Anthropic Claude, Meta Llama, Mistral, ...)
 │                                 ▲ Guardrails (input/output)        ▲ Prompt Management (versioned templates)
 └──RetrieveAndGenerate──► Knowledge Base ─► vector store (OpenSearch Serverless / pgvector / S3 Vectors)
                                      └─► optional rerank model, metadata filters, query decomposition
Customization: S3 JSONL ─► Bedrock customization job ─► custom model ─► Provisioned Throughput / on-demand deployment
Open models: SageMaker JumpStart ─► fine-tune (LoRA) ─► SageMaker endpoint
```

IAM: `bedrock:InvokeModel`/`InvokeModelWithResponseStream`/`Converse` scoped
to model ARNs (or inference profile ARNs); `bedrock:RetrieveAndGenerate`,
`bedrock:Retrieve` on the knowledge base. Model access must be enabled for the
account (console "Model access").

## 6. Python implementation

Converse API with a system prompt, few-shot example and parameters:

```python
import json, boto3
brt = boto3.client("bedrock-runtime")
MODEL_ID = "amazon.nova-lite-v1:0"   # choose per evaluation; some models need an inference profile ID

system = [{"text": "You are a billing support assistant. Answer ONLY from the provided context. "
                   "If the answer is not in the context, say you don't know. Reply in JSON: "
                   '{"answer": str, "source_ids": [str]}'}]
messages = [
    {"role": "user", "content": [{"text": "<context id='refund-policy'>Refunds within 30 days...</context>\n"
                                          "<question>Can I get a refund after 45 days on a monthly plan?</question>"}]},
]
resp = brt.converse(modelId=MODEL_ID, system=system, messages=messages,
                    inferenceConfig={"temperature": 0.1, "topP": 0.9, "maxTokens": 300})
text = resp["output"]["message"]["content"][0]["text"]
usage = resp["usage"]          # inputTokens, outputTokens → cost tracking (D4-L08)
answer = json.loads(text)      # validate structure; retry or fail gracefully if invalid
```

RAG with a Knowledge Base, metadata filter and citations:

```python
agent_rt = boto3.client("bedrock-agent-runtime")
resp = agent_rt.retrieve_and_generate(
    input={"text": "What credits do premium customers get below 99.0% availability?"},
    retrieveAndGenerateConfiguration={
        "type": "KNOWLEDGE_BASE",
        "knowledgeBaseConfiguration": {
            "knowledgeBaseId": kb_id,
            "modelArn": f"arn:aws:bedrock:{region}::foundation-model/{MODEL_ID}",
            "retrievalConfiguration": {"vectorSearchConfiguration": {
                "numberOfResults": 5, "overrideSearchType": "HYBRID",
                "filter": {"equals": {"key": "category", "value": "Support"}}}},
        },
    },
)
print(resp["output"]["text"])
for c in resp["citations"]:
    print([ref["location"] for ref in c["retrievedReferences"]])
```

Start a fine-tuning (model customisation) job:

```python
bedrock = boto3.client("bedrock")
bedrock.create_model_customization_job(
    jobName="mla-support-ft-001", customModelName="support-tone-v1",
    roleArn=customization_role_arn, baseModelIdentifier=base_model_id,
    customizationType="FINE_TUNING",
    trainingDataConfig={"s3Uri": f"s3://{bucket}/ft/train.jsonl"},
    validationDataConfig={"validators": [{"s3Uri": f"s3://{bucket}/ft/validation.jsonl"}]},
    outputDataConfig={"s3Uri": f"s3://{bucket}/ft/output/"},
    hyperParameters={"epochCount": "2", "learningRate": "0.00001", "batchSize": "8"},
)
```

Hyperparameter names and data schemas vary by base model — check the model's
customisation page before running.

## 7. AWS CLI implementation

```bash
aws bedrock list-foundation-models --by-output-modality TEXT \
  --query 'modelSummaries[].{id:modelId,provider:providerName,custom:customizationsSupported}' --output table
aws bedrock list-inference-profiles --query 'inferenceProfileSummaries[].inferenceProfileId' | head
aws bedrock-runtime converse --model-id amazon.nova-lite-v1:0 \
  --messages '[{"role":"user","content":[{"text":"Give 3 bullet tips for writing prompts."}]}]' \
  --inference-config '{"maxTokens":200,"temperature":0.2}'
aws bedrock list-model-customization-jobs --status-equals InProgress
```

## 8. Architecture diagram

```mermaid
flowchart TD
  NEED[GenAI requirement] --> P{Prompting meets quality?}
  P -->|yes| SHIP[Prompt template + Guardrails]
  P -->|no| K{Missing private or changing knowledge?}
  K -->|yes| RAG[RAG: Knowledge Base<br/>hybrid search, filters, rerank]
  K -->|no| B{Need consistent behaviour/format/style?}
  B -->|yes| FT[Fine-tune / LoRA]
  B -->|domain vocabulary| CPT[Continued pre-training]
  RAG --> COST{Too slow/expensive?}
  FT --> COST
  COST -->|yes| DIST[Smaller model or distillation, caching, batch]
```

## 9. Practical engineering scenario

A bank's assistant must answer from 5,000 frequently updated policy documents
in a formal tone, respond within 2 seconds, and never reveal account numbers.

**Design.** Prompting alone lacks the knowledge → **RAG** with a Knowledge
Base (hybrid search, `product` metadata filters, reranking). Tone issues
remain after prompt iteration → small **fine-tune** of a fast model on 2,000
curated tone examples (behaviour, not facts). **Guardrails** filter PII and
check grounding (D4-L08). Latency: smaller model, streaming responses, top-5
reranked chunks to shorten prompts. Cost: prompt caching for the long system
prompt; nightly batch inference for document summaries. Every change is
evaluated on a fixed question set before release (D2-L10, D3-L10).

## 10. Hands-on lab

`D1-L10-LAB` builds the retrieval side (chunking, vectors, recall@k) offline.
Its optional AWS step calls Bedrock embeddings; extend it with the Converse
code above to generate grounded answers from the top-k chunks (costs
fractions of a cent per call). Track input/output tokens from `usage`.

## 11. Common mistakes

- Fine-tuning to add facts that change weekly (use RAG).
- High temperature for factual extraction.
- Stuffing 50 chunks into the prompt (cost, latency, "lost in the middle").
- Not validating JSON output from the model.
- Ignoring that customised models need provisioned/custom deployment capacity
  (fixed cost).
- Comparing models on generic benchmarks instead of your task data.

## 12. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `AccessDeniedException` on invoke | Model access not granted or IAM scope | Enable model access; allow model/inference-profile ARN |
| `ValidationException: on-demand throughput isn't supported` | Model requires an inference profile | Use the cross-Region inference profile ID |
| `ThrottlingException` | Tokens-per-minute/requests quota | Backoff, cross-Region inference profiles, quota increase, provisioned throughput |
| Answers ignore retrieved context | Prompt doesn't instruct grounding; irrelevant chunks | Stronger instructions, reranking, fewer better chunks |
| Fine-tuned model worse on general tasks | Catastrophic forgetting/overfitting | Fewer epochs, lower LR, more diverse data |

## 13. Certification examination questions

**Q1.** A company wants an assistant to answer questions using internal
documents that change daily, with source citations, with the LEAST
operational overhead. What should the engineer use?

A. Fine-tune an FM daily on the documents.
B. Amazon Bedrock Knowledge Bases with RetrieveAndGenerate.
C. Train a custom transformer on SageMaker.
D. Increase the model's temperature.

<details><summary>Answer</summary>

**B.** Managed RAG keeps knowledge current through ingestion syncs and returns
citations. Daily fine-tuning (A) is costly and doesn't guarantee factual
recall; C is high effort; D increases randomness.
</details>

**Q2.** RAG retrieval misses documents when users search for exact product
codes like "XK-4471". Which change MOST likely helps?

A. Use hybrid (semantic + keyword) search.
B. Increase temperature.
C. Remove metadata.
D. Reduce the number of retrieved results to 1.

<details><summary>Answer</summary>

**A.** Keyword matching handles exact identifiers that embeddings represent
poorly.
</details>

**Q3.** An FM's answers are correct but must always follow a company-specific
format and tone that prompt engineering cannot make consistent. Which
approach fits BEST?

A. RAG
B. Supervised fine-tuning with examples of the desired outputs
C. Continued pre-training on unlabeled web data
D. Increase maxTokens

<details><summary>Answer</summary>

**B.** Fine-tuning adapts behaviour and format using labelled examples. RAG (A)
adds knowledge; continued pre-training (C) teaches domain language, not output
style.
</details>

## 14. Knowledge assessment

1. Give the one-line rule for choosing RAG vs fine-tuning.
2. What does reranking add to a RAG pipeline?
3. Which inference parameter would you lower for deterministic extraction?

<details><summary>Model answers</summary>

1. Missing or changing knowledge → RAG; consistent behaviour/format/style →
   fine-tuning; always start with prompt engineering.
2. A second-stage model scores query–chunk relevance precisely, so the
   final top-k given to the FM is more relevant.
3. Temperature (and possibly topP).
</details>

Interactive: `aws-ml-course quiz D2-L09`.

## 15. Key takeaways

- Select FMs on your task data: quality, latency, cost, context, modality.
- Prompt → RAG (knowledge) → fine-tune (behaviour) → distill (cost).
- RAG patterns: hybrid search, metadata filters, reranking, query
  reformulation, agentic retrieval.
- Control cost/latency with model size, max tokens, caching, batch inference.

## 16. Official documentation and references

- Amazon Bedrock User Guide: https://docs.aws.amazon.com/bedrock/latest/userguide/what-is-bedrock.html
- Converse API: https://docs.aws.amazon.com/bedrock/latest/userguide/conversation-inference.html
- Inference parameters: https://docs.aws.amazon.com/bedrock/latest/userguide/inference-parameters.html
- Prompt engineering guidelines: https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-engineering-guidelines.html
- Knowledge Bases RetrieveAndGenerate: https://docs.aws.amazon.com/bedrock/latest/userguide/kb-test-retrieve-generate.html
- Model customization: https://docs.aws.amazon.com/bedrock/latest/userguide/custom-models.html
- Inference profiles: https://docs.aws.amazon.com/bedrock/latest/userguide/inference-profiles.html
- SageMaker JumpStart fine-tuning: https://docs.aws.amazon.com/sagemaker/latest/dg/jumpstart-fine-tune.html
