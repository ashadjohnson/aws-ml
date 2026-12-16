# D3-L09 · Deploying Foundation Models, Knowledge Bases, and Agents

> **Domain 3 · Tasks 3.1 Select deployment infrastructure and 3.2 Provision resources** · ~75 minutes · Related: `D1-L10-LAB`, Project P3
> Exam scope: **MLA-C02 new content** (not on MLA-C01). Builds on D1-L10 (embeddings, RAG data) and D2-L09 (choosing FMs on Amazon Bedrock).

## 1. Lesson overview

Generative AI workloads are deployed differently from classic models. You
usually do not host a foundation model (FM) yourself; you call it through
**Amazon Bedrock**, a fully managed API, or deploy an open-weight model on
**SageMaker AI** (JumpStart, large-model inference containers, inference
components). Around the model you deploy retrieval (**Bedrock Knowledge
Bases** on a vector store), tools and orchestration (**Bedrock Agents** or
**Amazon Bedrock AgentCore**), and safety (**Guardrails**, D4-L08). This
lesson covers the deployment choices, throughput options, RAG
infrastructure and agent deployment patterns that MLA-C02 adds to
Domain 3.

## 2. Learning objectives

1. Choose between Bedrock on-demand, cross-Region inference profiles,
   Provisioned Throughput, batch inference, and self-hosting on SageMaker
   AI endpoints.
2. Provision a Bedrock knowledge base: data source, chunking, embedding
   model, vector store, sync, and the `Retrieve` / `RetrieveAndGenerate` APIs.
3. Compare vector store options and when each fits.
4. Describe Bedrock Agents (action groups, knowledge bases, instructions)
   and AgentCore services (Runtime, Gateway, Memory, Identity, Observability)
   for production agents.
5. Deploy open-weight FMs on SageMaker AI with inference components and
   explain GPU sizing basics.

## 3. Technical foundations

**Ways to consume an FM.**

| Option | What you manage | Billing | Best when |
|---|---|---|---|
| Bedrock on-demand | Nothing (serverless API) | Per input/output token | Variable traffic, quick start |
| Cross-Region inference profile | Nothing; requests routed across Regions | Per token | Higher throughput, burst resilience |
| Bedrock Provisioned Throughput | Commitment to model units | Hourly per model unit (term or no-commit) | Steady high volume; required for some custom models |
| Bedrock batch inference | JSONL in S3, results to S3 | Discounted per token vs on-demand | Large offline jobs |
| Bedrock Custom Model Import | Bring supported open-weight weights | Per model copy time | Use your fine-tuned open model with the Bedrock API |
| SageMaker AI endpoint (JumpStart / LMI / TGI containers) | Instance type, scaling, container | Per instance-hour | Full control, custom weights, VPC isolation, specific GPUs |

**Retrieval-augmented generation (RAG)** retrieves relevant chunks from a
vector index and adds them to the prompt, grounding answers in your data
without retraining. Bedrock Knowledge Bases manage ingestion (parse → chunk
→ embed → store) and retrieval.

**Agents** let an FM plan multi-step tasks, call tools (APIs, Lambda
functions), query knowledge bases, and keep memory. Bedrock Agents is the
managed configuration-based option; AgentCore provides building blocks to
run agents built with any framework (Strands Agents, LangGraph, CrewAI) in
production.

## 4. Detailed explanations

### Knowledge base provisioning

1. **Data source**: S3 (most common), web crawler, Confluence, SharePoint,
   Salesforce, or custom connectors.
2. **Parsing**: default text parsing, or FM-based/advanced parsing for
   tables and images in PDFs.
3. **Chunking strategy**: fixed-size (tokens + overlap), default, hierarchical
   (parent/child chunks), semantic (split by meaning), or none (pre-chunked
   files), or a custom Lambda transformation. See D1-L10 for trade-offs.
4. **Embedding model**: for example Amazon Titan Text Embeddings V2 or Cohere
   Embed; dimension must match the index.
5. **Vector store**: Amazon OpenSearch Serverless (default quick-create),
   Amazon Aurora PostgreSQL with pgvector, Amazon Neptune Analytics
   (GraphRAG), Amazon S3 Vectors (low-cost storage for large, less latency-sensitive
   indexes), and supported third-party stores such as Pinecone, Redis
   Enterprise Cloud and MongoDB Atlas.
6. **Sync** (ingestion job) after data changes; schedule it with
   EventBridge or trigger it on S3 events (D3-L10).
7. **Query**: `Retrieve` returns chunks with scores and source metadata;
   `RetrieveAndGenerate` also calls an FM and returns an answer with
   citations. Metadata filters restrict results (for example by tenant or
   document type). Reranking models can reorder results.

**Choosing a vector store.**

| Need | Option |
|---|---|
| Managed, scalable, hybrid (keyword + vector) search | OpenSearch Serverless / OpenSearch Service |
| Already use PostgreSQL, want SQL joins with vectors | Aurora PostgreSQL pgvector |
| Relationships between entities (GraphRAG) | Neptune Analytics |
| Very large corpora, cost over latency | S3 Vectors |
| Existing third-party store | Pinecone, Redis, MongoDB Atlas |

### Agents

**Bedrock Agents**: define instructions, choose an FM, attach **action
groups** (OpenAPI schema or function definitions backed by Lambda, or
return-of-control to your app), attach knowledge bases, enable memory and
code interpretation. Create an **alias** pointing to a version for
deployment. Use Guardrails on the agent.

**Amazon Bedrock AgentCore** (framework-agnostic, for production):

| Service | Purpose |
|---|---|
| Runtime | Serverless, session-isolated hosting for agents and MCP servers |
| Gateway | Turn APIs and Lambda functions into MCP-compatible tools |
| Memory | Short-term and long-term memory across sessions |
| Identity | Agent identity and OAuth access to third-party services |
| Observability | Traces, metrics and logs of agent steps (CloudWatch, OpenTelemetry) |
| Code Interpreter, Browser | Sandboxed tools |
| Policy and Evaluations | Constrain tool use and assess agent quality |

### Self-hosting on SageMaker AI

- **JumpStart** deploys popular open-weight models with tested configs.
- **Large Model Inference (LMI) containers** (vLLM, TensorRT-LLM backends)
  and Hugging Face TGI containers serve LLMs with continuous batching,
  tensor parallelism and quantization.
- **Inference components** let you place several models (or copies) on one
  endpoint, each with its own CPU/GPU/memory reservation and scaling,
  including scale to zero copies.
- **GPU sizing rule of thumb**: FP16 weights need about 2 bytes per
  parameter (7B ≈ 14 GB) plus KV-cache headroom; quantization (INT8/INT4)
  reduces memory.

### Choosing a deployment

- Need the latest proprietary FMs, no infrastructure → **Bedrock**.
- Strict VPC isolation, custom open weights, specific hardware → **SageMaker
  AI endpoint** (Bedrock also supports VPC interface endpoints via
  PrivateLink for private API access).
- Predictable high throughput on Bedrock → **Provisioned Throughput**.
- Millions of offline documents → **Bedrock batch inference**.

## 5. AWS service architecture

Documents land in S3. A Bedrock knowledge base ingests them (chunking +
Titan embeddings) into OpenSearch Serverless. An application in a private
subnet calls the Bedrock runtime through a VPC interface endpoint:
`RetrieveAndGenerate` for Q&A, or `InvokeAgent` for an agent with action
groups (Lambda functions calling internal APIs). Guardrails filter inputs
and outputs. CloudWatch collects invocation metrics and model invocation
logs go to S3/CloudWatch Logs (D4-L08).

## 6. Python implementation

```python
import boto3
agent_rt = boto3.client("bedrock-agent-runtime")
bedrock = boto3.client("bedrock-runtime")

# 1) Retrieval only (you build the prompt)
hits = agent_rt.retrieve(
    knowledgeBaseId="KB12345678",
    retrievalQuery={"text": "How long do refunds take?"},
    retrievalConfiguration={"vectorSearchConfiguration": {
        "numberOfResults": 4,
        "filter": {"equals": {"key": "doc_type", "value": "policy"}}}})
context = "\n\n".join(r["content"]["text"] for r in hits["retrievalResults"])

# 2) Generation with the Converse API (model-agnostic request format)
resp = bedrock.converse(
    modelId="<model-id-or-inference-profile-id>",
    system=[{"text": "Answer only from the context. Say 'I don't know' otherwise."}],
    messages=[{"role": "user", "content": [{"text": f"Context:\n{context}\n\nQuestion: How long do refunds take?"}]}],
    inferenceConfig={"maxTokens": 300, "temperature": 0.2})
print(resp["output"]["message"]["content"][0]["text"], resp["usage"])

# 3) Managed RAG in one call, with citations
answer = agent_rt.retrieve_and_generate(
    input={"text": "How long do refunds take?"},
    retrieveAndGenerateConfiguration={"type": "KNOWLEDGE_BASE",
        "knowledgeBaseConfiguration": {"knowledgeBaseId": "KB12345678",
                                       "modelArn": "<model-arn>"}})
print(answer["output"]["text"], len(answer["citations"]))
```

Every call above is billable and requires model access in your account; the
course runs equivalent logic locally with TF-IDF retrieval in D1-L10-LAB.

## 7. AWS CLI implementation

```bash
aws bedrock list-foundation-models --by-output-modality TEXT --query 'modelSummaries[].modelId'
aws bedrock list-inference-profiles --query 'inferenceProfileSummaries[].inferenceProfileId'

aws bedrock-agent start-ingestion-job --knowledge-base-id KB12345678 --data-source-id DS12345678
aws bedrock-agent get-ingestion-job --knowledge-base-id KB12345678 --data-source-id DS12345678 \
  --ingestion-job-id <id> --query 'ingestionJob.statistics'

aws bedrock-agent-runtime retrieve --knowledge-base-id KB12345678 \
  --retrieval-query text="How long do refunds take?"

# Batch inference (JSONL in, JSONL out)
aws bedrock create-model-invocation-job --job-name docs-summaries --model-id <model-id> \
  --role-arn <role> --input-data-config s3InputDataConfig={s3Uri=s3://<bucket>/in/} \
  --output-data-config s3OutputDataConfig={s3Uri=s3://<bucket>/out/}
```

## 8. Architecture diagram

```mermaid
flowchart LR
  Docs[(S3 documents)] --> Ing[KB ingestion: parse, chunk, embed]
  Ing --> VS[(Vector store: OpenSearch Serverless / Aurora pgvector / S3 Vectors)]
  App[Application] --> G1[Guardrail input check]
  G1 --> Agent[Bedrock Agent or AgentCore Runtime]
  Agent --> KB[Knowledge base Retrieve]
  KB --> VS
  Agent --> Tools[Action groups / Gateway tools -> Lambda / APIs]
  Agent --> FM[FM via Bedrock: on-demand / inference profile / provisioned]
  FM --> G2[Guardrail output check] --> App
```

## 9. Practical engineering scenario

A support team wants an assistant that answers policy questions and can
check order status. The engineer creates a knowledge base on the policy PDFs
(hierarchical chunking, Titan embeddings, OpenSearch Serverless, metadata
`doc_type` and `region` for filtering) and a Bedrock Agent with one action
group whose Lambda calls the order API with read-only permissions. Traffic
is spiky, so on-demand with a cross-Region inference profile is used rather
than Provisioned Throughput. A nightly EventBridge schedule syncs the
knowledge base. Guardrails block PII in outputs. Later, when an internal
team needs a fine-tuned open-weight model inside a VPC with no internet
access, it is deployed on a SageMaker AI endpoint with an LMI container and
inference components.

## 10. Hands-on lab

Use `aws-ml-course lab D1-L10-LAB`: it chunks the generated support
documents with two strategies, builds a local TF-IDF vector index, measures
retrieval recall@1/@3, and (optional, `--aws`) embeds with Amazon Titan and
calls a Bedrock model after confirmation. Project P3 (`aws-ml-course project
P3`) compares hosting options and costs for classic and FM endpoints.

## 11. Common mistakes

- Buying Provisioned Throughput for spiky, low-volume traffic.
- Changing the embedding model without re-embedding the whole index.
- Forgetting to sync the knowledge base after documents change.
- No metadata filters in multi-tenant RAG, leaking one tenant's documents
  to another.
- Agent action-group Lambdas with broad IAM permissions.
- Self-hosting a large model on a GPU too small for weights plus KV cache.

## 12. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `AccessDeniedException` on InvokeModel | Model access not enabled or IAM missing `bedrock:InvokeModel` for that model/profile | Enable model access; grant the specific model/inference-profile ARNs |
| `ThrottlingException` | Exceeded on-demand quota | Retry with backoff, use a cross-Region inference profile, request quota, or Provisioned Throughput |
| Retrieval returns irrelevant chunks | Poor chunking, no metadata filter, wrong embedding model | Tune chunk size/overlap, hierarchical/semantic chunking, filters, reranking |
| New documents not found | Ingestion job not run or failed | Check ingestion job statistics and failures |
| Agent calls wrong tool | Vague action descriptions/instructions | Improve descriptions, add examples, use Guardrails and AgentCore Policy |
| SageMaker LLM endpoint OOM | GPU memory too small | Larger instance, tensor parallelism, quantization |

## 13. Certification examination questions

**Q1.** A company processes 2 million documents each night to generate
summaries with a Bedrock model. Latency is not important, cost is. Which
option is MOST cost-effective?

A. On-demand `InvokeModel` calls from Lambda
B. Bedrock batch inference with JSONL input in S3
C. Provisioned Throughput with a 6-month commitment
D. A real-time SageMaker endpoint

<details><summary>Answer</summary>

**B.** Batch inference is designed for large offline workloads and is priced
lower than on-demand.
</details>

**Q2.** A team wants managed RAG over documents in S3 with source citations
and minimal custom code. What should they use?

A. Amazon Kendra only
B. Amazon Bedrock Knowledge Bases with `RetrieveAndGenerate`
C. SageMaker batch transform
D. Amazon Comprehend

<details><summary>Answer</summary>

**B.** Knowledge Bases handle ingestion, vector storage and retrieval, and
`RetrieveAndGenerate` returns answers with citations.
</details>

**Q3.** A regulated workload needs a fine-tuned open-weight LLM that runs in
the company's VPC on a specific GPU instance type, with several smaller
models sharing the same endpoint. Which option fits BEST?

A. Bedrock on-demand
B. SageMaker AI endpoint with inference components
C. Bedrock batch inference
D. AWS Lambda with a container image

<details><summary>Answer</summary>

**B.** SageMaker AI gives instance choice, VPC deployment and inference
components for sharing an endpoint among models.
</details>

## 14. Knowledge assessment

1. When is Provisioned Throughput justified?
2. Name four steps of knowledge base ingestion.
3. What problem does AgentCore Gateway solve?

<details><summary>Model answers</summary>

1. Steady, high, predictable volume needing guaranteed throughput, or
   models (such as some customised models) that require it.
2. Connect data source, parse, chunk, embed, store in a vector index (then
   sync on changes).
3. Turning existing APIs and Lambda functions into MCP-compatible tools the
   agent can discover and call securely.
</details>

Interactive: `aws-ml-course quiz D3-L09`.

## 15. Key takeaways

- Bedrock for managed FMs: on-demand, inference profiles, Provisioned
  Throughput, batch inference; SageMaker AI for self-hosted control.
- Knowledge Bases: data source → parse → chunk → embed → vector store → sync
  → Retrieve / RetrieveAndGenerate with filters and citations.
- Agents: Bedrock Agents (managed) or AgentCore (framework-agnostic runtime,
  gateway, memory, identity, observability).
- Size GPUs for weights + KV cache; use inference components to share.

## 16. Official documentation and references

- Amazon Bedrock user guide: https://docs.aws.amazon.com/bedrock/latest/userguide/what-is-bedrock.html
- Knowledge Bases: https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base.html
- Vector store options: https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-setup.html
- Bedrock Agents: https://docs.aws.amazon.com/bedrock/latest/userguide/agents.html
- Amazon Bedrock AgentCore: https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/what-is-bedrock-agentcore.html
- Cross-Region inference: https://docs.aws.amazon.com/bedrock/latest/userguide/cross-region-inference.html
- Provisioned Throughput: https://docs.aws.amazon.com/bedrock/latest/userguide/prov-throughput.html
- Batch inference: https://docs.aws.amazon.com/bedrock/latest/userguide/batch-inference.html
- SageMaker inference components: https://docs.aws.amazon.com/sagemaker/latest/dg/inference-components.html
