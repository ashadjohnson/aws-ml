# D1-L10 · Embeddings, Vector Stores, and RAG Document Preparation

> **Domain 1 · Tasks 1.1, 1.2, 1.3** · ~75 minutes · Lab: `D1-L10-LAB`
> Exam scope: **new in MLA-C02** (skills 1.1.7, 1.1.8, 1.2.5–1.2.9, 1.3.6). Not in MLA-C01.

## 1. Lesson overview

Generative AI applications built on foundation models (FMs) need data
prepared differently from tabular ML. **Retrieval-Augmented Generation (RAG)**
grounds an FM's answer in your documents: documents are split into
**chunks**, each chunk is converted into an **embedding** vector, vectors are
stored in a **vector database**, and at question time the most similar chunks
are retrieved and inserted into the prompt. Fine-tuning and distillation also
need carefully formatted prompt–response datasets. This lesson covers the
data-preparation half of GenAI; D2-L09, D3-L09 and D4-L08 cover modelling,
deployment and operations.

## 2. Learning objectives

1. Explain what an embedding is and how vector similarity search works
   (cosine similarity, k-NN, approximate nearest neighbour indexes).
2. Choose a vector store on AWS: Amazon OpenSearch Service/Serverless, Amazon
   Aurora/RDS for PostgreSQL with pgvector, Amazon S3 Vectors, and others
   supported by Bedrock Knowledge Bases.
3. Prepare documents for RAG: parsing, cleaning, chunking strategies,
   metadata extraction, PII redaction.
4. Prepare datasets for FM fine-tuning, continued pre-training and model
   distillation in JSON Lines.
5. Validate AI training data integrity: prompt–response pair validation,
   deduplication and content-safety screening.

## 3. Technical foundations

**Embeddings.** An embedding model maps text (or images) to a dense vector
(for example 256–1,024 dimensions) such that semantically similar inputs are
close together. Amazon Titan Text Embeddings V2 supports configurable output
dimensions (256, 512, 1,024) and normalisation; Cohere Embed models and Titan
Multimodal Embeddings are also available in Amazon Bedrock. Lower dimensions
mean cheaper storage and faster search at some accuracy cost.

**Similarity.** Cosine similarity `cos(u,v) = u·v / (|u||v|)` ignores vector
length; for normalised vectors it equals the dot product. Euclidean (L2)
distance is the other common metric. Use the metric the embedding model was
trained for.

**Approximate nearest neighbour (ANN).** Exact k-NN compares the query with
every vector (O(n)). ANN indexes trade a little recall for speed:
**HNSW** (graph-based, fast, memory-hungry) and **IVF** (cluster-based,
cheaper memory, needs training). OpenSearch supports HNSW and IVF via the
Faiss/Lucene engines; pgvector supports HNSW and IVFFlat; quantisation
(byte/binary vectors) shrinks memory.

**Chunking.** Embedding a whole 50-page document produces one blurry vector;
embedding single sentences loses context. Chunks of a few hundred tokens with
some **overlap** are a common starting point. Strategies:

| Strategy | Idea | Good for |
|---|---|---|
| Fixed-size (tokens) + overlap | Split every N tokens, overlap M | Uniform prose; simple baseline |
| Structure-aware | Split on headings, paragraphs, sections, table boundaries | Manuals, policies, HTML/Markdown |
| Hierarchical (parent/child) | Retrieve small child chunks, return larger parent context | Long documents needing precise match + context |
| Semantic | Split where embedding similarity between sentences drops | Mixed-topic documents |
| No chunking | Each file is one chunk (pre-split upstream) | FAQs, short records |

Amazon Bedrock Knowledge Bases offers default, fixed-size, hierarchical,
semantic and no-chunking options, plus custom chunking via a Lambda function.

**Metadata** (source, title, section, date, product, access level) is stored
alongside each chunk and enables **filtered retrieval** ("only documents for
product X updated after 2025") and **citations**.

## 4. Detailed explanations

### Vector store options on AWS

| Store | Strengths | Consider when |
|---|---|---|
| **Amazon OpenSearch Serverless** (vector search collection) | Managed, scales, hybrid keyword + vector search, default for Bedrock KB quick create | General-purpose RAG, hybrid search needs |
| **Amazon OpenSearch Service** (managed domains) | Full control, k-NN plugin, Faiss/Lucene/HNSW/IVF | Existing OpenSearch skills, large-scale tuning |
| **Aurora PostgreSQL / RDS for PostgreSQL + pgvector** | Vectors next to relational data, SQL filters, transactions | Application already on Postgres; moderate scale |
| **Amazon S3 Vectors** | Very low-cost, durable vector storage in S3 vector buckets, integrates with Bedrock KB and OpenSearch | Large, infrequently queried vector sets; cost-sensitive RAG |
| **Amazon Neptune Analytics** | Graph + vectors (GraphRAG) | Relationship-heavy knowledge |
| Others for Bedrock KB | Pinecone, Redis Enterprise Cloud, MongoDB Atlas | Existing investments |

### Multimodal and diverse data (skill 1.1.8)

Text, images and audio are stored in S3 (objects + metadata). Convert to
searchable form: Amazon Textract (scanned PDFs/forms → text), Amazon
Transcribe (audio → text), image captioning or multimodal embeddings (Titan
Multimodal Embeddings) for images. Bedrock Knowledge Bases can parse
documents with an FM or Amazon Bedrock Data Automation for complex layouts
(tables, figures).

### Preparing data for FM customization (skill 1.2.9)

- **Fine-tuning (supervised):** labelled JSON Lines of prompts and ideal
  responses. Older Bedrock text models use `{"prompt": "...", "completion":
  "..."}`; newer chat models use a conversational schema with `system` and
  `messages` (`role`/`content`). Always check the format for the specific
  base model.
- **Continued pre-training:** unlabelled domain text, e.g. `{"input": "..."}`
  per line, to teach vocabulary and style.
- **Distillation:** prompts (and optionally teacher responses) used to train
  a smaller student model from a larger teacher.
- Quality > quantity: deduplicate, remove contradictions, balance task types,
  hold out a validation file.

### Validating GenAI data (skill 1.3.6)

- **Schema validation:** every line parses, required keys present, roles
  alternate correctly, no empty responses.
- **Length checks:** within the model's context/token limits.
- **Deduplication:** exact and near-duplicate prompts (embedding similarity).
- **Content safety screening:** remove toxic or disallowed content (Amazon
  Comprehend toxicity detection, Bedrock Guardrails applied offline, or
  classifier scoring).
- **PII redaction:** Comprehend `DetectPiiEntities` / Bedrock Guardrails
  sensitive-information filters before data enters prompts or training files.
- **Bias across text/image assets (1.3.4):** check representation of groups
  in prompts and responses, not just tabular facets.

## 5. AWS service architecture

```
S3 source docs (PDF, HTML, DOCX, images, audio)
   │  (Textract / Transcribe / Bedrock Data Automation parsing)
   ▼
Chunking (fixed / hierarchical / semantic / Lambda custom) + metadata (.metadata.json)
   ▼
Embedding model on Amazon Bedrock (Titan Text Embeddings V2, Cohere Embed)
   ▼
Vector store: OpenSearch Serverless | Aurora pgvector | S3 Vectors | ...
   ▲                          
Bedrock Knowledge Bases manages ingestion jobs (sync) + Retrieve / RetrieveAndGenerate APIs
```

IAM: the knowledge base service role needs `s3:GetObject` on the source,
`bedrock:InvokeModel` on the embedding model, and write access to the vector
store (for example `aoss:APIAccessAll` on the collection with a matching data
access policy). Encrypt sources and the vector store with KMS.

## 6. Python implementation

Chunk with overlap and attach metadata (local, used in the lab):

```python
def chunk_words(text: str, size: int = 80, overlap: int = 20) -> list[str]:
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words) - overlap, 1), step)]

chunks = [
    {"chunk_id": f"{doc['doc_id']}-{n}", "text": c,
     "metadata": {"doc_id": doc["doc_id"], "category": doc["category"]}}
    for doc in documents for n, c in enumerate(chunk_words(doc["text"]))
]
```

Embed with Amazon Bedrock (Titan Text Embeddings V2):

```python
import json, boto3
bedrock = boto3.client("bedrock-runtime")

def embed(text: str, dims: int = 512) -> list[float]:
    body = {"inputText": text, "dimensions": dims, "normalize": True}
    resp = bedrock.invoke_model(modelId="amazon.titan-embed-text-v2:0", body=json.dumps(body))
    return json.loads(resp["body"].read())["embedding"]
```

Cosine retrieval and recall@k evaluation (the lab uses TF-IDF vectors locally
as a stand-in so it runs offline and free):

```python
import numpy as np

def top_k(query_vec: np.ndarray, matrix: np.ndarray, k: int = 3) -> np.ndarray:
    sims = matrix @ query_vec / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_vec) + 1e-12)
    return np.argsort(-sims)[:k]

def recall_at_k(eval_set, k=3) -> float:
    hits = sum(expected_doc in retrieved_docs(q, k) for q, expected_doc in eval_set)
    return hits / len(eval_set)
```

Validate a fine-tuning file:

```python
import json

def validate_jsonl(path: str, max_chars: int = 8000) -> list[str]:
    errors, seen = [], set()
    for n, line in enumerate(open(path), 1):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            errors.append(f"line {n}: invalid JSON"); continue
        if not rec.get("prompt") or not rec.get("completion"):
            errors.append(f"line {n}: empty prompt/completion")
        key = rec.get("prompt", "").strip().lower()
        if key in seen:
            errors.append(f"line {n}: duplicate prompt")
        seen.add(key)
        if len(rec.get("prompt", "")) + len(rec.get("completion", "")) > max_chars:
            errors.append(f"line {n}: too long")
    return errors
```

## 7. AWS CLI implementation

```bash
# Embed a sentence with Titan Text Embeddings V2
aws bedrock-runtime invoke-model --model-id amazon.titan-embed-text-v2:0 \
  --body '{"inputText":"How do refunds work?","dimensions":256,"normalize":true}' \
  --cli-binary-format raw-in-base64-out /tmp/emb.json && head -c 200 /tmp/emb.json

# Knowledge base data source sync (ingestion job) and status
aws bedrock-agent start-ingestion-job --knowledge-base-id <kb-id> --data-source-id <ds-id>
aws bedrock-agent list-ingestion-jobs --knowledge-base-id <kb-id> --data-source-id <ds-id> \
  --query 'ingestionJobSummaries[0].{status:status,stats:statistics}'

# Retrieve chunks (no generation) to inspect retrieval quality
aws bedrock-agent-runtime retrieve --knowledge-base-id <kb-id> \
  --retrieval-query '{"text":"refund after 30 days"}' \
  --retrieval-configuration '{"vectorSearchConfiguration":{"numberOfResults":3}}'

# PII detection before indexing
aws comprehend detect-pii-entities --language-code en --text "Call me at 555-0100"
```

## 8. Architecture diagram

```mermaid
flowchart LR
  DOCS[(S3 documents<br/>+ .metadata.json)] --> PARSE[Parse<br/>Textract / FM parser]
  PARSE --> RED[PII redaction<br/>Comprehend / Guardrails]
  RED --> CH[Chunking<br/>fixed, hierarchical, semantic]
  CH --> EMB[Bedrock embedding model]
  EMB --> VS[(Vector store<br/>OpenSearch Serverless / pgvector / S3 Vectors)]
  Q[User question] --> QE[Embed query] --> VS
  VS -->|top-k chunks + metadata| FM[Foundation model prompt]
  FM --> A[Grounded answer with citations]
```

## 9. Practical engineering scenario

A support organisation wants an assistant that answers from 30,000 policy
documents (PDF and HTML), some containing customer names. Answers must cite
sources and only use documents for the customer's product line.

**Design.** Store documents in S3 with `.metadata.json` sidecars
(`product_line`, `effective_date`). Redact PII with Comprehend before
ingestion. Use a Bedrock Knowledge Base with **hierarchical chunking** (small
child chunks for precise matching, parent chunks returned for context),
Titan Text Embeddings V2 at 512 dimensions, and OpenSearch Serverless for
hybrid search (product codes benefit from keyword matching). Retrieval uses a
**metadata filter** on `product_line`. Build a 200-question evaluation set and
track recall@5 whenever chunking or embedding settings change.

## 10. Hands-on lab

`aws-ml-course lab D1-L10-LAB` (runs offline, free):

1. Load the synthetic support knowledge base and chunk it with two strategies.
2. Vectorise chunks with TF-IDF (stand-in for an embedding model) and
   implement cosine top-k retrieval.
3. Measure recall@1/recall@3 on a labelled question set for each chunk size.
4. Validate a fine-tuning JSONL file (schema, duplicates, length, PII).
5. *(Optional `--aws`)* embed chunks with Titan Text Embeddings V2 and compare
   recall (costs fractions of a cent).

## 11. Common mistakes

- Chunks too large (diluted embeddings) or too small (no context).
- Mixing embedding models between indexing and querying (vectors become
  incomparable).
- Changing embedding dimensions without re-indexing.
- No metadata, so retrieval can't filter by tenant/product/permissions.
- Indexing PII or confidential data that users must not see.
- Fine-tuning on unvalidated, duplicated or unsafe prompt–response pairs.

## 12. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Relevant document exists but never retrieved | Chunk boundaries split the answer; poor embedding fit | Increase overlap; structure-aware or hierarchical chunking; hybrid search |
| Answers cite wrong product's documents | Missing metadata filters | Add metadata and filter at retrieval |
| Ingestion job fails for some files | Unsupported format/size, parsing errors | Check ingestion job statistics; pre-convert files |
| Dimension mismatch error | Index created for a different embedding size | Recreate index with matching dimension |
| Fine-tuning job validation error | JSONL format doesn't match base model | Use the model-specific schema; validate locally |

## 13. Certification examination questions

**Q1.** A company stores product data in Amazon Aurora PostgreSQL and wants to
add semantic search with minimal new infrastructure. Which option fits BEST?

A. Export data to Amazon OpenSearch Service.
B. Enable the pgvector extension and store embeddings alongside product rows.
C. Store embeddings in Amazon DynamoDB and scan the table per query.
D. Use Amazon Athena to compute cosine similarity at query time.

<details><summary>Answer</summary>

**B.** pgvector adds vector columns and ANN indexes to the existing database.
A adds a new system; C and D are not vector search engines and scale poorly.
</details>

**Q2.** RAG answers miss information that spans paragraph boundaries in long
manuals. Which chunking change MOST likely helps?

A. Remove chunk overlap.
B. Use hierarchical chunking or increase overlap.
C. Reduce the embedding dimensions.
D. Disable metadata.

<details><summary>Answer</summary>

**B.** Overlap and parent/child chunks preserve context across boundaries.
Removing overlap (A) worsens it; fewer dimensions (C) and no metadata (D)
don't address boundaries.
</details>

**Q3.** Before fine-tuning a model on customer support transcripts, which
TWO steps are MOST important? (Choose 2.)

A. Redact PII from prompts and responses.
B. Convert the transcripts to CSV.
C. Validate the JSON Lines records against the base model's required format.
D. Increase the embedding dimension.
E. Shuffle the vector index.

<details><summary>Answer</summary>

**A and C.** PII must not be learned by the model, and the file must match
the model-specific customization schema. CSV (B), embedding dimension (D) and
index shuffling (E) are irrelevant to fine-tuning data.
</details>

## 14. Knowledge assessment

1. Why must the same embedding model be used for indexing and querying?
2. What problem does hierarchical chunking solve?
3. Name two checks for prompt–response training data.

<details><summary>Model answers</summary>

1. Each model defines its own vector space; vectors from different models (or
   dimensions) are not comparable, so similarity is meaningless.
2. It matches on small, precise child chunks but returns the larger parent
   chunk so the FM gets enough context.
3. Schema/format validation per line, deduplication, length limits, PII
   redaction, toxicity/content-safety screening, balanced coverage.
</details>

Interactive: `aws-ml-course quiz D1-L10`.

## 15. Key takeaways

- RAG data path: parse → clean/redact → chunk (+metadata) → embed → index.
- Vector stores: OpenSearch (Serverless) for general/hybrid search, pgvector
  next to relational data, S3 Vectors for low-cost scale.
- Chunking and metadata are the biggest levers on retrieval quality; measure
  with recall@k.
- FM customization data must match the base model's JSONL schema and be
  validated for duplicates, length, PII and safety.

## 16. Official documentation and references

- Amazon Bedrock Knowledge Bases: https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base.html
- Knowledge base chunking and parsing: https://docs.aws.amazon.com/bedrock/latest/userguide/kb-chunking-parsing.html
- Titan Text Embeddings: https://docs.aws.amazon.com/bedrock/latest/userguide/titan-embedding-models.html
- OpenSearch vector search: https://docs.aws.amazon.com/opensearch-service/latest/developerguide/knn.html
- pgvector on Aurora PostgreSQL: https://docs.aws.amazon.com/AmazonRDS/latest/AuroraUserGuide/AuroraPostgreSQL.VectorDB.html
- Amazon S3 Vectors: https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors.html
- Bedrock model customization data preparation: https://docs.aws.amazon.com/bedrock/latest/userguide/model-customization-prepare.html
