# D1-L10-LAB · Prepare data for RAG and fine-tuning - chunking, retrieval evaluation, text metrics, JSONL validation

Accompanies lessons **D1-L10** (embeddings, vector stores and RAG data) and **D2-L10** / **D3-L10** (evaluating FMs and RAG). New in MLA-C02. Runs offline and free; TF-IDF vectors stand in for an embedding model so you can see every number. Step 5 optionally uses Amazon Titan Text Embeddings V2.

## Objectives

- Chunk a document set with two strategies and attach metadata for filtering and citations
- Build a local vector index (TF-IDF stand-in for embeddings) with cosine top-k retrieval
- Measure retrieval recall@1 and recall@3 on a labelled question set for each chunking strategy
- Score generated answers against references with BLEU, ROUGE-1 and ROUGE-L
- Validate a fine-tuning JSONL file for schema errors, duplicates, length and PII
- Optionally embed with Amazon Titan Text Embeddings V2 and compare recall

## Prerequisites

- Lessons D1-L10 (and D2-L10 for the metrics)

## Packages

`scikit-learn`, `numpy`, `boto3 (optional AWS step)`

## AWS permissions (optional AWS steps only)

- bedrock:InvokeModel on amazon.titan-embed-text-v2:0 (model access must be enabled in the Bedrock console)

## Files

| File | Purpose |
|---|---|
| `src/chunking.py` | Step 1: fixed-size word chunks with overlap (small 20/5, large 60/15) -> `output/chunks_*.jsonl` |
| `src/retrieval.py` | Step 2: `Index` class (TF-IDF + cosine top-k with optional metadata filter) |
| `src/eval_questions.py` | 16 labelled questions with the source document and a reference answer |
| `src/evaluate_retrieval.py` | Step 3a: recall@1/@3 per strategy -> `output/retrieval_eval.json` |
| `src/text_metrics.py` | ROUGE-N, ROUGE-L and BLEU implemented from scratch (`python src/text_metrics.py` shows a demo) |
| `src/score_answers.py` | Step 3b: extractive template answers scored against references, with citations -> `output/answer_scores.json` |
| `src/validate_jsonl.py` | Step 4: fine-tuning JSONL checks (schema, duplicates, length, PII) -> `output/jsonl_report.json` |
| `data/finetune_sample.jsonl` | Sample dataset with planted problems |
| `src/titan_embeddings.py` | Step 5 (AWS): Titan embeddings recall vs TF-IDF |
| `validate.py` | Checks outputs |

## Steps

| # | Step | Command | Where |
|---|---|---|---|
| 1 | Chunk the knowledge base with two strategies | `python src/chunking.py` | local |
| 2 | Build the TF-IDF index and retrieve top-k | `python src/retrieval.py --demo "How long do refunds take to arrive?"` | local |
| 3 | Evaluate recall@k per strategy and score template answers (BLEU/ROUGE) | `python src/evaluate_retrieval.py && python src/score_answers.py` | local |
| 4 | Validate a fine-tuning JSONL file | `python src/validate_jsonl.py data/finetune_sample.jsonl` | local |
| 5 | Embed chunks with Titan Text Embeddings V2 and compare recall | `python src/titan_embeddings.py` | AWS |

## Run it

```bash
aws-ml-course lab D1-L10-LAB                 # overview
aws-ml-course lab run D1-L10-LAB             # local steps
aws-ml-course lab run D1-L10-LAB --step 2    # one step
aws-ml-course lab validate D1-L10-LAB
aws-ml-course lab run D1-L10-LAB --aws       # include AWS steps (asks you to type 'yes')
```

Scripts can also be run directly from this directory with the course's Python (`uv run python src/<script>.py`).

## Walkthrough

Chunk size is a trade-off: small chunks are precise but can split an answer from its context; large chunks keep context but dilute similarity and use more prompt tokens. Recall@k (is the right document in the top k?) is the retrieval metric you tune first, because generation cannot fix missing context. The template answers show why lexical metrics alone are weak: a correct answer worded differently scores low, which is why Bedrock evaluations add LLM-as-a-judge metrics such as faithfulness and correctness.

## Expected output

Two chunk files (small and large chunks with overlap) with doc_id/category metadata.
recall@3 >= recall@1 for both strategies; the better strategy is reported.
ROUGE/BLEU scores for extractive answers; the JSONL validator flags the planted problems
(invalid JSON, missing field, duplicate, over-length record, email/phone/card PII).

## Validation

`aws-ml-course lab validate D1-L10-LAB` runs `python validate.py`, which checks:

- chunks carry `doc_id` and `category` metadata
- recall@3 >= recall@1 and the best strategy reaches recall@3 >= 0.8
- ROUGE-L and BLEU are computed and every answer has a citation
- the JSONL validator finds every planted issue type

## Exercises

1. Add a sentence-based chunker (split on `.`) and compare recall.
2. Use `--category Billing` in `retrieval.py` to see metadata filtering.
3. Improve the template answer selection and watch ROUGE-L change. Does a higher score always mean a better answer?
4. Add a rule to `validate_jsonl.py` that flags completions longer than 500 characters.

## Troubleshooting

| Problem | Fix |
|---|---|
| `FileNotFoundError: output/chunks_large.jsonl` | Run step 1 |
| Step 5 `AccessDeniedException` | Enable access to Titan Text Embeddings V2 in the Bedrock console for your Region and allow `bedrock:InvokeModel` |
| Step 5 `ValidationException` | Check the model ID is available in your Region |
| "Refusing to call AWS without confirmation" | Run AWS steps through `aws-ml-course lab run D1-L10-LAB --aws` or from an interactive terminal |

## Cleanup

```bash
aws-ml-course lab cleanup D1-L10-LAB         # local: python -m aws_ml_course.labkit clean
```

**Cost:** steps 1-4 free. Step 5: about 40 embedding calls of a few dozen tokens each, far below one cent.
