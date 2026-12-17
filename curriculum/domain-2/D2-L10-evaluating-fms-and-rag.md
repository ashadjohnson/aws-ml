# D2-L10 · Evaluating FMs and RAG Systems: NLP Metrics, LLM-as-a-Judge, and Human Review

> **Domain 2 · Task 2.3** · ~60 minutes · Related lab: `D1-L10-LAB`
> Exam scope: **new in MLA-C02** (skills 2.3.7–2.3.10).

## 1. Lesson overview

Generative outputs have no single correct label, so accuracy and F1 rarely
apply directly. Evaluating FMs and RAG systems combines **reference-based NLP
metrics** (BLEU, ROUGE, BERTScore, semantic similarity), **model-based
judging** (LLM-as-a-judge), **human evaluation**, **task metrics** (exact
match, classification accuracy for extraction tasks), **safety/bias checks**
and **retrieval metrics** for RAG. Amazon Bedrock Evaluations and SageMaker
Clarify (fmeval) automate much of this.

## 2. Learning objectives

1. Compute and interpret BLEU, ROUGE-N/L, BERTScore and embedding cosine
   similarity, and know their limitations.
2. Design LLM-as-a-judge evaluations with rubrics and bias controls.
3. Design human evaluation frameworks (rating scales, pairwise comparison,
   inter-rater agreement) using Bedrock human evaluation jobs or A2I/Ground Truth.
4. Evaluate RAG: retrieval (context recall/precision, recall@k, MRR) and
   generation (faithfulness/groundedness, answer relevance, citation
   correctness).
5. Configure Bedrock model and knowledge base evaluation jobs and build an
   evaluation set.

## 3. Technical foundations

### Reference-based metrics

- **BLEU:** n-gram *precision* of candidate vs reference(s) with a brevity
  penalty; from machine translation. Penalises valid paraphrases.
- **ROUGE:** n-gram *recall*-oriented overlap. ROUGE-1/2 (unigrams/bigrams),
  ROUGE-L (longest common subsequence) — common for summarisation.
- **METEOR:** adds stemming and synonyms to n-gram matching.
- **BERTScore:** cosine similarity of contextual token embeddings between
  candidate and reference — rewards paraphrases.
- **Semantic similarity:** cosine similarity of sentence embeddings.
- **Exact match / F1 over tokens:** for short factual answers (QA).

All require reference answers and correlate imperfectly with human judgement.

### Model-based evaluation (LLM-as-a-judge)

A strong "judge" model scores outputs against a rubric (correctness,
completeness, helpfulness, harmfulness, faithfulness to context) or compares
two outputs pairwise. Scales cheaply; risks include **position bias**
(prefers first answer — swap order), **verbosity bias**, **self-preference**
(prefers its own family's outputs — use a different judge), and rubric
ambiguity. Calibrate against a human-labelled subset.

### Human evaluation

Rating scales (Likert 1–5), thumbs up/down, pairwise preference, or
ranking. Use clear rubrics, multiple raters per item, gold items, and measure
inter-rater agreement (Cohen's/Fleiss' kappa). Expensive; use for high-stakes
launches and to validate automated metrics.

## 4. Detailed explanations

### Amazon Bedrock Evaluations

- **Model evaluation jobs:** automatic (built-in metrics such as accuracy,
  robustness, toxicity on built-in or custom prompt datasets), **LLM-as-a-judge**
  (judge model with built-in metrics: correctness, completeness, faithfulness,
  helpfulness, coherence, relevance, harmfulness, stereotyping, refusal… plus
  custom metrics), and **human** (your work team or AWS-managed team).
- **Knowledge base (RAG) evaluation jobs:** evaluate *retrieve-only*
  (context relevance, context coverage) or *retrieve-and-generate*
  (correctness, completeness, faithfulness, citation precision/coverage,
  harmfulness…) using an evaluator model.
- Can evaluate external models/RAG systems by supplying your own inference
  responses ("bring your own inference responses").
- Prompt datasets are JSON Lines with `prompt`, optional
  `referenceResponse`, `category`.

### SageMaker Clarify FM evaluation (fmeval)

Open-source `fmeval` library and Studio evaluations for models hosted
anywhere: tasks (open-ended generation, summarisation, QA, classification)
and dimensions (accuracy, semantic robustness, factual knowledge, prompt
stereotyping, toxicity).

### Evaluating RAG end to end (skill 2.3.10)

| Stage | Metric | Question it answers |
|---|---|---|
| Retrieval | Recall@k / context recall | Did we retrieve the chunk containing the answer? |
| Retrieval | Precision@k / context precision, MRR | How much of what we retrieved is relevant, and how high is the first relevant hit? |
| Generation | Faithfulness / groundedness | Is every claim supported by retrieved context? |
| Generation | Answer relevance / correctness | Does it answer the question correctly? |
| Generation | Citation precision/coverage | Are citations accurate and complete? |
| Safety | Toxicity, PII leakage, refusal correctness | Is it safe and compliant? |

Track these in production too: sample conversations, compute groundedness
with an evaluator, monitor "I don't know" rates and user feedback (D4-L08).

### Building an evaluation set

200–500 representative questions with reference answers and the IDs of
supporting documents; include edge cases (unanswerable questions, ambiguous
queries, adversarial prompts). Version it; never tune prompts on the full
set without a hold-out.

## 5. AWS service architecture

```
S3 evaluation dataset (JSONL: prompt, referenceResponse, category)
   │
   ├─► Bedrock model evaluation job (automatic | LLM-as-a-judge | human work team)
   ├─► Bedrock knowledge base evaluation job (retrieve-only | retrieve-and-generate, evaluator model)
   └─► SageMaker Clarify fmeval (models on SageMaker endpoints or elsewhere)
         ▼
S3 results + console report ─► compare candidates ─► pipeline gate / Model Registry / prompt version promotion
Human-in-the-loop: Bedrock human evaluation jobs, Amazon A2I, Ground Truth
```

## 6. Python implementation

Reference metrics implemented from scratch (lab utilities):

```python
from collections import Counter
import math

def ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))

def rouge_n(candidate: str, reference: str, n: int = 1) -> float:
    c, r = ngrams(candidate.lower().split(), n), ngrams(reference.lower().split(), n)
    overlap = sum((c & r).values())
    return overlap / max(sum(r.values()), 1)          # recall-oriented

def bleu(candidate: str, reference: str, max_n: int = 2) -> float:
    cand, ref = candidate.lower().split(), reference.lower().split()
    precisions = []
    for n in range(1, max_n + 1):
        c, r = ngrams(cand, n), ngrams(ref, n)
        precisions.append(max(sum((c & r).values()), 1e-9) / max(sum(c.values()), 1))
    brevity = 1.0 if len(cand) > len(ref) else math.exp(1 - len(ref) / max(len(cand), 1))
    return brevity * math.exp(sum(math.log(p) for p in precisions) / max_n)
```

LLM-as-a-judge with a rubric and order swapping:

```python
JUDGE_PROMPT = """You are grading an answer for faithfulness to the context.
Score 1-5: 5 = every claim supported by context, 1 = mostly unsupported.
Return JSON {{"score": int, "unsupported_claims": [str]}}.
<context>{context}</context><question>{question}</question><answer>{answer}</answer>"""

def judge(context, question, answer, judge_model="amazon.nova-pro-v1:0"):
    resp = brt.converse(modelId=judge_model, messages=[{"role": "user", "content": [
        {"text": JUDGE_PROMPT.format(context=context, question=question, answer=answer)}]}],
        inferenceConfig={"temperature": 0})
    return json.loads(resp["output"]["message"]["content"][0]["text"])
```

Create a Bedrock evaluation job (LLM-as-a-judge; structure abbreviated):

```python
bedrock.create_evaluation_job(
    jobName="support-assistant-eval-001", roleArn=eval_role_arn, applicationType="ModelEvaluation",
    evaluationConfig={"automated": {
        "datasetMetricConfigs": [{"taskType": "General",
            "dataset": {"name": "support-qa", "datasetLocation": {"s3Uri": f"s3://{bucket}/eval/qa.jsonl"}},
            "metricNames": ["Builtin.Correctness", "Builtin.Completeness", "Builtin.Faithfulness"]}],
        "evaluatorModelConfig": {"bedrockEvaluatorModels": [{"modelIdentifier": judge_model_id}]}}},
    inferenceConfig={"models": [{"bedrockModel": {"modelIdentifier": candidate_model_id}}]},
    outputDataConfig={"s3Uri": f"s3://{bucket}/eval/results/"},
)
```

## 7. AWS CLI implementation

```bash
aws bedrock list-evaluation-jobs --status-equals InProgress
aws bedrock get-evaluation-job --job-identifier <job-arn> \
  --query '{status:status,type:applicationType,output:outputDataConfig.s3Uri}'
aws s3 ls s3://<bucket>/eval/results/ --recursive | head
# Prompt dataset line format
echo '{"prompt":"What is the refund window?","referenceResponse":"30 days","category":"billing"}' >> qa.jsonl
```

## 8. Architecture diagram

```mermaid
flowchart LR
  SET[(Versioned eval set<br/>questions + references + doc IDs)] --> RET[Retrieval eval<br/>recall@k, MRR]
  SET --> GEN[Generation]
  RET --> GEN
  GEN --> AUTO[Reference metrics<br/>ROUGE, BERTScore]
  GEN --> JUDGE[LLM-as-a-judge<br/>faithfulness, correctness]
  GEN --> HUMAN[Human review sample<br/>kappa]
  AUTO & JUDGE & HUMAN --> REPORT[Scorecard] --> GATE{Release gate}
```

## 9. Practical engineering scenario

A summarisation feature scores ROUGE-L 0.41 with model A and 0.38 with model
B, yet users prefer B. Investigation: references are terse; B paraphrases
well, so n-gram overlap underrates it. The team adds BERTScore and an
LLM-as-a-judge rubric (coverage, faithfulness, conciseness) using a judge
from a different model family, with order swapping for pairwise comparisons,
validated on 100 human-rated items (kappa 0.71). B wins on judge and human
scores; the release gate now requires faithfulness ≥ 4.2 and no regression in
toxicity.

## 10. Hands-on lab

`D1-L10-LAB` computes recall@1/@3 for retrieval and includes
`src/text_metrics.py` with BLEU/ROUGE implementations; step 3 scores template
answers against references. Optional AWS step: call a judge model on three
answers (fractions of a cent).

## 11. Common mistakes

- Relying on BLEU/ROUGE alone for open-ended generation.
- Judging with the same model family that produced the answers.
- No reference answers or document IDs, making retrieval evaluation impossible.
- Evaluating only generation when retrieval is the failing component.
- Too few human raters, no agreement measurement.

## 12. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| High faithfulness, low correctness | Retrieval returns wrong-but-coherent context | Measure and fix retrieval (recall@k) |
| Judge scores fluctuate | Temperature > 0, vague rubric | Temperature 0, explicit rubric with anchors |
| Pairwise results favour position A | Position bias | Randomise/swap order and average |
| Evaluation job fails on dataset | Invalid JSONL keys | Use `prompt`, `referenceResponse`, `category` format |

## 13. Certification examination questions

**Q1.** Which metric is MOST appropriate to compare generated summaries with
reference summaries based on overlapping word sequences?

A. RMSE
B. ROUGE
C. AUC
D. Silhouette score

<details><summary>Answer</summary>

**B.** ROUGE measures n-gram/LCS overlap with references, standard for
summarisation.
</details>

**Q2.** A RAG application gives fluent answers that include facts not present
in retrieved documents. Which evaluation metric targets this problem?

A. BLEU
B. Faithfulness (groundedness)
C. Recall@k
D. Latency p99

<details><summary>Answer</summary>

**B.** Faithfulness checks whether claims are supported by the retrieved
context. Recall@k evaluates retrieval, not hallucinated generation.
</details>

**Q3.** A team needs to evaluate hundreds of chatbot answers for helpfulness
quickly and cheaply, with periodic human validation. What should they use?

A. Human evaluation of every answer
B. LLM-as-a-judge evaluation in Amazon Bedrock, calibrated against a human-rated sample
C. BLEU score only
D. CloudWatch metrics

<details><summary>Answer</summary>

**B.** Model-based judging scales; human calibration keeps it trustworthy.
</details>

## 14. Knowledge assessment

1. Why does BLEU underrate good paraphrases?
2. Name two biases of LLM judges and mitigations.
3. Which two stages of RAG should be evaluated separately?

<details><summary>Model answers</summary>

1. It counts exact n-gram matches against references; different wording
   with the same meaning gets little credit.
2. Position bias (swap order), verbosity bias (rubric penalising padding),
   self-preference (use a different model family).
3. Retrieval (recall/precision@k, MRR) and generation (faithfulness,
   correctness, relevance).
</details>

Interactive: `aws-ml-course quiz D2-L10`.

## 15. Key takeaways

- Reference metrics (BLEU, ROUGE, BERTScore) are cheap but limited.
- LLM-as-a-judge scales; control its biases and calibrate with humans.
- Evaluate RAG retrieval and generation separately; faithfulness catches
  hallucinations.
- Bedrock Evaluations: automatic, judge, human, and knowledge base jobs.

## 16. Official documentation and references

- Bedrock evaluations: https://docs.aws.amazon.com/bedrock/latest/userguide/evaluation.html
- LLM-as-a-judge: https://docs.aws.amazon.com/bedrock/latest/userguide/evaluation-judge.html
- Knowledge base evaluation: https://docs.aws.amazon.com/bedrock/latest/userguide/evaluation-kb.html
- Human evaluation jobs: https://docs.aws.amazon.com/bedrock/latest/userguide/evaluation-human.html
- SageMaker Clarify FM evaluation: https://docs.aws.amazon.com/sagemaker/latest/dg/clarify-foundation-model-evaluate.html
- fmeval library: https://github.com/aws/fmeval
