"""Step 3b - score simple extractive 'RAG answers' (best sentence of the top chunk) against references."""
import re

from aws_ml_course.labkit import heading, out, table, write_json
from eval_questions import QUESTIONS
from retrieval import Index, load_chunks
from text_metrics import bleu, rouge_l, rouge_n, tokens

index = Index(load_chunks("large"))
rows = []
for question, _, reference in QUESTIONS:
    _, chunk = index.search(question, 1)[0]
    sentences = re.split(r"(?<=[.!?])\s+", chunk["text"])
    q = set(tokens(question))
    answer = max(sentences, key=lambda s: len(q & set(tokens(s))))      # template "generator"
    rows.append({"question": question[:48], "rouge1": round(rouge_n(answer, reference), 3),
                 "rougeL": round(rouge_l(answer, reference), 3), "bleu": round(bleu(answer, reference), 3),
                 "answer": answer, "reference": reference, "citation": chunk["chunk_id"]})
mean = {m: round(sum(r[m] for r in rows) / len(rows), 3) for m in ("rouge1", "rougeL", "bleu")}
heading("Answer quality vs references")
table(rows, ["question", "rouge1", "rougeL", "bleu"], floatfmt=".3f")
print(f"\nmeans: {mean}\nLexical metrics reward wording overlap, not correctness - pair them with"
      " LLM-as-a-judge or human review for faithfulness.")
write_json(out("answer_scores.json"), {"mean": mean, "rows": rows})
