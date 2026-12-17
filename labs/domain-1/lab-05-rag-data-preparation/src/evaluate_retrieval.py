"""Step 3a - recall@1 / recall@3 for each chunking strategy."""
from aws_ml_course.labkit import heading, out, table, write_json
from eval_questions import QUESTIONS
from retrieval import Index, load_chunks


def recall_at_k(index: Index, k: int) -> float:
    hits = 0
    for question, doc_id, _ in QUESTIONS:
        hits += doc_id in {c["metadata"]["doc_id"] for _, c in index.search(question, k)}
    return hits / len(QUESTIONS)


rows = []
for strategy in ["small", "large"]:
    index = Index(load_chunks(strategy))
    rows.append({"strategy": strategy, "chunks": len(index.chunks),
                 "recall@1": round(recall_at_k(index, 1), 3), "recall@3": round(recall_at_k(index, 3), 3)})
best = max(rows, key=lambda r: (r["recall@3"], r["recall@1"]))["strategy"]
heading(f"Retrieval evaluation on {len(QUESTIONS)} labelled questions")
table(rows, floatfmt=".3f")
print(f"\nbest strategy: {best}. Real systems tune chunk size, overlap, hybrid search and reranking the same way.")
write_json(out("retrieval_eval.json"), {"results": rows, "best": best, "questions": len(QUESTIONS)})
