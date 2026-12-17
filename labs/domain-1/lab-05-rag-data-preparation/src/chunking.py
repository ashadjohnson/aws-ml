"""Step 1 - chunk documents with overlap and keep metadata for filtering and citations."""
import json

from aws_ml_course.datasets import make_support_documents
from aws_ml_course.labkit import heading, out, table

STRATEGIES = {"small": (20, 5), "large": (60, 15)}       # (words per chunk, overlap)


def chunk_words(text: str, size: int, overlap: int) -> list[str]:
    words, step = text.split(), size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words) - overlap, 1), step)]


def build(size: int, overlap: int) -> list[dict]:
    return [{"chunk_id": f"{d['doc_id']}-{n}", "text": c,
             "metadata": {"doc_id": d["doc_id"], "category": d["category"]}}
            for d in make_support_documents() for n, c in enumerate(chunk_words(d["text"], size, overlap))]


if __name__ == "__main__":
    rows = []
    for name, (size, overlap) in STRATEGIES.items():
        chunks = build(size, overlap)
        out(f"chunks_{name}.jsonl").write_text("".join(json.dumps(c) + "\n" for c in chunks))
        rows.append({"strategy": name, "size_words": size, "overlap": overlap, "chunks": len(chunks),
                     "avg_words": round(sum(len(c["text"].split()) for c in chunks) / len(chunks), 1)})
    heading("Chunking")
    table(rows)
