"""Step 2 - a tiny vector index: TF-IDF vectors + cosine similarity top-k (stand-in for embeddings)."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class Index:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform([c["text"] for c in chunks]).toarray()

    def search(self, query: str, k: int = 3, category: str | None = None) -> list[tuple[float, dict]]:
        q = self.vectorizer.transform([query]).toarray()[0]
        sims = self.matrix @ q / (np.linalg.norm(self.matrix, axis=1) * np.linalg.norm(q) + 1e-12)
        order = [i for i in np.argsort(-sims) if category is None or self.chunks[i]["metadata"]["category"] == category]
        return [(float(sims[i]), self.chunks[i]) for i in order[:k]]


def load_chunks(strategy: str) -> list[dict]:
    return [json.loads(line) for line in Path(f"output/chunks_{strategy}.jsonl").read_text().splitlines()]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", default="How long do refunds take to arrive?")
    ap.add_argument("--strategy", default="large")
    ap.add_argument("--category")
    a = ap.parse_args()
    index = Index(load_chunks(a.strategy))
    print(f"\nQuery: {a.demo}  (strategy={a.strategy}, metadata filter={a.category})")
    for score, chunk in index.search(a.demo, 3, a.category):
        print(f"  {score:.3f}  [{chunk['chunk_id']}] {chunk['text'][:110]}...")
