"""Optional AWS step: embed chunks with Amazon Titan Text Embeddings V2 and compare recall@k with TF-IDF."""
import json
import sys

import numpy as np

from aws_ml_course.labkit import aws_client, aws_guard, out, write_json
from eval_questions import QUESTIONS
from retrieval import load_chunks

MODEL = "amazon.titan-embed-text-v2:0"


def main():
    bedrock = aws_client("bedrock-runtime", f"Call {MODEL} about 40 times (fractions of a cent)", [MODEL])

    def embed(text):
        body = json.dumps({"inputText": text, "dimensions": 256, "normalize": True})
        return np.array(json.loads(bedrock.invoke_model(modelId=MODEL, body=body)["body"].read())["embedding"])

    chunks = load_chunks("large")
    matrix = np.vstack([embed(c["text"]) for c in chunks])
    result = {}
    for k in (1, 3):
        hits = 0
        for question, doc_id, _ in QUESTIONS:
            sims = matrix @ embed(question)          # vectors are normalized -> dot product = cosine
            hits += doc_id in {chunks[i]["metadata"]["doc_id"] for i in np.argsort(-sims)[:k]}
        result[f"recall@{k}"] = round(hits / len(QUESTIONS), 3)
    tfidf = json.loads(out("retrieval_eval.json").read_text())["results"]
    print("Titan embeddings (large chunks):", result)
    print("TF-IDF (large chunks):", [r for r in tfidf if r["strategy"] == "large"][0])
    write_json(out("titan_eval.json"), result)


if __name__ == "__main__":
    sys.exit(aws_guard(main))
