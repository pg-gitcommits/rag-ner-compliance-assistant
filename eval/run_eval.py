"""Phase 5 eval harness: precision@k, hit rate@k, MRR, and citation
groundedness, run against a hand-labeled QA set (see qa_set.json).

Usage:
    export PYTHONPATH=src
    python eval/run_eval.py eval/qa_set.json --top-k 5
"""

import argparse
import json
from pathlib import Path

from esg_rag.embeddings.embedder import embed_query
from esg_rag.rag.generator import generate_answer
from esg_rag.vectorstore.store import query as vector_query


def _normalize(s: str) -> str:
    return " ".join(s.split())


def run(qa_set_path: Path, top_k: int) -> None:
    qa_set = json.loads(qa_set_path.read_text())

    precisions, hits, reciprocal_ranks, grounded_flags = [], [], [], []

    for item in qa_set:
        question = item["question"]
        relevant_pages = set(item["relevant_pages"])

        embedding = embed_query(question)
        chunks = vector_query(embedding, top_k=top_k)
        relevant_flags = [c.page_number in relevant_pages for c in chunks]

        precision = sum(relevant_flags) / len(chunks) if chunks else 0.0
        hit = any(relevant_flags)
        rr = next((1 / (i + 1) for i, flag in enumerate(relevant_flags) if flag), 0.0)

        result = generate_answer(question, chunks)
        retrieved_texts = [_normalize(c.text) for c in chunks]
        grounded = (
            all(
                any(_normalize(cit.cited_text) in text for text in retrieved_texts)
                for cit in result.citations
            )
            if result.citations
            else True
        )

        precisions.append(precision)
        hits.append(hit)
        reciprocal_ranks.append(rr)
        grounded_flags.append(grounded)

        print(f"[{'OK' if grounded else 'FAIL'}] precision={precision:.2f} hit={hit} rr={rr:.2f}  {question}")

    n = len(qa_set)
    print(f"\n=== Aggregate over {n} questions (top_k={top_k}) ===")
    print(f"Mean precision@{top_k}: {sum(precisions) / n:.3f}")
    print(f"Hit rate@{top_k}:       {sum(hits) / n:.3f}")
    print(f"MRR:                   {sum(reciprocal_ranks) / n:.3f}")
    print(f"Citation groundedness: {sum(grounded_flags) / n:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("qa_set_path", type=Path)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    run(args.qa_set_path, args.top_k)
