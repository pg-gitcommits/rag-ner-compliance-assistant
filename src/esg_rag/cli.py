"""Fastest path to exercising ingestion + retrieval end to end, no API/UI needed.

Usage:
    python -m esg_rag.cli ingest data/raw
    python -m esg_rag.cli query "What is the minimum monitoring period for a Gold Standard project?"
"""

import argparse
from pathlib import Path

from esg_rag.config import settings
from esg_rag.embeddings.embedder import embed_query, embed_texts
from esg_rag.entities.extractor import extract_entities
from esg_rag.entities.ner import extract_generic_entities
from esg_rag.ingestion.chunker import chunk_pages
from esg_rag.ingestion.pdf_parser import parse_directory
from esg_rag.rag.generator import generate_answer
from esg_rag.vectorstore.store import add_chunks, count, query as vector_query


def cmd_ingest(args: argparse.Namespace) -> None:
    docs_path = Path(args.docs_path)
    pages = parse_directory(docs_path)
    if not pages:
        print(f"No PDF pages found in {docs_path}")
        return

    chunks = chunk_pages(pages, settings.chunk_size, settings.chunk_overlap)
    print(f"Parsed {len(pages)} pages -> {len(chunks)} chunks. Embedding...")

    embeddings = embed_texts([c.text for c in chunks])
    add_chunks(chunks, embeddings)

    print(f"Indexed {len(chunks)} chunks. Collection now has {count()} chunks total.")


def cmd_query(args: argparse.Namespace) -> None:
    embedding = embed_query(args.question)
    results = vector_query(embedding, top_k=args.top_k)

    if not results:
        print("No results — has anything been ingested yet?")
        return

    for i, r in enumerate(results, start=1):
        snippet = r.text[:300].replace("\n", " ")
        print(f"\n[{i}] {r.source} p.{r.page_number} (distance={r.distance:.4f})")
        print(f"    {snippet}...")


def cmd_ask(args: argparse.Namespace) -> None:
    embedding = embed_query(args.question)
    chunks = vector_query(embedding, top_k=args.top_k)

    if not chunks:
        print("No results — has anything been ingested yet?")
        return

    result = generate_answer(args.question, chunks)

    print(result.text)
    if result.citations:
        print("\n--- citations ---")
        for c in result.citations:
            print(f"[{c.document_title}] {c.cited_text!r}")
    else:
        print("\n(no citations attached to this answer)")


def cmd_extract(args: argparse.Namespace) -> None:
    docs_path = Path(args.docs_path)
    pages = parse_directory(docs_path)
    chunks = chunk_pages(pages, settings.chunk_size, settings.chunk_overlap)

    for chunk in chunks:
        print(f"\n=== {chunk.source} p.{chunk.page_number} chunk {chunk.chunk_index} ===")

        generic = extract_generic_entities(chunk.text)
        print("spaCy entities:", [(e.text, e.label) for e in generic])

        entities, verified = extract_entities(chunk.text)
        print("LLM extraction:", entities.model_dump())
        print("evidence verified:", verified)


def main() -> None:
    parser = argparse.ArgumentParser(description="ESG compliance RAG - ingestion & retrieval CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Parse, chunk, embed, and index PDFs")
    ingest_parser.add_argument("docs_path", nargs="?", default=str(settings.raw_docs_path))
    ingest_parser.set_defaults(func=cmd_ingest)

    query_parser = subparsers.add_parser("query", help="Retrieve top-k chunks for a question")
    query_parser.add_argument("question")
    query_parser.add_argument("--top-k", type=int, default=5)
    query_parser.set_defaults(func=cmd_query)

    ask_parser = subparsers.add_parser("ask", help="Retrieve + generate a grounded, cited answer")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--top-k", type=int, default=5)
    ask_parser.set_defaults(func=cmd_ask)

    extract_parser = subparsers.add_parser("extract", help="Run spaCy + LLM entity extraction over a directory of PDFs")
    extract_parser.add_argument("docs_path", nargs="?", default=str(settings.raw_docs_path))
    extract_parser.set_defaults(func=cmd_extract)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
