"""Chroma-backed vector store: persists chunk embeddings and returns
retrieval results with the metadata needed to cite a source document/page."""

from dataclasses import dataclass
from functools import lru_cache

import chromadb

from esg_rag.config import settings
from esg_rag.ingestion.chunker import Chunk


@dataclass
class RetrievedChunk:
    id: str
    text: str
    source: str
    page_number: int
    distance: float  # cosine distance; lower = more similar


@lru_cache(maxsize=1)
def _client() -> chromadb.ClientAPI:
    settings.vector_db_path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(settings.vector_db_path),
        settings=chromadb.Settings(anonymized_telemetry=False),
    )


def _collection():
    return _client().get_or_create_collection(
        name=settings.collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def add_chunks(chunks: list[Chunk], embeddings: list[list[float]]) -> None:
    if not chunks:
        return
    _collection().upsert(
        ids=[c.id for c in chunks],
        embeddings=embeddings,
        documents=[c.text for c in chunks],
        metadatas=[
            {"source": c.source, "page_number": c.page_number, "chunk_index": c.chunk_index}
            for c in chunks
        ],
    )


def query(query_embedding: list[float], top_k: int = 5) -> list[RetrievedChunk]:
    results = _collection().query(query_embeddings=[query_embedding], n_results=top_k)

    retrieved: list[RetrievedChunk] = []
    ids = results["ids"][0]
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    for id_, doc, meta, dist in zip(ids, docs, metas, dists):
        retrieved.append(
            RetrievedChunk(
                id=id_,
                text=doc,
                source=meta["source"],
                page_number=meta["page_number"],
                distance=dist,
            )
        )
    return retrieved


def count() -> int:
    return _collection().count()
