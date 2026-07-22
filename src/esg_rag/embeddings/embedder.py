"""Thin wrapper around sentence-transformers so the rest of the codebase
doesn't depend on the library directly (makes swapping models/providers easy)."""

from functools import lru_cache

from sentence_transformers import SentenceTransformer

from esg_rag.config import settings


@lru_cache(maxsize=1)
def _model() -> SentenceTransformer:
    return SentenceTransformer(settings.embedding_model)


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    return _model().encode(texts, show_progress_bar=len(texts) > 32).tolist()


def embed_query(text: str) -> list[float]:
    return _model().encode([text]).tolist()[0]
