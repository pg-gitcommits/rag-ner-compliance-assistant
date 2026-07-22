"""Grounded answer generation using Claude's Citations API.

Each retrieved chunk becomes a citable "document" content block. Citations
in the response are backed by literal spans Claude quotes from those blocks
-- not citation markers the model freely generates -- which is what makes
them structurally trustworthy (see Phase 2 Lesson 1/3 discussion).
"""

from dataclasses import dataclass

import anthropic

import esg_rag.config  # noqa: F401 -- ensures .env is loaded before the client below reads ANTHROPIC_API_KEY
from esg_rag.vectorstore.store import RetrievedChunk

MODEL = "claude-sonnet-5"

SYSTEM_PROMPT = (
    "You are a compliance document assistant. Answer the user's question "
    "using only the provided documents. If the documents don't contain "
    "enough information to answer, say so explicitly instead of guessing "
    "or using outside knowledge."
)

_client = anthropic.Anthropic()


@dataclass
class Citation:
    cited_text: str
    document_title: str


@dataclass
class AnswerResult:
    text: str
    citations: list[Citation]


def _chunk_to_document(chunk: RetrievedChunk) -> dict:
    return {
        "type": "document",
        "source": {
            "type": "text",
            "media_type": "text/plain",
            "data": chunk.text,
        },
        "title": f"{chunk.source} p.{chunk.page_number}",
        "citations": {"enabled": True},
    }


def generate_answer(question: str, chunks: list[RetrievedChunk]) -> AnswerResult:
    content = [_chunk_to_document(c) for c in chunks]
    content.append({"type": "text", "text": question})

    response = _client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": content}],
    )

    text_parts: list[str] = []
    citations: list[Citation] = []
    for block in response.content:
        if block.type == "text":
            text_parts.append(block.text)
            if block.citations:
                for c in block.citations:
                    citations.append(
                        Citation(cited_text=c.cited_text, document_title=c.document_title)
                    )

    return AnswerResult(text="".join(text_parts), citations=citations)
