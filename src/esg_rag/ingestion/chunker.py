"""Chunk page text into overlapping windows, carrying citation metadata
(source document + page number) through to retrieval time."""

from dataclasses import dataclass

from esg_rag.ingestion.pdf_parser import Page


@dataclass
class Chunk:
    id: str
    source: str
    page_number: int
    chunk_index: int  # index within the page
    text: str


def chunk_page(page: Page, chunk_size: int, overlap: int) -> list[Chunk]:
    if overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    text = page.text
    step = chunk_size - overlap
    chunks: list[Chunk] = []

    start = 0
    index = 0
    while start < len(text):
        window = text[start : start + chunk_size].strip()
        if window:
            chunks.append(
                Chunk(
                    id=f"{page.source}::p{page.page_number}::c{index}",
                    source=page.source,
                    page_number=page.page_number,
                    chunk_index=index,
                    text=window,
                )
            )
            index += 1
        start += step

    return chunks


def chunk_pages(pages: list[Page], chunk_size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in pages:
        chunks.extend(chunk_page(page, chunk_size, overlap))
    return chunks
