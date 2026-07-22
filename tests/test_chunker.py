import pytest

from esg_rag.ingestion.chunker import chunk_page, chunk_pages
from esg_rag.ingestion.pdf_parser import Page


def test_chunk_page_respects_size_and_overlap():
    text = "a" * 2500
    page = Page(source="doc.pdf", page_number=1, text=text)

    chunks = chunk_page(page, chunk_size=1000, overlap=200)

    assert all(len(c.text) <= 1000 for c in chunks)
    # step = chunk_size - overlap = 800, so 2500 chars need 3 windows plus one more
    assert len(chunks) >= 3


def test_chunk_page_preserves_citation_metadata():
    page = Page(source="verra.pdf", page_number=7, text="short page text")

    chunks = chunk_page(page, chunk_size=1000, overlap=200)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.source == "verra.pdf"
    assert chunk.page_number == 7
    assert chunk.id == "verra.pdf::p7::c0"


def test_chunk_page_rejects_overlap_ge_chunk_size():
    page = Page(source="doc.pdf", page_number=1, text="text")
    with pytest.raises(ValueError):
        chunk_page(page, chunk_size=100, overlap=100)


def test_chunk_pages_aggregates_across_pages():
    pages = [
        Page(source="doc.pdf", page_number=1, text="first page text"),
        Page(source="doc.pdf", page_number=2, text="second page text"),
    ]

    chunks = chunk_pages(pages, chunk_size=1000, overlap=200)

    assert len(chunks) == 2
    assert {c.page_number for c in chunks} == {1, 2}
