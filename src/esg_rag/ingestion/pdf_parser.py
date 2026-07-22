"""Extract per-page text from PDFs, keeping enough metadata to cite back to
a specific document and page later in the pipeline."""

from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF


@dataclass
class Page:
    source: str  # file name, used as the document identifier for citations
    page_number: int  # 1-indexed
    text: str


def parse_pdf(path: Path) -> list[Page]:
    pages: list[Page] = []
    with fitz.open(path) as doc:
        for i, page in enumerate(doc):
            text = page.get_text("text").strip()
            if text:
                pages.append(Page(source=path.name, page_number=i + 1, text=text))
    return pages


def parse_directory(dir_path: Path) -> list[Page]:
    pages: list[Page] = []
    for pdf_path in sorted(Path(dir_path).glob("*.pdf")):
        pages.extend(parse_pdf(pdf_path))
    return pages
