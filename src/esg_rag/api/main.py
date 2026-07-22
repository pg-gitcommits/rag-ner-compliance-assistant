"""ESG Compliance RAG API.

/query   -- retrieval only, no LLM call (debugging: is retrieval the problem?)
/ask     -- retrieval + grounded generation with citations (phase 2)
/extract -- spaCy + LLM structured entity extraction over raw text (phase 3)
/ingest  -- parse, chunk, embed, and index PDFs (phase 1)
"""

from pathlib import Path

from fastapi import FastAPI, UploadFile
from pydantic import BaseModel

from esg_rag.config import settings
from esg_rag.embeddings.embedder import embed_query, embed_texts
from esg_rag.entities.extractor import extract_entities
from esg_rag.entities.ner import extract_generic_entities
from esg_rag.ingestion.chunker import chunk_pages
from esg_rag.ingestion.pdf_parser import parse_pdf
from esg_rag.rag.generator import generate_answer
from esg_rag.vectorstore.store import add_chunks, count, query as vector_query

app = FastAPI(title="ESG Compliance RAG API", version="0.1.0")


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5


class RetrievedChunkResponse(BaseModel):
    source: str
    page_number: int
    distance: float
    text: str


class QueryResponse(BaseModel):
    question: str
    results: list[RetrievedChunkResponse]


class IngestResponse(BaseModel):
    files_processed: int
    pages_parsed: int
    chunks_indexed: int
    total_chunks_in_collection: int


class CitationResponse(BaseModel):
    cited_text: str
    document_title: str


class AskResponse(BaseModel):
    question: str
    answer: str
    citations: list[CitationResponse]


class ExtractRequest(BaseModel):
    text: str


class GenericEntityResponse(BaseModel):
    text: str
    label: str


class ExtractResponse(BaseModel):
    generic_entities: list[GenericEntityResponse]
    certification_body: str | None
    emissions_threshold_value: float | None
    emissions_threshold_unit: str | None
    methodology: str | None
    region: str | None
    evidence: str | None
    evidence_verified: bool


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "chunks_indexed": count()}


@app.post("/ingest", response_model=IngestResponse)
async def ingest(files: list[UploadFile]) -> IngestResponse:
    settings.raw_docs_path.mkdir(parents=True, exist_ok=True)

    all_pages = []
    for upload in files:
        dest = settings.raw_docs_path / upload.filename
        dest.write_bytes(await upload.read())
        all_pages.extend(parse_pdf(dest))

    chunks = chunk_pages(all_pages, settings.chunk_size, settings.chunk_overlap)
    embeddings = embed_texts([c.text for c in chunks])
    add_chunks(chunks, embeddings)

    return IngestResponse(
        files_processed=len(files),
        pages_parsed=len(all_pages),
        chunks_indexed=len(chunks),
        total_chunks_in_collection=count(),
    )


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    embedding = embed_query(request.question)
    results = vector_query(embedding, top_k=request.top_k)

    return QueryResponse(
        question=request.question,
        results=[
            RetrievedChunkResponse(
                source=r.source, page_number=r.page_number, distance=r.distance, text=r.text
            )
            for r in results
        ],
    )


@app.post("/ask", response_model=AskResponse)
def ask(request: QueryRequest) -> AskResponse:
    embedding = embed_query(request.question)
    chunks = vector_query(embedding, top_k=request.top_k)
    result = generate_answer(request.question, chunks)

    return AskResponse(
        question=request.question,
        answer=result.text,
        citations=[
            CitationResponse(cited_text=c.cited_text, document_title=c.document_title)
            for c in result.citations
        ],
    )


@app.post("/extract", response_model=ExtractResponse)
def extract(request: ExtractRequest) -> ExtractResponse:
    generic = extract_generic_entities(request.text)
    entities, verified = extract_entities(request.text)

    return ExtractResponse(
        generic_entities=[GenericEntityResponse(text=e.text, label=e.label) for e in generic],
        certification_body=entities.certification_body,
        emissions_threshold_value=entities.emissions_threshold_value,
        emissions_threshold_unit=entities.emissions_threshold_unit,
        methodology=entities.methodology,
        region=entities.region,
        evidence=entities.evidence,
        evidence_verified=verified,
    )
