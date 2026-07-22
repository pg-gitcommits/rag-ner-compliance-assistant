# ESG Compliance RAG Assistant

A retrieval-augmented question-answering assistant over public ESG /
carbon-compliance documents, with citations back to the source document and
page, plus structured entity extraction (certification bodies, thresholds,
methodologies, applicable regions). Built to close resume gaps around RAG,
NER, and document understanding for AI/ML engineering roles in the
ESG/compliance space.

**Corpus:** public documents only. This repo does not ship any PDFs or
auto-download anything — download source PDFs yourself from the relevant
standard body / regulator and drop them in `data/raw/`.

The document used for development and evaluation is **"The Global Tree
C-Sink Guidelines"** (doc. 4000001EN), published by **Carbon Standards
International AG** — see `data/raw/SOURCE.txt` for the download link. Not
redistributed in this repo: their terms prohibit reproduction without
permission (checked directly against their published legal notes before
deciding this).

## Status

All 5 phases done. Runs locally only — Docker/cloud deployment was
evaluated and deliberately dropped (see Key Design Decisions).

### Roadmap

- [x] Phase 1 — ingestion + retrieval (CLI + `/ingest`, `/query`)
- [x] Phase 2 — LLM generation grounded in retrieved chunks, with citations
      (Claude's Citations API; CLI `ask`, API `/ask`)
- [x] Phase 3 — entity extraction: spaCy baseline NER + LLM structured JSON
      extraction (certification body, emissions threshold, methodology,
      region; CLI `extract`, API `/extract`) — not yet wired into `/ingest`
- [x] Phase 4 — Streamlit chat UI, extended FastAPI backend (`/ask`, `/extract`).
      Docker/cloud deployment deliberately not built — runs locally only.
- [x] Phase 5 — eval harness (`eval/run_eval.py`): 34 hand-labeled questions
      over a real 80-page document (`eval/qa_set.json`). Hit rate@5 = 0.94,
      MRR = 0.83, precision@5 = 0.35 (capped by design — most questions have
      only 1-2 truly relevant chunks), citation groundedness = 1.00.

## Architecture

**Ingestion → retrieval:**

```
PDF (data/raw/)
  -> ingestion/pdf_parser.py   (PyMuPDF, per-page text extraction)
  -> ingestion/chunker.py      (overlapping chunks, keeps source+page for citations)
  -> embeddings/embedder.py    (sentence-transformers)
  -> vectorstore/store.py      (Chroma, persisted to vector_db/)

query -> embed -> vector_query(top_k) -> [chunks + source + page + distance]        (retrieval only)
ask   -> query -> rag/generator.py (Claude Citations API)                          -> grounded answer + citations
extract -> entities/ner.py (spaCy) + entities/extractor.py (Claude structured out.) -> generic + domain entities

frontend/app.py (Streamlit) -> HTTP -> api/main.py (FastAPI) -> the above
```

**Entity extraction, in more detail** — two tools, run per chunk, for different reasons:

```
                         Ingested chunk (source, page, text)
                                      │
                    ┌─────────────────┴─────────────────┐
                    ▼                                    ▼
          spaCy NER pass                      LLM structured extraction
          (local, free, no API call)          (Claude API call, costs tokens)
                    │                                    │
                    ▼                                    ▼
     generic entities found in chunk:          domain JSON, defined schema:
     ORG: "Gold Standard Foundation"           {
     GPE: "European Union"                       "certification_body": ...,
     DATE: "five years"                           "emissions_threshold_value": ...,
     CARDINAL: "25,000"                           "emissions_threshold_unit": ...,
                                                   "methodology": ...,
                                                   "region": ...,
                                                   "evidence": "<verbatim quote>"
                                                 }
```

spaCy's category set (`ORG`, `GPE`, `DATE`, ...) is fixed at training time and
can't express domain concepts like "certification body" or "emissions
threshold" — hence the LLM pass, which can be handed an arbitrary schema at
request time. `evidence` is a manual stand-in for citations (which can't be
combined with structured outputs in one API call): the model quotes its
supporting text, and the code verifies that quote is a real substring of the
chunk before trusting the extraction.

## Key Design Decisions

Several of these were left as open choices and deliberately not defaulted
to silently — worth knowing the reasoning if you're extending this project:

| Decision | Choice | Why |
|---|---|---|
| PDF parsing | PyMuPDF over pdfplumber/unstructured | Fast, sufficient for flat-text extraction; table structure deferred since it wasn't needed until phase 3, and re-parsing later is cheap (ingestion is just a rerunnable script) |
| Vector store | Chroma over FAISS | Bundles persistence + metadata storage + native filtering out of the box; FAISS's raw performance ceiling only matters at a scale this project doesn't operate at |
| Chunking | Character-based, not sentence/token-based | Simplest to reason about; accepted occasional mid-word cuts rather than add a sentence-splitter or tokenizer dependency |
| Embedding model | `all-MiniLM-L6-v2` | Fast, no special query/passage prefixing (unlike BGE/E5 families); sufficient for retrieval quality actually observed (94% hit rate@5) |
| Citations | Claude's native Citations API, not hand-rolled `[1]`-style markers | Citations are backed by literal quoted spans the API returns, not freely generated text — closes off the model fabricating a citation number that doesn't correspond to real retrieved text |
| Generation model | Sonnet 5 over Opus | Grounded QA over already-retrieved context is read-and-synthesize, not deep multi-step reasoning — Opus's extra depth isn't likely to show up here, and Sonnet is meaningfully cheaper |
| Entity extraction | spaCy + LLM as two separate tools | Generic NER's label set is fixed at training time and can't express domain-specific fields; the LLM pass can be handed an arbitrary schema without retraining |
| Extraction grounding | Evidence-quote + substring check | Structured outputs and citations can't combine in one call, so this is a cheap (no second LLM call) manual stand-in that catches outright fabricated field values |
| API shape | Separate `/query`, `/ask`, `/extract` endpoints | Lets you isolate whether a bad answer is a retrieval problem or a generation problem, rather than one opaque combined endpoint |
| Citation granularity | Page-level, not section-level | Section-heading detection needs font-size/boldness heuristics that aren't guaranteed to work across inconsistently formatted regulatory PDFs; page-level was the pragmatic choice |
| Deployment | Dropped entirely, runs locally | AWS App Runner (and Cloud Run before it) were evaluated. App Runner has no free tier and doesn't scale to zero — a small config left running costs ~$1.20+/month minimum, real money for a personal demo. Not worth it here. |
| Eval metrics | Added hit-rate@k and MRR alongside precision@k | Precision@k has an artificial ceiling when only 1-2 chunks are truly relevant per question (the common case here) — even perfect retrieval can't score above that ceiling. Hit-rate@k and MRR don't have this problem and better reflect actual retrieval quality. |

## Bugs Found & Fixed

Real issues hit during development, not hypothetical — worth reading if
you're debugging something similar:

- **chromadb/posthog incompatibility** — `chromadb==0.5.5`'s telemetry call
  broke against `posthog>=4`'s changed `capture()` signature. Fixed by
  pinning `posthog<4`.
- **fastapi/starlette version conflict** — installing `streamlit` pulled in
  a newer `starlette` than pinned `fastapi==0.115.0` supported, causing
  `Router.__init__() got an unexpected keyword argument 'on_startup'` at
  server startup. Fixed by upgrading FastAPI to a version compatible with
  the newer Starlette.
- **Extraction schema ambiguity** — the LLM extractor initially
  misclassified a 5-year *monitoring period* as an emissions *threshold*,
  because the field was just named `threshold_value`. Fixed by renaming to
  `emissions_threshold_value` and adding explicit Pydantic field
  descriptions clarifying it excludes durations.
- **Evidence-verification false negatives** — the extraction's
  evidence-quote check (verifying the model's quoted evidence is a real
  substring of the source chunk) failed even on genuine matches, because
  PyMuPDF preserves mid-sentence line-wrap newlines that the model's
  clean-prose quote doesn't reproduce. Fixed with a whitespace-normalization
  step before the substring comparison.
- **Page-numbering offset in the eval ground truth** (the big one) — initial
  eval results looked terrible (precision@5 = 0.10, hit rate@5 = 0.32),
  suggesting badly broken retrieval. Instead of trusting that conclusion,
  checked what was actually being retrieved for a specific failing
  question — and found the retrieved content was topically *close* but not
  the labeled answer. Tracing it further: the document's own printed page
  numbers matched PyMuPDF's physical page count for the first ~19 pages,
  then a 2-page landscape table duplicated two already-used page numbers,
  causing every later printed page number to run 2 behind the physical
  count. The eval set had been labeled using the document's printed
  numbers. After correcting the labels (and manually resolving two
  genuinely ambiguous cases where a duplicated page number could mean
  either of two physical pages), hit rate@5 jumped from 0.32 to **0.94** —
  confirming retrieval was working correctly all along; the ground truth
  data was the actual bug.
- **Latent `.env`-loading fragility** (caught via code review, not from an
  actual failure) — `config.py` loads `.env` as an import-time side effect,
  and `rag/generator.py` / `entities/extractor.py` each create a module-level
  Anthropic client that reads `ANTHROPIC_API_KEY` from the environment. Both
  files happened to work in every existing entry point (`cli.py`,
  `api/main.py`, `eval/run_eval.py`) purely because those files import
  `esg_rag.config` (directly or transitively) before importing either
  module — an accident of import order, not something the code guaranteed.
  A new script importing `entities.extractor` first would have silently
  failed to load `.env` in time. Fixed by adding an explicit
  `import esg_rag.config` to both files instead of relying on import order
  elsewhere.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_lg   # separate download, not covered by pip install
cp .env.example .env
```

**Required:** set `ANTHROPIC_API_KEY` (in `.env` or your shell environment) before
using `ask`, `extract`, `/ask`, `/extract`, or the eval harness — these make real
calls to the Claude API and will fail with an auth error without it. `ingest`,
`query`, and `/ingest`/`/query` don't need it (no LLM call, retrieval only).

## Usage

Put some public ESG/compliance PDFs in `data/raw/`, then:

```bash
export PYTHONPATH=src

# ingest everything in data/raw/
python -m esg_rag.cli ingest data/raw

# retrieval only (no LLM call) -- useful for debugging retrieval separately from generation
python -m esg_rag.cli query "What is the minimum monitoring period for a renewable energy project?"

# retrieval + grounded, cited answer
python -m esg_rag.cli ask "What is the minimum monitoring period for a renewable energy project?"

# spaCy + LLM structured entity extraction over a directory of PDFs
python -m esg_rag.cli extract data/raw
```

Or via the API:

```bash
uvicorn esg_rag.api.main:app --reload --app-dir src

curl -X POST http://127.0.0.1:8000/ingest -F "files=@data/raw/some_doc.pdf"
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "...", "top_k": 5}'
curl -X POST http://127.0.0.1:8000/extract -H "Content-Type: application/json" \
  -d '{"text": "..."}'
```

Or the chat UI (needs the API running separately, above):

```bash
streamlit run frontend/app.py
```

## Evaluation

The eval set was developed and hand-labeled against Carbon Standards
International AG's "Global Tree C-Sink Guidelines" (see Corpus, above) —
`eval/qa_set.json` and `eval/qa_answers -- not seen by model.json` both
reference that document's specific page numbers, so this only makes sense
once it's been downloaded and ingested:

```bash
export PYTHONPATH=src
python -m esg_rag.cli ingest data/raw   # if not already done
python eval/run_eval.py eval/qa_set.json --top-k 5
```

Runs all 34 hand-labeled questions through retrieval + generation and
reports precision@k, hit rate@k, MRR, and citation groundedness. See
Bugs Found & Fixed above for the story behind these specific numbers.

If you relabel `eval/qa_set.json` against a different document, note
`eval/fix_page_offset.py` was a one-off fix specific to this document's
page-numbering quirk (see Bugs Found & Fixed) — not a general-purpose script.

## Testing

```bash
pytest
```

## Config

See `.env.example` — embedding model, chunk size/overlap, vector DB path,
and collection name are all overridable via environment variables.

## Future Work

Things discussed and deliberately deferred during development, not gaps
discovered after the fact:

- **Wire `/extract` into `/ingest`** — currently a standalone demo endpoint;
  running it automatically at ingestion time and storing results as Chroma
  metadata would make filtered retrieval (below) actually possible.
- **Metadata-filtered retrieval** — Chroma supports a native `where` filter
  (e.g. `region="EU"`), discussed at length but never implemented; `store.py`'s
  `query()` would need a `where` parameter, and something (a UI dropdown, not
  natural-language parsing) would need to supply the filter value.
- **Additional extraction fields** — e.g. `monitoring_period` (spaCy catches
  it generically as a `DATE` entity, but the LLM extraction schema doesn't
  currently capture it as a named field). Four edits, in two files —
  the CLI needs no changes (`cmd_extract` just calls `entities.model_dump()`,
  which picks up any field automatically), but the API does, since
  `ExtractResponse` is a separately hand-written schema, not derived from
  `ExtractedEntities`:

  In `src/esg_rag/entities/extractor.py`:
  1. Add the field to `ExtractedEntities`:
     ```python
     class ExtractedEntities(BaseModel):
         ...
         monitoring_period: str | None = Field(
             None, description="Duration of the required monitoring period, e.g. '5 years'"
         )
     ```
  2. Add it to the `other_fields` tuple in `extract_entities()`, so the
     "clear evidence if nothing was extracted" check accounts for it too —
     otherwise a record where only `monitoring_period` got filled would have
     its evidence wrongly nulled out:
     ```python
     other_fields = (
         entities.certification_body,
         entities.emissions_threshold_value,
         entities.emissions_threshold_unit,
         entities.methodology,
         entities.region,
         entities.monitoring_period,  # add here
     )
     ```

  In `src/esg_rag/api/main.py` — without these, the field is silently
  dropped from the API response even though the extraction found it:
  3. Add the field to `ExtractResponse`:
     ```python
     class ExtractResponse(BaseModel):
         ...
         monitoring_period: str | None
     ```
  4. Map it in the `extract()` endpoint's return statement:
     ```python
     return ExtractResponse(
         ...
         monitoring_period=entities.monitoring_period,  # add here
     )
     ```
- **Relation extraction / lightweight knowledge graph** — extending the LLM
  extraction step to also emit relationships between entities (e.g.
  "certification body X requires methodology Y"), rather than isolated
  fields. Discussed as a legitimate phase-6-style extension, not built.
- **Deeper semantic groundedness check (LLM-as-judge)** — the current
  citation-groundedness check is structural (does the cited text literally
  appear in a retrieved chunk); it can't catch a citation that quotes real
  text but misreads it. A second-pass LLM call comparing each claim against
  its cited source would close this gap, at the cost of an extra API call
  per claim during evaluation.
- **Investigate the remaining eval misses** — hit rate@5 is 0.94, not 1.0;
  the last ~6% of questions weren't diagnosed (stopped once the page-offset
  bug was found and fixed).
- **Larger/domain-tuned embedding model** — `all-MiniLM-L6-v2` was chosen for
  speed/simplicity in phase 1, before real retrieval numbers existed. Worth
  revisiting against a model like `all-mpnet-base-v2` now that there's an
  eval harness to actually measure the difference.
- **Section-level citations** — currently page-level; section-heading
  detection (font-size/boldness heuristics, or PDF bookmarks) would give
  more precise citations but isn't guaranteed to work across inconsistently
  formatted regulatory PDFs.
- **Deployment** — deliberately dropped (see Key Design Decisions), but
  could be revisited if a genuinely free-tier-eligible option fits (or if
  paying the small App Runner idle cost becomes acceptable).
