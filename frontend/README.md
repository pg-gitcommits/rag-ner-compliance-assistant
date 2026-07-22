# Frontend

`app.py` -- Streamlit chat UI. Calls the FastAPI backend's `/ask` endpoint
over HTTP (separate process, not a direct import). Run with:

```bash
streamlit run frontend/app.py
```

Requires the FastAPI server running separately at `http://127.0.0.1:8000`
(`uvicorn esg_rag.api.main:app --reload --app-dir src`), and at least one
document ingested via `/ingest` or the CLI's `ingest` command.

No region-filter dropdown yet -- `/ask` doesn't accept a metadata filter
parameter (would need `store.py`'s `query()` extended with `where`, per
the Phase 3 discussion). Not wired up.
