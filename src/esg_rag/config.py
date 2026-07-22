"""Central settings, loaded from environment / .env with sane defaults."""

from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
import os

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))

    vector_db_path: Path = Path(os.getenv("VECTOR_DB_PATH", str(PROJECT_ROOT / "vector_db")))
    collection_name: str = os.getenv("COLLECTION_NAME", "esg_docs")

    raw_docs_path: Path = Path(os.getenv("RAW_DOCS_PATH", str(PROJECT_ROOT / "data" / "raw")))


settings = Settings()
