from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


@dataclass(frozen=True)
class Settings:
    llm_provider: str = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen3.5:9b-q4_K_M").strip()
    ollama_embed_model: str = os.getenv("OLLAMA_EMBED_MODEL", "bge-m3").strip()

    openai_api_key: str = os.getenv("OPENAI_API_KEY", "").strip()
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()

    rag_host: str = os.getenv("RAG_HOST", "127.0.0.1").strip()
    rag_port: int = int(os.getenv("RAG_PORT", "8790"))

    chroma_persist_dir: Path = (
        PROJECT_ROOT / os.getenv("CHROMA_PERSIST_DIR", "data/chroma_db")
    ).resolve()
    chroma_collection: str = os.getenv("CHROMA_COLLECTION", "sample_sop_kb").strip()

    top_k: int = int(os.getenv("TOP_K", "5"))
    confidence_threshold: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.12"))
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "420"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "80"))


settings = Settings()
