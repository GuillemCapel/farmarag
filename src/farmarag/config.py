"""Runtime configuration.

Every setting can be overridden with an environment variable prefixed with ``FARMARAG_``
(e.g. ``FARMARAG_LLM_PROVIDER=extractive``) or in a local ``.env`` file.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FARMARAG_", env_file=".env", extra="ignore")

    # --- Paths -----------------------------------------------------------------------------
    data_dir: Path = Path("data")
    corpus_path: Path = Path("data/corpus.jsonl")
    index_dir: Path = Path("data/index")
    cache_dir: Path = Path("data/cache")

    # --- Source: AEMPS CIMA REST API ----------------------------------------------------------
    cima_base_url: str = "https://cima.aemps.es/cima/rest"
    cima_request_delay_s: float = 0.25  # be polite with a public service

    # --- Chunking ---------------------------------------------------------------------------
    chunk_max_chars: int = 1200
    chunk_overlap_chars: int = 200

    # --- Retrieval --------------------------------------------------------------------------
    # "fastembed:<model>" for ONNX models, or "hashing" for the zero-download baseline.
    embedder: str = "fastembed:sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    # "fastembed:<model>" or "none".
    reranker: str = "fastembed:BAAI/bge-reranker-v2-m3-int8"
    retrieval_mode: Literal["bm25", "dense", "hybrid"] = "hybrid"
    top_k: int = 5
    candidates: int = 20
    rrf_k: int = 60
    drug_filter: bool = True
    section_prior: bool = True
    lay_expansion: bool = True
    section_boost: float = 0.5

    # --- Abstention -------------------------------------------------------------------------
    # Minimum retrieval confidence (0-1) required to attempt an answer.
    min_confidence: float = 0.2

    # --- Generation -------------------------------------------------------------------------
    llm_provider: Literal["ollama", "openai", "extractive"] = "ollama"
    llm_model: str = "qwen2.5:3b"
    ollama_url: str = "http://localhost:11434"
    openai_base_url: str = "http://localhost:1234/v1"  # LM Studio / llama.cpp / vLLM
    openai_api_key: str | None = None
    llm_temperature: float = 0.0
    llm_timeout_s: float = 120.0
    llm_fallback_to_extractive: bool = True


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
