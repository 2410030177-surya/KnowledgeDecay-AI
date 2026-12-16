"""Centralized application configuration for KnowledgeDecay AI.

All storage paths stay on the local C: drive workspace or standard user caches.
Embedding and NLI models run on CPU so the RTX 2050 (4 GB VRAM) remains
dedicated to local Ollama inference.
"""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env if present."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Project paths (C drive only)
    project_root: Path = PROJECT_ROOT
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_data_dir: Path = PROJECT_ROOT / "data" / "processed"
    synthetic_corpus_dir: Path = PROJECT_ROOT / "data" / "synthetic_corpus"
    sqlite_db_path: Path = PROJECT_ROOT / "data" / "processed" / "knowledgedecay.db"
    faiss_index_path: Path = PROJECT_ROOT / "data" / "processed" / "chunks.faiss"

    # Local Ollama settings (localhost only)
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.2:3b"
    ollama_fallback_model: str = "llama3.2:1b"
    ollama_temperature: float = 0.1
    ollama_num_ctx: int = 2048
    ollama_max_tokens: int = 256
    ollama_timeout_seconds: float = 120.0
    ollama_keep_alive: str = "5m"

    # Local Hugging Face models (CPU inference)
    embedding_model_id: str = "BAAI/bge-small-en-v1.5"
    nli_model_id: str = "cross-encoder/nli-deberta-v3-small"
    embedding_device: str = "cpu"
    nli_device: str = "cpu"
    embedding_dim: int = 384
    embedding_batch_size: int = 16
    embedding_query_instruction: str = (
        "Represent this sentence for searching relevant passages: "
    )

    # Chunking and semantic search defaults
    chunk_size: int = 500
    chunk_overlap: int = 100
    default_top_k: int = 5

    # Basic RAG defaults (Phase 6)
    rag_top_k: int = 3
    rag_min_similarity: float = 0.55
    rag_max_context_tokens: int = 1200

    # NLI contradiction detection defaults (Phase 7)
    nli_batch_size: int = 8
    nli_candidate_min_similarity: float = 0.65
    nli_max_candidates_per_chunk: int = 3
    nli_contradiction_threshold: float = 0.70
    nli_ambiguous_threshold: float = 0.45

    # Duplicate & outdated detection defaults (Phase 8)
    duplicate_semantic_threshold: float = 0.85
    duplicate_entailment_threshold: float = 0.70
    duplicate_max_candidates_per_chunk: int = 5
    outdated_candidate_min_similarity: float = 0.60
    outdated_nli_contradiction_threshold: float = 0.65

    # Temporal RAG defaults (Phase 9)
    temporal_top_k: int = 3
    temporal_min_similarity: float = 0.55
    temporal_candidate_pool_size: int = 20
    temporal_max_candidate_pool: int = 50
    temporal_nli_conflict_threshold: float = 0.65

    # Knowledge graph & change impact defaults (Phase 10)
    graph_related_min_similarity: float = 0.72
    graph_max_related_per_doc: int = 3
    graph_default_max_depth: int = 2
    graph_max_visual_nodes: int = 40

    # AI corrections & human review defaults (Phase 11)
    correction_top_k: int = 3
    correction_min_similarity: float = 0.50
    correction_max_context_tokens: int = 1200
    default_reviewer_label: str = "local_reviewer"

    # Ingestion & upload limits (C drive only; kept consistent with .streamlit/config.toml)
    max_upload_size_mb: int = 25
    allowed_extensions: tuple[str, ...] = (".pdf", ".txt")

    # Privacy / offline flags
    hf_hub_offline: bool = False
    transformers_offline: bool = False

    @property
    def max_upload_bytes(self) -> int:
        """Maximum allowed upload file size in bytes."""
        return self.max_upload_size_mb * 1024 * 1024


def get_settings() -> Settings:
    """Return a validated Settings instance."""
    return Settings()
