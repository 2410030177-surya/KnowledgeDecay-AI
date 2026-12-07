"""Local CPU Sentence Transformer embedder with lazy loading and offline inference."""

import gc
import os

import numpy as np
from sentence_transformers import SentenceTransformer


class LocalEmbedder:
    """Lazy-loaded CPU embedder using the cached BAAI/bge-small-en-v1.5 model.

    Embeddings are L2-normalized float32 vectors so FAISS Inner Product search
    computes exact cosine similarity.
    """

    def __init__(
        self,
        model_id: str = "BAAI/bge-small-en-v1.5",
        device: str = "cpu",
        batch_size: int = 16,
        query_instruction: str = "Represent this sentence for searching relevant passages: ",
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.batch_size = batch_size
        self.query_instruction = query_instruction
        self._model: SentenceTransformer | None = None

    @property
    def is_loaded(self) -> bool:
        """Return True if the SentenceTransformer model is currently in RAM."""
        return self._model is not None

    def _ensure_loaded(self) -> SentenceTransformer:
        """Load the model strictly from local C-drive cache on CPU when first needed."""
        if self._model is None:
            # Enforce offline mode so no external network calls are made during inference.
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            self._model = SentenceTransformer(
                self.model_id,
                device=self.device,
                local_files_only=True,
            )
        return self._model

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Encode passage/chunk texts into L2-normalized 384-dim float32 vectors."""
        if not texts:
            return np.empty((0, 384), dtype=np.float32)

        model = self._ensure_loaded()
        vectors = model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a natural-language query using BGE's recommended retrieval prefix."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Search query cannot be empty.")

        formatted_query = (
            f"{self.query_instruction}{cleaned}" if self.query_instruction else cleaned
        )
        return self.embed_texts([formatted_query])

    def unload(self) -> None:
        """Release the embedding model from RAM when idle."""
        if self._model is not None:
            self._model = None
            gc.collect()
