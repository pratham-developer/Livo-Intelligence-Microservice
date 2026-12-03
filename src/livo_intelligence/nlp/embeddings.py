"""Embedding encoder protocol and SentenceTransformer adapter."""

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from livo_intelligence.config import ServiceSettings


class EmbeddingEncoder(Protocol):
    """Narrow seam for generating normalized vector embeddings for Snippets."""

    @property
    def model_name(self) -> str:
        """Identifier of the embedding model."""
        ...

    def encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """Encode input texts into L2-normalized float32 embeddings."""
        ...


def l2_normalize_rows(vectors: NDArray[np.float32]) -> NDArray[np.float32]:
    """Normalize each row vector to unit L2 length."""
    if vectors.size == 0:
        return vectors.astype(np.float32, copy=False)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return (vectors / safe_norms).astype(np.float32, copy=False)


def l2_normalize_vector(vector: NDArray[np.float32]) -> NDArray[np.float32]:
    """Normalize a 1D vector to unit L2 length."""
    norm = float(np.linalg.norm(vector))
    return (vector / norm).astype(np.float32, copy=False) if norm > 0.0 else vector


class SentenceTransformerEncoder:
    """Lazy-loading local SentenceTransformer adapter (defaults to Hinglish-aligned model)."""

    def __init__(self, model_name: str = "AkshitaS/bhasha-embed-v0") -> None:
        self._model_name = model_name
        self._model: object | None = None

    @property
    def model_name(self) -> str:
        """Configured SentenceTransformer model identifier."""
        return self._model_name

    def _get_model(self) -> object:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name)
        return self._model

    def encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """Compute L2-normalized embeddings for a sequence of texts."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        model = self._get_model()
        raw = model.encode(  # type: ignore[attr-defined]
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return l2_normalize_rows(np.asarray(raw, dtype=np.float32))


def create_embedding_encoder(settings: ServiceSettings) -> SentenceTransformerEncoder:
    """Construct the configured local EmbeddingEncoder from ServiceSettings."""
    return SentenceTransformerEncoder(model_name=settings.embedding_model)
