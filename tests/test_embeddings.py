from typing import Any

import numpy as np
import pytest

from livo_intelligence.config import ServiceSettings
from livo_intelligence.nlp.embeddings import (
    SentenceTransformerEncoder,
    create_embedding_encoder,
    l2_normalize_rows,
)


def test_l2_normalize_rows_produces_unit_vectors_and_handles_zero_row() -> None:
    vectors = np.asarray([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)

    normalized = l2_normalize_rows(vectors)

    assert normalized.dtype == np.float32
    np.testing.assert_allclose(normalized[0], [0.6, 0.8], atol=1e-6)
    np.testing.assert_allclose(normalized[1], [0.0, 0.0], atol=1e-6)


def test_sentence_transformer_encoder_uses_configured_model_and_encodes_normalized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMBEDDING_MODEL", "custom/hinglish-embed")
    settings = ServiceSettings(_env_file=None)
    encoder = create_embedding_encoder(settings)
    assert encoder.model_name == "custom/hinglish-embed"

    empty = encoder.encode([])
    assert empty.shape == (0, 0)

    loaded_models: list[str] = []

    class StubSentenceTransformer:
        def __init__(self, model_name: str) -> None:
            loaded_models.append(model_name)

        def encode(
            self,
            texts: list[str],
            *,
            normalize_embeddings: bool,
            convert_to_numpy: bool,
            show_progress_bar: bool,
        ) -> Any:
            return np.asarray([[3.0, 4.0] for _ in texts], dtype=np.float32)

    import sentence_transformers

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", StubSentenceTransformer)

    out1 = encoder.encode(["room saaf tha", "wifi slow hai"])
    out2 = encoder.encode(["breakfast good"])

    assert loaded_models == ["custom/hinglish-embed"]
    assert out1.shape == (2, 2)
    assert out2.shape == (1, 2)
    np.testing.assert_allclose(out1[0], [0.6, 0.8], atol=1e-6)


def test_sentence_transformer_encoder_defaults_to_bhasha_embed() -> None:
    assert SentenceTransformerEncoder().model_name == "AkshitaS/bhasha-embed-v0"
