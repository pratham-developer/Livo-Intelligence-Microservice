import numpy as np

from livo_intelligence.nlp.embeddings import SentenceTransformerEncoder, l2_normalize_rows


def test_l2_normalize_rows_produces_unit_vectors_and_handles_zero_row() -> None:
    vectors = np.asarray([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)

    normalized = l2_normalize_rows(vectors)

    assert normalized.dtype == np.float32
    np.testing.assert_allclose(normalized[0], [0.6, 0.8], atol=1e-6)
    np.testing.assert_allclose(normalized[1], [0.0, 0.0], atol=1e-6)


def test_sentence_transformer_encoder_defaults_and_empty_input() -> None:
    encoder = SentenceTransformerEncoder()

    assert encoder.model_name == "AkshitaS/bhasha-embed-v0"
    empty = encoder.encode([])
    assert empty.shape == (0, 0)
    assert empty.dtype == np.float32
