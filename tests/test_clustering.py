from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from livo_intelligence.nlp.clustering import ClusteringConfig, cluster_snippets
from livo_intelligence.nlp.preprocessing import Snippet


class DeterministicFakeEncoder:
    """Deterministic orthogonal-basis encoder for testing clustering without HF weights."""

    model_name = "fake-hinglish-encoder-v1"

    def __init__(self, vectors_by_text: dict[str, list[float]]) -> None:
        self._vectors = vectors_by_text

    def encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
        rows: list[NDArray[np.float32]] = []
        for text in texts:
            vec = np.asarray(self._vectors[text], dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            rows.append(vec / norm if norm > 0.0 else vec)
        return np.vstack(rows)


def _basis(dim: int, idx: int, jitter: float = 0.0) -> list[float]:
    vec = [0.0] * dim
    vec[idx] = 1.0
    vec[(idx + 1) % dim] = jitter
    return vec


def test_cluster_snippets_groups_topics_soft_assigns_noise_and_deduplicates_reviews() -> None:
    snippets: list[Snippet] = []
    vectors: dict[str, list[float]] = {}

    # Topic A (Cleanliness): 8 reviews, 1 review contributes 2 snippets to same cluster
    for i in range(1, 9):
        text = f"Room clean hai {i}"
        snippets.append(
            Snippet(snippet_id=f"r-{i}#s0", review_id=f"r-{i}", hotel_id="h1", text=text, rating=5)
        )
        vectors[text] = _basis(12, 0, jitter=0.01 * i)
    extra_clean = "Bathroom bhi saaf tha"
    snippets.append(
        Snippet(snippet_id="r-1#s1", review_id="r-1", hotel_id="h1", text=extra_clean, rating=5)
    )
    vectors[extra_clean] = _basis(12, 0, jitter=0.025)

    # Topic B (Food): 8 reviews
    for i in range(9, 17):
        text = f"Breakfast tasty tha {i}"
        snippets.append(
            Snippet(snippet_id=f"r-{i}#s0", review_id=f"r-{i}", hotel_id="h1", text=text, rating=4)
        )
        vectors[text] = _basis(12, 5, jitter=0.01 * (i - 8))

    # Near-topic outlier (cosine similarity >= 0.55 to Topic A centroid, far from cluster core
    # enough or isolated so HDBSCAN marks -1, then centroid similarity rescues it)
    near_clean_vec = [0.0] * 12
    near_clean_vec[0] = 0.72
    near_clean_vec[3] = 0.69
    near_text = "Linen fresh thi"
    snippets.append(
        Snippet(snippet_id="r-17#s0", review_id="r-17", hotel_id="h1", text=near_text, rating=5)
    )
    vectors[near_text] = near_clean_vec

    # Unassignable outlier (orthogonal to all clusters -> cosine ~0.0, must be dropped)
    far_text = "Saw a peacock near the gate"
    snippets.append(
        Snippet(snippet_id="r-18#s0", review_id="r-18", hotel_id="h1", text=far_text, rating=4)
    )
    vectors[far_text] = _basis(12, 10)

    encoder = DeterministicFakeEncoder(vectors)
    result = cluster_snippets(
        snippets,
        encoder,
        review_count=18,
        config=ClusteringConfig(min_reviews_for_analysis=15, noise_similarity_threshold=0.55),
    )

    assert result.requires_llm_fallback is False
    assert result.algorithm_version == "hdbscan-v1"
    assert len(result.clusters) == 2

    all_texts = {s.text for cluster in result.clusters for s in cluster.snippets}
    assert near_text in all_texts
    assert far_text not in all_texts
    assert result.dropped_noise_count >= 1

    # Unique review_id provenance: r-1 appears twice in Cleanliness snippets but counts as 1 review
    clean_cluster = next(
        c for c in result.clusters if any(s.text == extra_clean for s in c.snippets)
    )
    assert clean_cluster.unique_review_ids.count("r-1") == 1
    assert clean_cluster.review_count == len(clean_cluster.unique_review_ids)


def test_cluster_snippets_signals_llm_fallback_when_zero_clusters_found() -> None:
    rng = np.random.default_rng(7)
    snippets: list[Snippet] = []
    vectors: dict[str, list[float]] = {}

    # 16 completely scattered orthogonal/random directions -> 0 density clusters
    for i in range(16):
        text = f"Generic note {i}"
        snippets.append(
            Snippet(snippet_id=f"r-{i}#s0", review_id=f"r-{i}", hotel_id="h1", text=text, rating=3)
        )
        vec = [0.0] * 16
        vec[i] = 1.0
        noise = rng.normal(0.0, 0.01, size=16)
        vectors[text] = (np.asarray(vec) + noise).tolist()

    encoder = DeterministicFakeEncoder(vectors)
    result = cluster_snippets(
        snippets,
        encoder,
        review_count=16,
        config=ClusteringConfig(min_reviews_for_analysis=15),
    )

    assert result.clusters == []
    assert result.requires_llm_fallback is True
    assert result.algorithm_version == "llm-fallback-v1"
