from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from livo_intelligence.nlp.clustering import ClusteringConfig, cluster_snippets
from livo_intelligence.nlp.embeddings import l2_normalize_rows
from livo_intelligence.nlp.preprocessing import Snippet


class DeterministicFakeEncoder:
    """Deterministic encoder for testing clustering without loading HuggingFace weights."""

    model_name = "fake-hinglish-encoder-v1"

    def __init__(self, vectors_by_text: dict[str, list[float]]) -> None:
        self._vectors = vectors_by_text

    def encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
        matrix = np.asarray([self._vectors[text] for text in texts], dtype=np.float32)
        return l2_normalize_rows(matrix)


def _domain_topic_vector(dim: int, topic_idx: int, jitter: float = 0.0) -> list[float]:
    """Create a realistic review vector sharing hotel-domain context plus a topic axis."""
    vec = [0.0] * dim
    vec[dim - 1] = 0.78
    vec[topic_idx] = 0.625
    vec[(topic_idx + 1) % (dim - 1)] = jitter
    return vec


def test_cluster_snippets_groups_topics_soft_assigns_noise_and_deduplicates_reviews() -> None:
    snippets: list[Snippet] = []
    vectors: dict[str, list[float]] = {}

    # Topic A (Cleanliness): 9 snippets across 8 reviews (r-1 contributes 2 snippets)
    for i in range(1, 9):
        text = f"Room clean hai {i}"
        snippets.append(
            Snippet(snippet_id=f"r-{i}#s0", review_id=f"r-{i}", hotel_id="h1", text=text, rating=5)
        )
        vectors[text] = _domain_topic_vector(12, 0, jitter=0.005 * i)
    extra_clean = "Bathroom bhi saaf tha"
    snippets.append(
        Snippet(snippet_id="r-1#s1", review_id="r-1", hotel_id="h1", text=extra_clean, rating=5)
    )
    vectors[extra_clean] = _domain_topic_vector(12, 0, jitter=0.015)

    # Topic B (Food): 8 reviews
    for i in range(9, 17):
        text = f"Breakfast tasty tha {i}"
        snippets.append(
            Snippet(snippet_id=f"r-{i}#s0", review_id=f"r-{i}", hotel_id="h1", text=text, rating=4)
        )
        vectors[text] = _domain_topic_vector(12, 4, jitter=0.005 * (i - 8))

    # Near-Topic-A outlier (~0.58 cosine to Topic A -> HDBSCAN marks -1, soft-assign rescues)
    topic_a_base = np.asarray(_domain_topic_vector(12, 0), dtype=np.float32)
    topic_a_unit = topic_a_base / float(np.linalg.norm(topic_a_base))
    ortho_axis = np.zeros(12, dtype=np.float32)
    ortho_axis[8] = 1.0
    near_clean_vec = (0.58 * topic_a_unit + 0.814 * ortho_axis).tolist()

    near_text = "Linen fresh thi"
    snippets.append(
        Snippet(snippet_id="r-17#s0", review_id="r-17", hotel_id="h1", text=near_text, rating=5)
    )
    vectors[near_text] = near_clean_vec

    # Unassignable outliers (orthogonal to both clusters -> cosine 0.0, must be dropped)
    far_text = "Saw a peacock near the gate"
    far_vec_1 = [0.0] * 12
    far_vec_1[9] = 1.0
    snippets.append(
        Snippet(snippet_id="r-18#s0", review_id="r-18", hotel_id="h1", text=far_text, rating=4)
    )
    vectors[far_text] = far_vec_1

    far_text_2 = "Parking gate was painted blue"
    far_vec_2 = [0.0] * 12
    far_vec_2[10] = 1.0
    snippets.append(
        Snippet(snippet_id="r-19#s0", review_id="r-19", hotel_id="h1", text=far_text_2, rating=3)
    )
    vectors[far_text_2] = far_vec_2

    encoder = DeterministicFakeEncoder(vectors)
    result = cluster_snippets(
        snippets,
        encoder,
        review_count=19,
        config=ClusteringConfig(min_reviews_for_analysis=15, noise_similarity_threshold=0.55),
    )

    assert result.requires_llm_fallback is False
    assert result.algorithm_version == "hdbscan-v1"
    assert len(result.clusters) == 2
    assert result.soft_assigned_noise_count == 1
    assert result.dropped_noise_count == 2

    all_texts = {s.text for cluster in result.clusters for s in cluster.snippets}
    assert near_text in all_texts
    assert far_text not in all_texts
    assert far_text_2 not in all_texts

    clean_cluster = next(
        c for c in result.clusters if any(s.text == extra_clean for s in c.snippets)
    )
    assert near_text in {s.text for s in clean_cluster.snippets}
    assert clean_cluster.unique_review_ids.count("r-1") == 1
    assert clean_cluster.review_count == len(clean_cluster.unique_review_ids)


def test_cluster_snippets_runs_umap_path_for_larger_corpus() -> None:
    rng = np.random.default_rng(42)
    snippets: list[Snippet] = []
    vectors: dict[str, list[float]] = {}

    for topic_idx, topic_name in ((0, "clean"), (5, "food"), (10, "wifi")):
        base = np.asarray(_domain_topic_vector(20, topic_idx), dtype=np.float32)
        for i in range(15):
            text = f"{topic_name} feedback {i}"
            snippets.append(
                Snippet(
                    snippet_id=f"{topic_name}-{i}#s0",
                    review_id=f"{topic_name}-{i}",
                    hotel_id="h1",
                    text=text,
                    rating=4,
                )
            )
            vectors[text] = (base + rng.normal(0.0, 0.02, size=20)).tolist()

    result = cluster_snippets(
        snippets,
        DeterministicFakeEncoder(vectors),
        review_count=45,
        config=ClusteringConfig(min_reviews_for_analysis=15),
    )

    assert result.requires_llm_fallback is False
    assert result.algorithm_version == "hdbscan-v1"
    assert len(result.clusters) == 3
    assert sum(c.review_count for c in result.clusters) == 45


def test_cluster_snippets_signals_llm_fallback_when_zero_clusters_found() -> None:
    rng = np.random.default_rng(7)
    snippets: list[Snippet] = []
    vectors: dict[str, list[float]] = {}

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


def test_cluster_snippets_with_zero_snippets_does_not_request_llm_fallback() -> None:
    encoder = DeterministicFakeEncoder({})
    result = cluster_snippets(
        [],
        encoder,
        review_count=15,
        config=ClusteringConfig(min_reviews_for_analysis=15),
    )

    assert result.clusters == []
    assert result.requires_llm_fallback is False
    assert result.algorithm_version == "hdbscan-v1"


def test_cluster_snippets_suppresses_tiny_microclusters_on_large_corpus() -> None:
    rng = np.random.default_rng(11)
    snippets: list[Snippet] = []
    vectors: dict[str, list[float]] = {}

    for topic_idx, topic_name, count in ((0, "clean", 47), (6, "food", 47), (12, "micro", 6)):
        base = np.asarray(_domain_topic_vector(24, topic_idx), dtype=np.float32)
        for i in range(count):
            text = f"{topic_name} item {i}"
            snippets.append(
                Snippet(
                    snippet_id=f"{topic_name}-{i}#s0",
                    review_id=f"{topic_name}-{i}",
                    hotel_id="h1",
                    text=text,
                    rating=4,
                )
            )
            vectors[text] = (base + rng.normal(0.0, 0.015, size=24)).tolist()

    result = cluster_snippets(
        snippets,
        DeterministicFakeEncoder(vectors),
        review_count=100,
        config=ClusteringConfig(min_reviews_for_analysis=15),
    )

    assert result.requires_llm_fallback is False
    assert result.algorithm_version == "hdbscan-v1"
    assert len(result.clusters) == 2
