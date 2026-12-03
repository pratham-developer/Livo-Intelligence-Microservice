"""UMAP + HDBSCAN clustering with centroid soft-assignment and fallback signaling."""

from collections import defaultdict
from collections.abc import Sequence
from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from umap.umap_ import UMAP

from livo_intelligence.nlp.embeddings import (
    EmbeddingEncoder,
    l2_normalize_rows,
    l2_normalize_vector,
)
from livo_intelligence.nlp.preprocessing import Snippet

AlgorithmVersion = Literal["hdbscan-v1", "llm-fallback-v1"]

_MIN_MEAN_CENTROID_COSINE = 0.50


class ClusteringConfig(BaseModel):
    """Tunable parameters for UMAP + HDBSCAN Snippet clustering."""

    min_reviews_for_analysis: int = Field(default=15, ge=1)
    noise_similarity_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    max_representatives_per_cluster: int = Field(default=15, ge=1)
    umap_n_components: int = Field(default=8, ge=2)
    umap_n_neighbors: int = Field(default=15, ge=2)
    random_state: int = 42


class TopicCluster(BaseModel):
    """Discovered Snippet cluster ready for LLM Topic naming and sentiment scoring."""

    cluster_id: int
    snippets: list[Snippet]
    representative_snippets: list[Snippet]
    unique_review_ids: tuple[str, ...]
    review_count: int


class ClusteringResult(BaseModel):
    """Output of clustering a Hotel's Snippet corpus."""

    clusters: list[TopicCluster]
    dropped_noise_count: int = Field(ge=0)
    soft_assigned_noise_count: int = Field(ge=0)
    requires_llm_fallback: bool
    algorithm_version: AlgorithmVersion


def _reduce_for_clustering(
    embeddings: NDArray[np.float32],
    config: ClusteringConfig,
) -> NDArray[np.float32]:
    n_samples, n_dims = embeddings.shape
    if n_samples <= 5 or n_dims <= 2:
        return embeddings

    target_components = min(config.umap_n_components, n_dims, max(2, n_samples - 3))
    if n_samples < 25:
        if n_dims <= config.umap_n_components:
            return embeddings
        pca = PCA(n_components=target_components, random_state=config.random_state)
        return np.asarray(pca.fit_transform(embeddings), dtype=np.float32)

    n_neighbors = min(config.umap_n_neighbors, max(4, n_samples // 4), n_samples - 1)
    umap_cls = cast(type[object], UMAP)
    reducer: object = umap_cls(  # type: ignore[call-arg]
        n_components=target_components,
        n_neighbors=n_neighbors,
        min_dist=0.1,
        metric="cosine",
        init="spectral",
        random_state=config.random_state,
        n_jobs=1,
        compatibility_layout=False,
    )
    reduced = reducer.fit_transform(embeddings)  # type: ignore[attr-defined]
    return np.asarray(reduced, dtype=np.float32)


def _compute_min_cluster_size(n_snippets: int) -> int:
    scaled = max(4, min(20, int(0.08 * n_snippets)))
    upper_bound = max(2, n_snippets // 3)
    return min(scaled, upper_bound)


def _empty_result(
    *,
    snippets: Sequence[Snippet],
    review_count: int,
    min_reviews_for_analysis: int,
) -> ClusteringResult:
    can_fallback = len(snippets) > 0 and review_count >= min_reviews_for_analysis
    return ClusteringResult(
        clusters=[],
        dropped_noise_count=len(snippets),
        soft_assigned_noise_count=0,
        requires_llm_fallback=can_fallback,
        algorithm_version="llm-fallback-v1" if can_fallback else "hdbscan-v1",
    )


def cluster_snippets(
    snippets: Sequence[Snippet],
    encoder: EmbeddingEncoder,
    *,
    review_count: int,
    config: ClusteringConfig | None = None,
) -> ClusteringResult:
    """Embed, reduce, and cluster Snippets with noise soft-assignment and fallback detection."""
    cfg = config or ClusteringConfig()
    if len(snippets) < 4:
        return _empty_result(
            snippets=snippets,
            review_count=review_count,
            min_reviews_for_analysis=cfg.min_reviews_for_analysis,
        )

    embeddings = l2_normalize_rows(encoder.encode([s.text for s in snippets]))
    reduced = _reduce_for_clustering(embeddings, cfg)

    min_cluster_size = _compute_min_cluster_size(len(snippets))
    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=max(2, min_cluster_size // 2),
        metric="euclidean",
        copy=True,
    )
    labels = clusterer.fit_predict(reduced)

    grouped_indices: dict[int, list[int]] = defaultdict(list)
    noise_indices: list[int] = []
    for idx, raw_label in enumerate(labels.tolist()):
        label = int(raw_label)
        if label < 0:
            noise_indices.append(idx)
        else:
            grouped_indices[label].append(idx)

    # Dissolve purely random/uncorrelated UMAP groups while preserving valid HDBSCAN clusters
    valid_groups: dict[int, list[int]] = {}
    for cid in sorted(grouped_indices.keys()):
        member_indices = grouped_indices[cid]
        centroid = l2_normalize_vector(embeddings[member_indices].mean(axis=0))
        mean_cos = float(
            np.mean([float(np.dot(embeddings[idx], centroid)) for idx in member_indices])
        )
        if mean_cos >= _MIN_MEAN_CENTROID_COSINE:
            valid_groups[cid] = member_indices
        else:
            noise_indices.extend(member_indices)

    if not valid_groups:
        return _empty_result(
            snippets=snippets,
            review_count=review_count,
            min_reviews_for_analysis=cfg.min_reviews_for_analysis,
        )

    sorted_cluster_ids = sorted(valid_groups.keys())
    centroids = {
        cid: l2_normalize_vector(embeddings[valid_groups[cid]].mean(axis=0))
        for cid in sorted_cluster_ids
    }

    soft_assigned = 0
    dropped_noise = 0
    for idx in noise_indices:
        snippet_vec = embeddings[idx]
        best_cid = max(
            sorted_cluster_ids,
            key=lambda cid: float(np.dot(snippet_vec, centroids[cid])),
        )
        similarity = float(np.dot(snippet_vec, centroids[best_cid]))
        if similarity >= cfg.noise_similarity_threshold:
            valid_groups[best_cid].append(idx)
            soft_assigned += 1
        else:
            dropped_noise += 1

    clusters: list[TopicCluster] = []
    for output_id, cid in enumerate(sorted_cluster_ids):
        member_indices = valid_groups[cid]
        centroid = l2_normalize_vector(embeddings[member_indices].mean(axis=0))
        ranked_indices = sorted(
            member_indices,
            key=lambda idx: float(np.dot(embeddings[idx], centroid)),
            reverse=True,
        )
        member_snippets = [snippets[idx] for idx in member_indices]
        representative_snippets = [
            snippets[idx] for idx in ranked_indices[: cfg.max_representatives_per_cluster]
        ]
        unique_review_ids = tuple(dict.fromkeys(s.review_id for s in member_snippets))
        clusters.append(
            TopicCluster(
                cluster_id=output_id,
                snippets=member_snippets,
                representative_snippets=representative_snippets,
                unique_review_ids=unique_review_ids,
                review_count=len(unique_review_ids),
            )
        )

    return ClusteringResult(
        clusters=clusters,
        dropped_noise_count=dropped_noise,
        soft_assigned_noise_count=soft_assigned,
        requires_llm_fallback=False,
        algorithm_version="hdbscan-v1",
    )
