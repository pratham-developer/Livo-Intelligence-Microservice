"""Read store interface and MongoDB adapter for Hotel Analysis and Clustering State."""

import asyncio
from collections.abc import Mapping
from typing import Any, Protocol

import structlog
from pydantic import ValidationError
from pymongo import ASCENDING, DESCENDING
from pymongo.database import Database
from pymongo.errors import PyMongoError

from livo_intelligence.domain import (
    HotelAnalysisDocument,
    HotelAnalysisSnapshot,
    HotelClusteringStateDocument,
)

_logger = structlog.get_logger(__name__)


class AnalysisStoreError(RuntimeError):
    """Raised when Hotel Analysis persistence fails or stored data is inconsistent."""


class AnalysisReadStore(Protocol):
    """Narrow read seam for fetching published Hotel Analysis and Clustering State."""

    async def ensure_indexes(self) -> None:
        """Create required database indexes idempotently."""
        ...

    async def get_hotel_analysis(self, hotel_id: str) -> HotelAnalysisSnapshot:
        """Fetch Clustering State and the active published Hotel Analysis for a Hotel."""
        ...


class MongoAnalysisReadStore:
    """MongoDB-backed implementation of AnalysisReadStore."""

    def __init__(self, database: Database[Mapping[str, Any]]) -> None:
        self._analyses = database["hotel_analyses"]
        self._states = database["hotel_clustering_state"]

    async def ensure_indexes(self) -> None:
        """Create required indexes on hotel_analyses and hotel_clustering_state."""

        def _create() -> None:
            try:
                self._analyses.create_index(
                    [("hotelId", ASCENDING), ("generation", DESCENDING)],
                    unique=True,
                    name="idx_hotel_generation_unique",
                )
                self._states.create_index(
                    [("status", ASCENDING), ("lastClusteredAt", ASCENDING)],
                    name="idx_state_status_last_clustered",
                )
            except PyMongoError as exc:
                _logger.error("analysis_store.ensure_indexes_failed", exc_info=True)
                raise AnalysisStoreError("Failed to initialize MongoDB indexes.") from exc

        await asyncio.to_thread(_create)

    async def get_hotel_analysis(self, hotel_id: str) -> HotelAnalysisSnapshot:
        """Load the Hotel's Clustering State and its published Generation document."""

        def _fetch() -> HotelAnalysisSnapshot:
            try:
                raw_state = self._states.find_one({"_id": hotel_id})
                if raw_state is None:
                    return HotelAnalysisSnapshot()

                state = HotelClusteringStateDocument.model_validate(raw_state)
                analysis: HotelAnalysisDocument | None = None
                if state.published_generation is not None:
                    raw_analysis = self._analyses.find_one(
                        {
                            "hotelId": hotel_id,
                            "generation": state.published_generation,
                        }
                    )
                    if raw_analysis is None:
                        _logger.error(
                            "analysis_store.missing_published_generation",
                            hotel_id=hotel_id,
                            generation=state.published_generation,
                        )
                        raise AnalysisStoreError(
                            f"Published generation {state.published_generation} "
                            f"missing for hotel {hotel_id}."
                        )
                    analysis = HotelAnalysisDocument.model_validate(raw_analysis)

                return HotelAnalysisSnapshot(state=state, analysis=analysis)
            except AnalysisStoreError:
                raise
            except (PyMongoError, ValidationError) as exc:
                _logger.error(
                    "analysis_store.read_failed",
                    hotel_id=hotel_id,
                    exc_info=True,
                )
                raise AnalysisStoreError(
                    f"Failed to read Hotel Analysis for {hotel_id}."
                ) from exc

        return await asyncio.to_thread(_fetch)
