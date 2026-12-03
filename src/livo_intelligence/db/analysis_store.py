"""Read store interface and MongoDB adapter for Hotel Analysis and Clustering State."""

import asyncio
from collections.abc import Mapping
from typing import Any, Protocol

from pymongo import ASCENDING, DESCENDING
from pymongo.database import Database

from livo_intelligence.domain import (
    HotelAnalysisDocument,
    HotelClusteringStateDocument,
    HotelInsightSnapshot,
)


class AnalysisReadStore(Protocol):
    """Narrow read seam for fetching published Hotel Analysis and Clustering State."""

    async def ensure_indexes(self) -> None:
        """Create required database indexes idempotently."""
        ...

    async def get_hotel_insight(self, hotel_id: str) -> HotelInsightSnapshot:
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
            self._analyses.create_index(
                [("hotelId", ASCENDING), ("generation", DESCENDING)],
                unique=True,
                name="idx_hotel_generation_unique",
            )
            self._states.create_index(
                [("status", ASCENDING), ("lastClusteredAt", ASCENDING)],
                name="idx_state_status_last_clustered",
            )

        await asyncio.to_thread(_create)

    async def get_hotel_insight(self, hotel_id: str) -> HotelInsightSnapshot:
        """Load the hotel's Clustering State and its published Generation document."""

        def _fetch() -> HotelInsightSnapshot:
            raw_state = self._states.find_one({"_id": hotel_id})
            if raw_state is None:
                return HotelInsightSnapshot()

            state = HotelClusteringStateDocument.model_validate(raw_state)
            analysis: HotelAnalysisDocument | None = None
            if state.published_generation is not None:
                raw_analysis = self._analyses.find_one(
                    {"hotelId": hotel_id, "generation": state.published_generation}
                )
                if raw_analysis is not None:
                    analysis = HotelAnalysisDocument.model_validate(raw_analysis)

            return HotelInsightSnapshot(state=state, analysis=analysis)

        return await asyncio.to_thread(_fetch)
