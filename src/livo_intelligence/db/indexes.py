"""Idempotent MongoDB index initialization shared across stores."""

from collections.abc import Mapping
from typing import Any

from pymongo import ASCENDING, DESCENDING
from pymongo.database import Database


def ensure_all_indexes(database: Database[Mapping[str, Any]]) -> None:
    """Create all intelligence service MongoDB indexes idempotently."""
    database["hotel_reviews"].create_index(
        [("hotelId", ASCENDING), ("seq", ASCENDING)],
        name="idx_reviews_hotel_seq",
    )
    database["hotel_clustering_state"].create_index(
        [("status", ASCENDING), ("lastClusteredAt", ASCENDING)],
        name="idx_state_status_last_clustered",
    )
    database["hotel_analyses"].create_index(
        [("hotelId", ASCENDING), ("generation", DESCENDING)],
        unique=True,
        name="idx_hotel_generation_unique",
    )
