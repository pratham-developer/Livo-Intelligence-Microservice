from datetime import UTC, datetime
from typing import Any

import mongomock
import pytest
from fastapi.testclient import TestClient

from livo_intelligence.api.app import create_app
from livo_intelligence.config import ServiceSettings
from livo_intelligence.db.analysis_store import MongoAnalysisReadStore

API_KEY = "spring-boot-shared-secret"
AUTH_HEADERS = {"X-Internal-API-Key": API_KEY}


def _make_client() -> tuple[TestClient, Any]:
    mongo_client: Any = mongomock.MongoClient()
    db = mongo_client["livo_intelligence"]
    settings = ServiceSettings(_env_file=None, internal_api_key=API_KEY)
    app = create_app(
        settings=settings,
        readiness_checks={},
        analysis_store=MongoAnalysisReadStore(db),
    )
    return TestClient(app), db


def test_analysis_endpoints_reject_missing_or_invalid_api_key() -> None:
    client, _ = _make_client()

    with client:
        for path in (
            "/api/v1/hotels/hotel-7/analysis",
            "/api/v1/hotels/hotel-7/analysis/status",
        ):
            missing = client.get(path)
            wrong = client.get(path, headers={"X-Internal-API-Key": "wrong-key"})
            assert missing.status_code == 401
            assert wrong.status_code == 401


def test_unknown_hotel_returns_200_insufficient_data() -> None:
    client, _ = _make_client()

    with client:
        analysis_resp = client.get("/api/v1/hotels/hotel-new/analysis", headers=AUTH_HEADERS)
        status_resp = client.get(
            "/api/v1/hotels/hotel-new/analysis/status", headers=AUTH_HEADERS
        )

    assert analysis_resp.status_code == 200
    assert analysis_resp.json() == {
        "hotelId": "hotel-new",
        "status": "INSUFFICIENT_DATA",
        "refreshStatus": "INSUFFICIENT_DATA",
        "minReviewsRequired": 15,
        "currentReviewCount": 0,
        "analyzedReviewCount": None,
        "generation": None,
        "generatedAt": None,
        "topics": [],
    }
    assert status_resp.status_code == 200
    assert status_resp.json() == {
        "hotelId": "hotel-new",
        "status": "INSUFFICIENT_DATA",
        "refreshStatus": "INSUFFICIENT_DATA",
        "minReviewsRequired": 15,
        "currentReviewCount": 0,
        "analyzedReviewCount": None,
        "pendingReviewCount": 0,
        "publishedGeneration": None,
        "requestedGeneration": None,
        "lastClusteredAt": None,
        "lastError": None,
    }


def test_hotel_below_threshold_returns_200_insufficient_data_with_count() -> None:
    client, db = _make_client()
    db["hotel_clustering_state"].insert_one(
        {
            "_id": "hotel-small",
            "latestSeq": 9,
            "totalReviewCount": 9,
            "pendingReviewCount": 9,
            "status": "INSUFFICIENT_DATA",
        }
    )

    with client:
        response = client.get("/api/v1/hotels/hotel-small/analysis", headers=AUTH_HEADERS)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "INSUFFICIENT_DATA"
    assert body["minReviewsRequired"] == 15
    assert body["currentReviewCount"] == 9
    assert body["topics"] == []


@pytest.mark.parametrize("lifecycle_status", ["PENDING", "PROCESSING", "FAILED"])
def test_hotel_above_threshold_without_published_generation_exposes_lifecycle_status(
    lifecycle_status: str,
) -> None:
    client, db = _make_client()
    db["hotel_clustering_state"].insert_one(
        {
            "_id": "hotel-first-run",
            "latestSeq": 18,
            "totalReviewCount": 18,
            "pendingReviewCount": 18,
            "status": lifecycle_status,
            "requestedGeneration": 1,
            "publishedGeneration": None,
        }
    )

    with client:
        response = client.get("/api/v1/hotels/hotel-first-run/analysis", headers=AUTH_HEADERS)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == lifecycle_status
    assert body["refreshStatus"] == lifecycle_status
    assert body["generation"] is None
    assert body["topics"] == []


def test_published_analysis_returns_aggregate_topics_and_strips_raw_review_fields() -> None:
    client, db = _make_client()
    generated_at = datetime(2026, 12, 3, 8, 30, tzinfo=UTC)

    db["hotel_clustering_state"].insert_one(
        {
            "_id": "hotel-7",
            "latestSeq": 24,
            "lastClusteredSeq": 24,
            "totalReviewCount": 24,
            "analyzedReviewCount": 24,
            "pendingReviewCount": 0,
            "status": "IDLE",
            "requestedGeneration": 1,
            "publishedGeneration": 1,
            "lastClusteredAt": generated_at,
        }
    )
    db["hotel_analyses"].insert_one(
        {
            "_id": "hotel-7:gen:1",
            "hotelId": "hotel-7",
            "analysisSchemaVersion": 1,
            "generation": 1,
            "generatedAt": generated_at,
            "reviewWatermark": 24,
            "reviewCount": 24,
            "algorithmVersion": "hdbscan-v1",
            "embeddingModel": "AkshitaS/bhasha-embed-v0",
            "llmModel": "qwen/qwen3.8-27b",
            "topics": [
                {
                    "topicId": "gen1-topic-1",
                    "name": "Wi-Fi & Connectivity",
                    "description": "Internet speed and router reliability",
                    "summary": "Several guests reported weak Wi-Fi on upper floors.",
                    "reviewCount": 11,
                    "sentiment": {"positive": 3, "neutral": 2, "negative": 6},
                    "sentimentLabel": "Mostly negative",
                    "positiveSentimentPercentage": 27.3,
                    "reviewIds": ["review-1", "review-2"],
                    "rawComments": ["Wifi didn't work"],
                }
            ],
        }
    )

    with client:
        response = client.get("/api/v1/hotels/hotel-7/analysis", headers=AUTH_HEADERS)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "READY"
    assert body["refreshStatus"] == "IDLE"
    assert body["generation"] == 1
    assert body["currentReviewCount"] == 24
    assert body["analyzedReviewCount"] == 24
    assert len(body["topics"]) == 1
    topic = body["topics"][0]
    assert topic == {
        "topicId": "gen1-topic-1",
        "name": "Wi-Fi & Connectivity",
        "description": "Internet speed and router reliability",
        "summary": "Several guests reported weak Wi-Fi on upper floors.",
        "reviewCount": 11,
        "sentiment": {"positive": 3, "neutral": 2, "negative": 6},
        "sentimentLabel": "Mostly negative",
        "positiveSentimentPercentage": 27.3,
    }


@pytest.mark.parametrize("in_flight_status", ["PENDING", "PROCESSING", "FAILED"])
def test_serves_previous_published_generation_across_pending_processing_and_failed(
    in_flight_status: str,
) -> None:
    client, db = _make_client()
    generated_at = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)

    db["hotel_analyses"].insert_one(
        {
            "_id": "hotel-9:gen:2",
            "hotelId": "hotel-9",
            "analysisSchemaVersion": 1,
            "generation": 2,
            "generatedAt": generated_at,
            "reviewWatermark": 40,
            "reviewCount": 40,
            "algorithmVersion": "hdbscan-v1",
            "embeddingModel": "AkshitaS/bhasha-embed-v0",
            "llmModel": "qwen/qwen3.8-27b",
            "topics": [
                {
                    "topicId": "gen2-topic-1",
                    "name": "Cleanliness",
                    "description": "Room hygiene",
                    "summary": "Rooms are spotless.",
                    "reviewCount": 22,
                    "sentiment": {"positive": 20, "neutral": 1, "negative": 1},
                    "sentimentLabel": "Mostly positive",
                    "positiveSentimentPercentage": 90.9,
                }
            ],
        }
    )
    db["hotel_clustering_state"].insert_one(
        {
            "_id": "hotel-9",
            "latestSeq": 52,
            "lastClusteredSeq": 40,
            "totalReviewCount": 52,
            "analyzedReviewCount": 40,
            "pendingReviewCount": 12,
            "status": in_flight_status,
            "requestedGeneration": 3,
            "publishedGeneration": 2,
            "lastClusteredAt": generated_at,
            "lastError": "Groq rate limit exceeded" if in_flight_status == "FAILED" else None,
        }
    )

    with client:
        analysis_resp = client.get("/api/v1/hotels/hotel-9/analysis", headers=AUTH_HEADERS)
        status_resp = client.get("/api/v1/hotels/hotel-9/analysis/status", headers=AUTH_HEADERS)

    assert analysis_resp.status_code == 200
    analysis_body = analysis_resp.json()
    assert analysis_body["status"] == "READY"
    assert analysis_body["refreshStatus"] == in_flight_status
    assert analysis_body["generation"] == 2
    assert analysis_body["topics"][0]["name"] == "Cleanliness"

    assert status_resp.status_code == 200
    status_body = status_resp.json()
    assert status_body["status"] == "READY"
    assert status_body["refreshStatus"] == in_flight_status
    assert status_body["publishedGeneration"] == 2
    assert status_body["requestedGeneration"] == 3
    assert status_body["pendingReviewCount"] == 12


def test_corrupted_published_generation_returns_503() -> None:
    client, db = _make_client()
    db["hotel_clustering_state"].insert_one(
        {
            "_id": "hotel-corrupt",
            "latestSeq": 20,
            "totalReviewCount": 20,
            "pendingReviewCount": 0,
            "status": "IDLE",
            "publishedGeneration": 1,
        }
    )

    with client:
        response = client.get("/api/v1/hotels/hotel-corrupt/analysis", headers=AUTH_HEADERS)

    assert response.status_code == 503


def test_lifespan_ensures_mongodb_indexes_on_startup() -> None:
    client, db = _make_client()

    with client:
        pass

    assert "idx_hotel_generation_unique" in db["hotel_analyses"].index_information()
    assert "idx_state_status_last_clustered" in db["hotel_clustering_state"].index_information()
