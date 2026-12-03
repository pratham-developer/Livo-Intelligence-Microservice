import json
from collections.abc import Sequence
from typing import Any

import numpy as np
from fastapi.testclient import TestClient
from numpy.typing import NDArray

from livo_intelligence.api.app import create_app
from livo_intelligence.config import ServiceSettings
from livo_intelligence.db.analysis_store import MongoAnalysisReadStore
from livo_intelligence.db.clustering_store import MongoClusteringStore
from livo_intelligence.db.ingestion_store import MongoReviewIngestionStore
from livo_intelligence.domain import ReclusterRequestedEvent
from livo_intelligence.nlp.clustering import ClusteringConfig
from livo_intelligence.nlp.embeddings import l2_normalize_rows
from livo_intelligence.nlp.llm import LLMProviderError
from livo_intelligence.workers.clustering_worker import (
    ClusteringWorkerProcessor,
    handle_recluster_message,
)
from livo_intelligence.workers.ingestion_consumer import (
    ReviewIngestionProcessor,
    handle_incoming_message,
)

API_KEY = "e2e-internal-secret"
AUTH_HEADERS = {"X-Internal-API-Key": API_KEY}


class InMemoryBroker:
    def __init__(self) -> None:
        self.recluster_queue: list[bytes] = []

    async def publish_recluster_requested(self, event: ReclusterRequestedEvent) -> None:
        self.recluster_queue.append(event.model_dump_json(by_alias=True).encode("utf-8"))


class FakeAmqpDelivery:
    def __init__(self, body: bytes) -> None:
        self.body = body
        self.outcome: str | None = None

    async def ack(self, multiple: bool = False) -> None:
        self.outcome = "ack"

    async def reject(self, requeue: bool = False) -> None:
        self.outcome = f"reject:requeue={requeue}"

    async def nack(self, multiple: bool = False, requeue: bool = True) -> None:
        self.outcome = f"nack:requeue={requeue}"


class E2EEncoder:
    model_name = "e2e-hinglish-encoder"

    def encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
        rows: list[list[float]] = []
        for idx, text in enumerate(texts):
            vec = [0.0] * 12
            vec[11] = 0.78
            lower = text.lower()
            if "clean" in lower or "saaf" in lower:
                vec[0] = 0.625
                vec[1] = 0.002 * ((idx % 3) + 1)
            else:
                vec[4] = 0.625
                vec[5] = 0.002 * ((idx % 3) + 1)
            rows.append(vec)
        return l2_normalize_rows(np.asarray(rows, dtype=np.float32))


class E2ELLMProvider:
    model_name = "qwen/qwen3.8-27b"

    def __init__(self, *, fail: bool = False, on_call: Any = None) -> None:
        self.fail = fail
        self._on_call = on_call

    async def complete_json(self, *, system_prompt: str, user_prompt: str) -> str:
        if self._on_call is not None:
            callback = self._on_call
            self._on_call = None
            await callback()
        if self.fail:
            raise LLMProviderError("Simulated Groq failure")
        payload = json.loads(user_prompt)
        if "snippets" in payload:
            return json.dumps(
                {
                    "items": [
                        {
                            "index": item["index"],
                            "sentiment": (
                                "negative"
                                if any(
                                    bad in item["text"].lower()
                                    for bad in ("slow", "weak", "bad", "nahi")
                                )
                                else "positive"
                            ),
                        }
                        for item in payload["snippets"]
                    ]
                }
            )
        topics = []
        for cluster in payload["clusters"]:
            sample_text = " ".join(cluster["representativeSnippets"]).lower()
            if "clean" in sample_text or "saaf" in sample_text:
                topics.append(
                    {
                        "clusterIds": [cluster["clusterId"]],
                        "name": "Cleanliness",
                        "description": "Room and bathroom hygiene",
                        "summary": "Guests praise clean rooms and bathrooms.",
                    }
                )
            else:
                topics.append(
                    {
                        "clusterIds": [cluster["clusterId"]],
                        "name": "Wi-Fi & Connectivity",
                        "description": "Internet reliability",
                        "summary": "Guests report slow Wi-Fi speed.",
                    }
                )
        return json.dumps({"topics": topics})


def _review_payload(review_id: str, hotel_id: str, content: str, rating: int = 4) -> bytes:
    return json.dumps(
        {
            "schemaVersion": 1,
            "eventId": f"evt-{review_id}",
            "eventType": "ReviewCreated",
            "occurredAt": "2026-12-03T12:00:00Z",
            "reviewId": review_id,
            "hotelId": hotel_id,
            "bookingId": f"booking-{review_id}",
            "rating": rating,
            "content": content,
        }
    ).encode("utf-8")


async def test_end_to_end_ingestion_clustering_api_and_failure_preservation(
    mock_db: Any,
) -> None:
    broker = InMemoryBroker()
    ingestion_store = MongoReviewIngestionStore(mock_db, min_reviews_for_analysis=15)
    clustering_store = MongoClusteringStore(mock_db)
    read_store = MongoAnalysisReadStore(mock_db)

    ingestion_processor = ReviewIngestionProcessor(store=ingestion_store, publisher=broker)
    settings = ServiceSettings(_env_file=None, internal_api_key=API_KEY)
    app = create_app(settings=settings, readiness_checks={}, analysis_store=read_store)

    # 1. Ingest 15 mixed English + Hinglish reviews (triggers generation 1 at 15)
    for i in range(1, 16):
        content = (
            "Room bahut saaf tha lekin wifi slow tha."
            if i % 2 == 1
            else "Bathroom clean hai par wifi signal weak tha."
        )
        delivery = FakeAmqpDelivery(_review_payload(f"r-{i}", "hotel-e2e", content, rating=3))
        await handle_incoming_message(delivery, ingestion_processor)
        assert delivery.outcome == "ack"

    assert len(broker.recluster_queue) == 1

    # 2. Ingest 3 additional reviews BEFORE clustering worker consumes job 1
    for i in range(16, 19):
        delivery = FakeAmqpDelivery(
            _review_payload(f"r-{i}", "hotel-e2e", "Room clean hai", rating=5)
        )
        await handle_incoming_message(delivery, ingestion_processor)
        assert delivery.outcome == "ack"

    # Coalesced: still only 1 queued job while status is PENDING
    assert len(broker.recluster_queue) == 1

    with TestClient(app) as client:
        pending_resp = client.get("/api/v1/hotels/hotel-e2e/analysis", headers=AUTH_HEADERS)
        assert pending_resp.status_code == 200
        assert pending_resp.json()["status"] == "PENDING"

        # 3. Worker consumes generation 1 (watermark_seq=18 captured on claim); while
        #    clustering is mid-flight, r-19 arrives so pendingReviewCount must end at 1.
        async def _arrive_mid_run() -> None:
            mid_delivery = FakeAmqpDelivery(
                _review_payload("r-19", "hotel-e2e", "Room clean hai", rating=5)
            )
            await handle_incoming_message(mid_delivery, ingestion_processor)
            assert mid_delivery.outcome == "ack"

        worker_processor = ClusteringWorkerProcessor(
            store=clustering_store,
            encoder=E2EEncoder(),
            llm_provider=E2ELLMProvider(on_call=_arrive_mid_run),
            clustering_config=ClusteringConfig(min_reviews_for_analysis=15),
        )
        job1 = FakeAmqpDelivery(broker.recluster_queue.pop(0))
        await handle_recluster_message(job1, worker_processor)
        assert job1.outcome == "ack"

        ready_resp = client.get("/api/v1/hotels/hotel-e2e/analysis", headers=AUTH_HEADERS)
        assert ready_resp.status_code == 200
        ready_body = ready_resp.json()
        assert ready_body["status"] == "READY"
        assert ready_body["refreshStatus"] == "IDLE"
        assert ready_body["generation"] == 1
        assert ready_body["currentReviewCount"] == 19
        assert ready_body["analyzedReviewCount"] == 18
        assert {t["name"] for t in ready_body["topics"]} == {
            "Cleanliness",
            "Wi-Fi & Connectivity",
        }
        clean_topic = next(t for t in ready_body["topics"] if t["name"] == "Cleanliness")
        wifi_topic = next(t for t in ready_body["topics"] if t["name"] == "Wi-Fi & Connectivity")
        assert clean_topic["sentiment"] == {"positive": 18, "neutral": 0, "negative": 0}
        assert wifi_topic["sentiment"] == {"positive": 0, "neutral": 0, "negative": 15}

        mid_status = client.get("/api/v1/hotels/hotel-e2e/analysis/status", headers=AUTH_HEADERS)
        assert mid_status.json()["pendingReviewCount"] == 1

        # 4. Ingest 9 more reviews (1 + 9 = 10 = dynamic threshold) -> triggers gen 2
        for i in range(20, 29):
            delivery = FakeAmqpDelivery(
                _review_payload(f"r-{i}", "hotel-e2e", "Room clean hai", rating=5)
            )
            await handle_incoming_message(delivery, ingestion_processor)
        assert len(broker.recluster_queue) == 1

        # 5. Simulate permanent Groq failure on generation 2 -> preserves generation 1 on API
        failing_worker = ClusteringWorkerProcessor(
            store=clustering_store,
            encoder=E2EEncoder(),
            llm_provider=E2ELLMProvider(fail=True),
        )
        job2 = FakeAmqpDelivery(broker.recluster_queue.pop(0))
        await handle_recluster_message(job2, failing_worker)
        assert job2.outcome == "reject:requeue=False"

        after_fail = client.get("/api/v1/hotels/hotel-e2e/analysis", headers=AUTH_HEADERS)
        after_fail_status = client.get(
            "/api/v1/hotels/hotel-e2e/analysis/status",
            headers=AUTH_HEADERS,
        )
        assert after_fail.status_code == 200
        assert after_fail.json()["status"] == "READY"
        assert after_fail.json()["refreshStatus"] == "FAILED"
        assert after_fail.json()["generation"] == 1
        assert len(after_fail.json()["topics"]) == 2
        assert after_fail_status.json()["pendingReviewCount"] == 10
        assert after_fail_status.json()["publishedGeneration"] == 1
