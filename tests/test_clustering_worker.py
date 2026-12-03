import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
from numpy.typing import NDArray

from livo_intelligence.config import ServiceSettings
from livo_intelligence.db.clustering_store import MongoClusteringStore
from livo_intelligence.domain import HotelAnalysisDocument, ReclusterRequestedEvent
from livo_intelligence.messaging.publisher import ReclusterPublishError
from livo_intelligence.nlp.clustering import ClusteringConfig
from livo_intelligence.nlp.embeddings import l2_normalize_rows
from livo_intelligence.nlp.llm import LLMProviderError
from livo_intelligence.workers.clustering_worker import (
    ClusteringWorkerProcessor,
    handle_recluster_message,
    run_periodic_refresh_sweep,
    setup_clustering_channel,
)


class FakeIncomingJobMessage:
    def __init__(self, body: bytes) -> None:
        self.body = body
        self.outcome: str | None = None

    async def ack(self, multiple: bool = False) -> None:
        self.outcome = "ack"

    async def reject(self, requeue: bool = False) -> None:
        self.outcome = f"reject:requeue={requeue}"

    async def nack(self, multiple: bool = False, requeue: bool = True) -> None:
        self.outcome = f"nack:requeue={requeue}"


class FakeEncoder:
    model_name = "fake-bhasha-v0"

    def encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
        rows: list[list[float]] = []
        for idx, text in enumerate(texts):
            vec = [0.0] * 12
            vec[11] = 0.78
            if "clean" in text.lower():
                vec[0] = 0.625
                vec[1] = 0.005 * (idx + 1)
            else:
                vec[4] = 0.625
                vec[5] = 0.005 * (idx + 1)
            rows.append(vec)
        return l2_normalize_rows(np.asarray(rows, dtype=np.float32))


class FakeLLMProvider:
    model_name = "qwen/qwen3.8-27b"

    def __init__(self, *, fail_with: Exception | None = None) -> None:
        self._fail_with = fail_with

    async def complete_json(self, *, system_prompt: str, user_prompt: str) -> str:
        if self._fail_with is not None:
            raise self._fail_with
        payload = json.loads(user_prompt)
        if "snippets" in payload:
            return json.dumps(
                {
                    "items": [
                        {"index": item["index"], "sentiment": "positive"}
                        for item in payload["snippets"]
                    ]
                }
            )
        return json.dumps(
            {
                "topics": [
                    {
                        "clusterIds": [cluster["clusterId"]],
                        "name": f"Topic {cluster['clusterId']}",
                        "description": "Hotel theme",
                        "summary": "Positive guest reviews.",
                    }
                    for cluster in payload["clusters"]
                ]
            }
        )


class FakePublisher:
    def __init__(self, *, fail: bool = False) -> None:
        self.events: list[ReclusterRequestedEvent] = []
        self._fail = fail

    async def publish_recluster_requested(self, event: ReclusterRequestedEvent) -> None:
        if self._fail:
            raise ReclusterPublishError("broker down")
        self.events.append(event)


def _seed_pending_hotel(mock_db: Any, *, hotel_id: str = "hotel-7", generation: int = 1) -> None:
    now = datetime(2026, 12, 3, 10, 0, tzinfo=UTC)
    for seq in range(1, 17):
        topic_word = "Room clean hai" if seq <= 8 else "Breakfast tasty tha"
        mock_db["hotel_reviews"].insert_one(
            {
                "_id": f"{hotel_id}-rev-{seq}",
                "hotelId": hotel_id,
                "rating": 5,
                "content": f"{topic_word} {seq}",
                "createdAt": now,
                "ingestedAt": now,
                "seq": seq,
                "stateApplied": True,
            }
        )
    mock_db["hotel_clustering_state"].insert_one(
        {
            "_id": hotel_id,
            "latestSeq": 16,
            "lastClusteredSeq": None,
            "totalReviewCount": 16,
            "analyzedReviewCount": None,
            "pendingReviewCount": 16,
            "status": "PENDING",
            "requestedGeneration": generation,
            "publishedGeneration": None,
        }
    )


def _job_payload(hotel_id: str = "hotel-7", generation: int = 1, watermark_seq: int = 16) -> bytes:
    return (
        ReclusterRequestedEvent(
            event_id=f"evt-{hotel_id}-{generation}",
            occurred_at=datetime(2026, 12, 3, 12, 0, tzinfo=UTC),
            hotel_id=hotel_id,
            generation=generation,
            watermark_seq=watermark_seq,
        )
        .model_dump_json(by_alias=True)
        .encode("utf-8")
    )


async def test_worker_executes_pipeline_publishes_generation_and_acks(mock_db: Any) -> None:
    _seed_pending_hotel(mock_db, hotel_id="hotel-7", generation=1)
    store = MongoClusteringStore(mock_db)
    processor = ClusteringWorkerProcessor(
        store=store,
        encoder=FakeEncoder(),
        llm_provider=FakeLLMProvider(),
        clustering_config=ClusteringConfig(min_reviews_for_analysis=15),
    )

    msg = FakeIncomingJobMessage(_job_payload())
    await handle_recluster_message(msg, processor)

    assert msg.outcome == "ack"
    state = mock_db["hotel_clustering_state"].find_one({"_id": "hotel-7"})
    assert state["status"] == "IDLE"
    assert state["publishedGeneration"] == 1
    assert state["pendingReviewCount"] == 0

    analysis = HotelAnalysisDocument.model_validate(
        mock_db["hotel_analyses"].find_one({"_id": "hotel-7:gen:1"})
    )
    assert analysis.review_count == 16
    assert len(analysis.topics) == 2


async def test_worker_ignores_stale_generation_and_rejects_malformed_job(mock_db: Any) -> None:
    store = MongoClusteringStore(mock_db)
    processor = ClusteringWorkerProcessor(
        store=store,
        encoder=FakeEncoder(),
        llm_provider=FakeLLMProvider(),
    )

    stale_msg = FakeIncomingJobMessage(_job_payload(hotel_id="hotel-missing", generation=1))
    bad_msg = FakeIncomingJobMessage(b"{invalid-json")

    await handle_recluster_message(stale_msg, processor)
    await handle_recluster_message(bad_msg, processor)

    assert stale_msg.outcome == "ack"
    assert bad_msg.outcome == "reject:requeue=False"


async def test_worker_preserves_prior_generation_marks_failed_and_dlqs_on_llm_error(
    mock_db: Any,
) -> None:
    _seed_pending_hotel(mock_db, hotel_id="hotel-8", generation=2)
    mock_db["hotel_clustering_state"].update_one(
        {"_id": "hotel-8"},
        {"$set": {"publishedGeneration": 1, "lastClusteredSeq": 10, "pendingReviewCount": 6}},
    )
    mock_db["hotel_analyses"].insert_one(
        {
            "_id": "hotel-8:gen:1",
            "hotelId": "hotel-8",
            "analysisSchemaVersion": 1,
            "generation": 1,
            "generatedAt": datetime(2026, 12, 1, 10, 0, tzinfo=UTC),
            "reviewWatermark": 10,
            "reviewCount": 10,
            "algorithmVersion": "hdbscan-v1",
            "embeddingModel": "AkshitaS/bhasha-embed-v0",
            "llmModel": "qwen/qwen3.8-27b",
            "topics": [],
        }
    )

    store = MongoClusteringStore(mock_db)
    processor = ClusteringWorkerProcessor(
        store=store,
        encoder=FakeEncoder(),
        llm_provider=FakeLLMProvider(fail_with=LLMProviderError("Groq 429 retries exhausted")),
    )

    msg = FakeIncomingJobMessage(_job_payload(hotel_id="hotel-8", generation=2))
    await handle_recluster_message(msg, processor)

    assert msg.outcome == "reject:requeue=False"
    state = mock_db["hotel_clustering_state"].find_one({"_id": "hotel-8"})
    assert state["status"] == "FAILED"
    assert state["publishedGeneration"] == 1
    assert state["pendingReviewCount"] == 6
    assert "Groq 429" in state["lastError"]
    assert mock_db["hotel_analyses"].find_one({"_id": "hotel-8:gen:2"}) is None


async def test_periodic_refresh_sweep_enqueues_stale_hotels_and_reverts_on_publish_error(
    mock_db: Any,
) -> None:
    old = datetime.now(UTC) - timedelta(days=16)
    mock_db["hotel_clustering_state"].insert_one(
        {
            "_id": "hotel-stale",
            "latestSeq": 20,
            "lastClusteredSeq": 20,
            "totalReviewCount": 20,
            "analyzedReviewCount": 20,
            "pendingReviewCount": 0,
            "status": "IDLE",
            "requestedGeneration": 1,
            "publishedGeneration": 1,
            "lastClusteredAt": old,
        }
    )
    store = MongoClusteringStore(mock_db)

    # Fail publish first -> reverts back to IDLE cleanly
    failing_pub = FakePublisher(fail=True)
    count_fail = await run_periodic_refresh_sweep(
        store=store,
        publisher=failing_pub,
        periodic_refresh_days=15,
    )
    assert count_fail == 0
    assert mock_db["hotel_clustering_state"].find_one({"_id": "hotel-stale"})["status"] == "IDLE"

    # Succeed on next sweep -> transitions to PENDING and publishes event
    ok_pub = FakePublisher(fail=False)
    count_ok = await run_periodic_refresh_sweep(
        store=store,
        publisher=ok_pub,
        periodic_refresh_days=15,
    )
    assert count_ok == 1
    assert len(ok_pub.events) == 1
    assert ok_pub.events[0].hotel_id == "hotel-stale"
    assert ok_pub.events[0].generation == 2


async def test_worker_marks_failed_and_dlqs_on_unexpected_encoder_error(mock_db: Any) -> None:
    class ExplodingEncoder:
        model_name = "broken-encoder"

        def encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
            raise RuntimeError("HF weights missing")

    _seed_pending_hotel(mock_db, hotel_id="hotel-enc-fail", generation=1)
    processor = ClusteringWorkerProcessor(
        store=MongoClusteringStore(mock_db),
        encoder=ExplodingEncoder(),
        llm_provider=FakeLLMProvider(),
    )

    msg = FakeIncomingJobMessage(_job_payload(hotel_id="hotel-enc-fail", generation=1))
    await handle_recluster_message(msg, processor)

    assert msg.outcome == "reject:requeue=False"
    state = mock_db["hotel_clustering_state"].find_one({"_id": "hotel-enc-fail"})
    assert state["status"] == "FAILED"
    assert "HF weights missing" in state["lastError"]


async def test_setup_clustering_channel_enforces_prefetch_one() -> None:
    class StubQueue:
        def __init__(self, name: str) -> None:
            self.name = name

        async def bind(self, exchange: Any, routing_key: str) -> None:
            return None

    class StubExchange:
        def __init__(self, name: str) -> None:
            self.name = name

    class StubChannel:
        def __init__(self) -> None:
            self.prefetch: int | None = None

        async def set_qos(self, *, prefetch_count: int) -> None:
            self.prefetch = prefetch_count

        async def declare_exchange(self, name: str, *args: Any, **kwargs: Any) -> StubExchange:
            return StubExchange(name)

        async def declare_queue(self, name: str, *args: Any, **kwargs: Any) -> StubQueue:
            return StubQueue(name)

    class StubConnection:
        def __init__(self) -> None:
            self.channel_obj = StubChannel()

        async def channel(self, *, publisher_confirms: bool = False) -> StubChannel:
            return self.channel_obj

    conn = StubConnection()
    channel, queue, _publisher = await setup_clustering_channel(
        conn,  # type: ignore[arg-type]
        ServiceSettings(_env_file=None),
    )

    assert channel.prefetch == 1  # type: ignore[attr-defined]
    assert queue.name == "hotel.recluster.msg.queue"
