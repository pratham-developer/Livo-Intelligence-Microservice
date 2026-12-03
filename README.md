# Livo Intelligence Service

Asynchronous Python microservice for hotel **Review** ingestion, multilingual (**English + Hinglish**) **Topic** discovery, deterministic sentiment aggregation, and read-only aggregate insights for the Livo platform.

---

## Architecture Overview

The service runs as **three independent processes** built from one codebase and CLI (`livo-intelligence`), decoupling low-latency HTTP reads, high-throughput message ingestion, and CPU/LLM-intensive NLP clustering:

```text
Spring Boot Backend
  │
  ├──(AMQP: msg.exchange / review.create.key)──▶ review.create.msg.queue (DLQ: msg.dlq)
  │                                                      │
  │                                                      ▼
  │                                        [1. ingestion-consumer]
  │                                           • Idempotent insert -> hotel_reviews
  │                                           • Atomic seq Watermark -> hotel_clustering_state
  │                                           • Coalesced trigger (threshold: 15 reviews)
  │                                                      │
  │                                  (AMQP: intelligence.exchange / hotel.recluster.key)
  │                                                      │
  │                                                      ▼
  │                                         hotel.recluster.msg.queue (DLQ: hotel.recluster.dlq.queue)
  │                                                      │
  │                                                      ▼
  │                                        [2. clustering-worker] (prefetch=1)
  │                                           • English + Hinglish clause splitting
  │                                           • Local embeddings (AkshitaS/bhasha-embed-v0)
  │                                           • UMAP + HDBSCAN + cosine noise soft-assignment
  │                                           • Batched sentiment & consolidated Topic synthesis (Groq)
  │                                           • Immutable Generation publish -> hotel_analyses
  │                                           • Hourly 15-day periodic refresh sweep
  │
  └──(HTTP + X-Internal-API-Key)──────────────▶ [3. api] (FastAPI / Uvicorn)
                                                 • Aggregate-only /api/v1 insights & status
                                                 • Open /health and /ready probes
```

### Core Engineering Guarantees

- **Aggregate-only insights boundary ([ADR-0001](docs/adr/0001-aggregate-only-insights-and-internal-auth.md)):** Raw guest review text is persisted in MongoDB strictly as internal pipeline input and is never returned over HTTP (`reviewId`s and raw comments are excluded from all responses).
- **Fail-closed internal authentication:** All `/api/v1/*` routes enforce `X-Internal-API-Key` using constant-time verification (`hmac.compare_digest`). Startup fails fast if `INTERNAL_API_KEY` (for `api`) or `GROQ_API_KEY` (for `clustering-worker`) is missing or blank.
- **Standalone-MongoDB crash safety ([ADR-0003](docs/adr/0003-atomic-seq-watermark-and-generation-publishing.md)):** Per-hotel monotonic `seq` watermarks and immutable `<hotelId>:gen:<generation>` documents provide consistent reads and zero lost updates without requiring a MongoDB replica set. Failed clustering jobs record diagnostics (`FAILED`) while keeping the last published `READY` generation intact.
- **Multilingual Hinglish NLP pipeline ([ADR-0002](docs/adr/0002-clause-splitting-and-local-hinglish-embeddings.md)):** Splits mixed-sentiment English and Hinglish reviews (`but`, `however`, `although`, `yet`, `lekin`, `par`, `magar`, `halanki`) into single-aspect **Snippets**, embeds locally via `AkshitaS/bhasha-embed-v0`, discovers density clusters via UMAP + HDBSCAN (`>= 0.55` cosine noise soft-assignment, `llm-fallback-v1` when zero clusters emerge), and consolidates overlapping clusters under a strict partition with deterministic unique-review sentiment math.
- **LLM rate-limit resilience:** Deduplicates identical snippet text per hotel before batched sentiment classification (`llm_batch_size=20`), strips `<think>` blocks, requests compact JSON, and retries `429` / `5xx` responses using `Retry-After` headers or parsed body cooldown durations plus exponential backoff.

---

## Tech Stack

| Layer | Technology |
| --- | --- |
| **Runtime** | Python 3.11+ |
| **Web API** | FastAPI, Uvicorn, Pydantic v2, `pydantic-settings` |
| **Messaging** | RabbitMQ via `aio-pika` (publisher confirms, DLQ routing) |
| **Persistence** | MongoDB via `pymongo` (`tz_aware=True`) |
| **Embeddings & Clustering** | `sentence-transformers` (`AkshitaS/bhasha-embed-v0`), `umap-learn`, `scikit-learn` (`HDBSCAN`), `numpy` |
| **LLM Inference** | Swappable `LLMProvider` adapter defaulting to Groq (`qwen/qwen3.8-27b`) |
| **Observability & Quality** | `structlog` JSON logging, `pytest`, `pytest-asyncio`, `mypy --strict`, `ruff` |

---

## HTTP API Reference

Operational probes are unauthenticated; all `/api/v1/*` endpoints require header `X-Internal-API-Key: <INTERNAL_API_KEY>` (returns `401` on missing/invalid key, `503` if MongoDB is unavailable).

### Endpoints

| Method | Path | Auth | Description |
| --- | --- | --- | --- |
| `GET` | `/health` | Open | Process liveness probe (`{"status": "ok"}`). |
| `GET` | `/ready` | Open | Dependency readiness probe verifying MongoDB and RabbitMQ (`200 ready` / `503 not_ready`). |
| `GET` | `/api/v1/hotels/{hotelId}/analysis` | `X-Internal-API-Key` | Returns current analysis status and aggregate **Topics** (or `INSUFFICIENT_DATA` with `topics: []` below `MIN_REVIEWS_FOR_ANALYSIS`). |
| `GET` | `/api/v1/hotels/{hotelId}/analysis/status` | `X-Internal-API-Key` | Returns lightweight operational freshness metadata (`pendingReviewCount`, generations, `lastClusteredAt`, `lastError`). |

### Status Values

- **`status` (`AnalysisStatus`):** `INSUFFICIENT_DATA`, `READY`, `PENDING`, `PROCESSING`, `FAILED`
- **`refreshStatus` (`ClusteringLifecycleStatus`):** `INSUFFICIENT_DATA`, `IDLE`, `PENDING`, `PROCESSING`, `FAILED`

### Example Response (`GET /api/v1/hotels/{hotelId}/analysis`)

```json
{
  "hotelId": "hotel-16",
  "status": "READY",
  "refreshStatus": "IDLE",
  "minReviewsRequired": 15,
  "currentReviewCount": 66,
  "analyzedReviewCount": 66,
  "generation": 3,
  "generatedAt": "2026-12-03T17:50:19.240000Z",
  "topics": [
    {
      "topicId": "gen3-topic-1",
      "name": "Room Comfort & Staff",
      "description": "Feedback on room cleanliness, noise levels, facilities, and staff friendliness.",
      "summary": "Guests frequently praised clean rooms and warm staff, though minor issues with noise and outdated amenities created mixed overall sentiment.",
      "reviewCount": 62,
      "sentiment": {
        "positive": 29,
        "neutral": 11,
        "negative": 22
      },
      "sentimentLabel": "Mixed",
      "positiveSentimentPercentage": 46.8
    }
  ]
}
```

---

## Messaging & Storage Contracts

### RabbitMQ Topology

| Role | Exchange | Routing Key | Queue | Notes |
| --- | --- | --- | --- | --- |
| **Inbound reviews (Spring Boot owned)** | `msg.exchange` | `review.create.key` | `review.create.msg.queue` | Opened with `passive=True`; invalid schemas route to DLQ (`reject(requeue=False)`). |
| **Recluster jobs (Python owned)** | `intelligence.exchange` | `hotel.recluster.key` | `hotel.recluster.msg.queue` | Durable direct exchange declared idempotently; worker consumes with `prefetch=1`. |
| **Recluster DLQ (Python owned)** | `intelligence.dlq.exchange` | `hotel.recluster.dlq.key` | `hotel.recluster.dlq.queue` | Receives permanently failed or poison reclustering messages. |

Inbound `ReviewCreated` event contract (`extra="forbid"`):

```json
{
  "schemaVersion": 1,
  "eventId": "evt-123",
  "eventType": "ReviewCreated",
  "occurredAt": "2026-12-03T12:00:00Z",
  "reviewId": "review-1",
  "hotelId": "hotel-7",
  "bookingId": "booking-1",
  "rating": 4,
  "content": "Room clean tha lekin wifi bilkul slow tha."
}
```

### MongoDB Collections & Indexes

All indexes are initialized idempotently at service/worker startup (`ensure_all_indexes`):

- `hotel_reviews`: Raw ingested reviews keyed by `reviewId` (`_id`), indexed on `(hotelId, seq)` (`idx_reviews_hotel_seq`).
- `hotel_clustering_state`: Per-hotel (`_id = hotelId`) monotonic watermark (`latestSeq`, `lastClusteredSeq`), counts, lifecycle status, and generation pointers, indexed on `(status, lastClusteredAt)` (`idx_state_status_last_clustered`).
- `hotel_analyses`: Immutable published generations keyed by `<hotelId>:gen:<generation>`, uniquely indexed on `(hotelId, generation DESC)` (`idx_hotel_generation_unique`).

---

## Configuration

Settings load from environment variables or `.env` via `ServiceSettings` ([`.env.example`](.env.example)).

| Variable | Default | Description |
| --- | --- | --- |
| `INTERNAL_API_KEY` | *Required for `api`* | Shared secret verified against `X-Internal-API-Key`. |
| `GROQ_API_KEY` | *Required for `clustering-worker`* | Groq API key when `LLM_PROVIDER=groq`. |
| `LLM_PROVIDER` | `groq` | Registered `LLMProvider` adapter name. |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | Groq chat completion model identifier. |
| `LLM_BATCH_SIZE` | `20` | Max unique snippets per sentiment classification batch. |
| `LLM_MAX_RETRIES` | `4` | Retries on `429`, `5xx`, timeout, or connection errors. |
| `LLM_BASE_BACKOFF_SECONDS` | `1.0` | Exponential backoff base delay added to parsed cooldowns. |
| `LLM_TIMEOUT_SECONDS` | `45.0` | Per-request LLM HTTP timeout in seconds. |
| `API_HOST` / `API_PORT` | `0.0.0.0` / `8000` | Uvicorn bind host and port. |
| `LOG_LEVEL` / `LOG_JSON` | `INFO` / `true` | Log severity and structured JSON formatting toggle. |
| `READINESS_TIMEOUT_SECONDS` | `2.0` | Timeout per dependency probe on `/ready`. |
| `MONGODB_URI` | `mongodb://localhost:27017` | MongoDB connection URI (`mongodb://` or `mongodb+srv://`). |
| `MONGODB_DATABASE` | `livo_intelligence` | Target MongoDB database name. |
| `RABBITMQ_URL` | `amqp://guest:guest@localhost:5672/` | RabbitMQ AMQP URL (`amqp://` or `amqps://`). |
| `RABBITMQ_INGESTION_PREFETCH` | `50` | Prefetch count for `ingestion-consumer`. |
| `MIN_REVIEWS_FOR_ANALYSIS` | `15` | Minimum reviews before triggering clustering & returning `READY`. |
| `EMBEDDING_MODEL` | `AkshitaS/bhasha-embed-v0` | Local HuggingFace `SentenceTransformer` model. |
| `PERIODIC_REFRESH_DAYS` | `15` | Days before an `IDLE` hotel is eligible for periodic refresh. |
| `PERIODIC_SWEEP_INTERVAL_SECONDS` | `3600` | Interval between periodic refresh sweeps (`clustering-worker`). |
| `ANALYSIS_RETENTION_GENERATIONS` | `3` | Number of historical `Generation` docs kept per hotel. |
| `RABBITMQ_*` | *See `.env.example`* | Queue, exchange, and routing-key overrides for ingestion & reclustering. |

---

## Quickstart

### Prerequisites

- Python `>= 3.11`
- Running MongoDB and RabbitMQ instances (with Spring Boot's `review.create.msg.queue` declared if running `ingestion-consumer`)
- Valid `INTERNAL_API_KEY` and `GROQ_API_KEY`

### Local Setup (Virtual Environment)

```zsh
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"

cp .env.example .env
# Edit .env to set INTERNAL_API_KEY and GROQ_API_KEY
```

Start each process in its own terminal session:

```zsh
livo-intelligence api
livo-intelligence ingestion-consumer
livo-intelligence clustering-worker
```

Verify the API process:

```zsh
curl -s http://localhost:8000/health
curl -s http://localhost:8000/ready
curl -s -H "X-Internal-API-Key: $INTERNAL_API_KEY" \
  http://localhost:8000/api/v1/hotels/hotel-16/analysis
```

### Docker Compose

Run all three containers (`api`, `ingestion-consumer`, `clustering-worker`):

```zsh
cp .env.example .env
# Configure INTERNAL_API_KEY and GROQ_API_KEY in .env
docker compose up --build
```

`docker-compose.yml` defaults container connectivity to `host.docker.internal` (`DOCKER_MONGODB_URI`, `DOCKER_RABBITMQ_URL`) so containers can reach host-local MongoDB and RabbitMQ out of the box; override those variables for containerized or managed cloud brokers.

---

## Development & Verification

### Automated Checks

```zsh
.venv/bin/pytest -v
.venv/bin/mypy src tests scripts
.venv/bin/ruff check src tests scripts
```

### Live Hinglish Pipeline Evaluation

Run an end-to-end evaluation against a sample corpus of mixed English + Hinglish hotel reviews (requires `GROQ_API_KEY` and downloads `AkshitaS/bhasha-embed-v0` on first run):

```zsh
.venv/bin/python scripts/evaluate_hinglish.py
```

---

## Repository Structure

```text
├── docs/
│   ├── adr/                # Architecture Decision Records (ADR-0001 to ADR-0003)
│   └── agents/             # Issue tracker, triage, and domain documentation conventions
├── scripts/
│   └── evaluate_hinglish.py # Standalone live Hinglish clustering & Groq evaluation script
├── src/livo_intelligence/
│   ├── api/                # FastAPI app factory, routes, auth dependency, response schemas
│   ├── db/                 # MongoDB stores and idempotent index definitions
│   ├── messaging/          # RabbitMQ topology, publisher, consumer dispatch
│   ├── nlp/                # Clause splitting, embeddings, UMAP/HDBSCAN, Groq LLM, sentiment, synthesis
│   ├── pipeline/           # Hotel analysis corpus orchestration & invariant checks
│   ├── workers/            # Ingestion consumer & clustering worker (+ periodic refresh loop)
│   ├── cli.py              # livo-intelligence process entrypoint
│   ├── config.py           # Pydantic v2 ServiceSettings
│   ├── domain.py           # Core domain & boundary models
│   ├── logging.py          # structlog configuration
│   └── probes.py           # MongoDB & RabbitMQ readiness checks
├── tests/                  # Unit & end-to-end test suites
├── Dockerfile
├── docker-compose.yml
├── GLOSSARY.md             # Ubiquitous domain language
└── pyproject.toml
```

---

## Domain Docs & ADRs

- [Ubiquitous Domain Glossary](GLOSSARY.md)
- [ADR-0001: Aggregate-only insights API behind an internal key boundary](docs/adr/0001-aggregate-only-insights-and-internal-auth.md)
- [ADR-0002: Clause-level clustering with local Hinglish embeddings and swappable LLM provider](docs/adr/0002-clause-splitting-and-local-hinglish-embeddings.md)
- [ADR-0003: Per-hotel sequence watermarks and generation-keyed analysis publishing](docs/adr/0003-atomic-seq-watermark-and-generation-publishing.md)
