# Aggregate-only insights API behind an internal key boundary

The Python service stores raw review text in MongoDB solely as input to the clustering and summarization pipeline, while exposing only aggregate topic counts, sentiment breakdowns, and summaries over HTTP. All `/api/v1/*` endpoints fail closed unless a configured `X-Internal-API-Key` header matches the Spring Boot backend's shared secret.

## Considered Options

- **Paginated topic-to-review endpoints**: Rejected to uphold the aggregate-only product constraint and eliminate per-topic review membership storage, pagination complexity, and PII exposure risk.
- **Network-only isolation without an API key**: Rejected because the service may run across hosts or containers where defense-in-depth at the FastAPI boundary is required.
