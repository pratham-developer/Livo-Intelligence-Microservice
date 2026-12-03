# Per-hotel sequence watermarks and generation-keyed analysis publishing

Each ingested **Review** receives an atomic, monotonically increasing per-**Hotel** `seq` integer used as the clustering **Watermark**, and completed **Hotel Analyses** are written as immutable **Generation** documents rather than overwriting a single mutable record or relying on multi-document transactions.

## Considered Options

- **Timestamp-based watermarks**: Rejected because concurrent or out-of-order deliveries sharing timestamps can skip or double-count reviews across runs.
- **MongoDB multi-document transactions**: Rejected so the service runs reliably on standalone local MongoDB instances without requiring a replica set.

## Consequences

- Ingestion uses two crash-safe steps (`_id` insert followed by atomic `seq` allocation on `hotel_clustering_state`), and clustering queries only reviews with `seq <= watermark`.
- Failed runs preserve the previous published **Generation** intact while marking **Clustering State** as `FAILED`.
