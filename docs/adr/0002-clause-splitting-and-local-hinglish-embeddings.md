# Clause-level clustering with local Hinglish embeddings and swappable LLM provider

Reviews are split into single-aspect English/Hinglish **Snippets** before embedding locally (`AkshitaS/bhasha-embed-v0` via `sentence-transformers`) and clustering with UMAP + HDBSCAN, while sentiment scoring and topic summarization run through a swappable LLM provider interface defaulting to Groq (`qwen/qwen3.8-27b`).

## Considered Options

- **Whole-review clustering**: Rejected because mixed reviews (e.g., positive room, negative Wi-Fi) distort clusters and prevent accurate per-topic sentiment.
- **External embedding APIs or Groq for embeddings**: Groq does not host embedding models, and external embedding APIs add per-token cost and rate-limit bottlenecks during full-corpus reclusters.
- **Local XLM-RoBERTa sentiment model**: Rejected in favor of batched Groq calls (with a swappable provider interface) to avoid ~1.1 GB extra model weight in worker memory and capture Hinglish nuance accurately.
