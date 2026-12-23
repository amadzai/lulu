# A token threshold chooses Stuffing or Retrieval

lulu estimates the Knowledge base's tokens at indexing time (locally, from its size in bytes, so no API key is needed) and uses Stuffing below a configured threshold and Retrieval at or above it (`context_mode: auto`, overridable to `stuff` or `rag`). Most Owners' Knowledge bases are small enough to fit in the prompt, where Stuffing cannot miss a fact and costs little with prompt caching; Retrieval is kept for larger Knowledge bases and is always run in the eval so it stays working even on instances that never use it live.

## Considered Options

- Retrieval only: the usual "RAG bot", but on a small Knowledge base a bad search can miss facts that Stuffing would include.
- Stuffing only: simplest, but cost and latency grow with every Note, and it stops working once the Knowledge base outgrows the context window.
- Per-question routing by an LLM: researched (SELF-ROUTE), rejected as an extra model call per message for no gain at this size.
