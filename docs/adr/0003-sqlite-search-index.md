# The Retrieval index is one SQLite file

Vectors (`sqlite-vec`) and BM25 keyword search (FTS5) live in a single local SQLite file, so Hybrid search needs no separate database service. With one Owner per instance and embeddings computed locally, a Postgres/pgvector or Qdrant server would add a service to run and secure for no benefit at this scale.
