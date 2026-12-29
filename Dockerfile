FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim AS lulu

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-dev
RUN .venv/bin/python -c "from pathlib import Path; from lulu.knowledge.embeddings import LocalEmbeddings; LocalEmbeddings(Path('/cache'))"

ENV PATH="/app/.venv/bin:$PATH" LULU_INSTANCE=/instance LULU_DATA=/data LULU_CACHE=/cache
EXPOSE 8000
CMD ["lulu", "serve", "--host", "0.0.0.0", "--port", "8000"]

FROM lulu AS deploy
COPY instance /instance

FROM lulu
