"""The local embedding model. It runs inside this process, so it needs no API key."""

from abc import abstractmethod
from pathlib import Path

from langchain_core.embeddings import Embeddings

from ..settings import SettingsError

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
MODEL_MAX_TOKENS = 512  # the model ignores the rest of a longer text
MODELS_FOLDER = "models"


class ChunkEmbeddings(Embeddings):
    """An embedding model that can say whether it reads a text to its end."""

    @abstractmethod
    def fits(self, text: str) -> bool: ...


class LocalEmbeddings(ChunkEmbeddings):
    """Loads the model at once, and downloads it into the cache folder the first time."""

    def __init__(self, cache_dir: Path) -> None:
        # Imported here because it is slow and large, and Stuffing never needs it.
        from fastembed import TextEmbedding

        try:
            self._model = TextEmbedding(EMBEDDING_MODEL, cache_dir=str(cache_dir / MODELS_FOLDER))
        except Exception as error:  # download, disk and model errors share no base class
            raise SettingsError(
                f"Cannot load the embedding model {EMBEDDING_MODEL}: {error}"
            ) from error

    def fits(self, text: str) -> bool:
        # The tokenizer cuts at the limit, so a count equal to it may mean lost text.
        return self._model.token_count([text]) < MODEL_MAX_TOKENS

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()
