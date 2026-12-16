"""Dense (vector-only) retrieval over a Chroma collection."""
from functools import lru_cache

from langchain_chroma import Chroma

from src.config import SIMPLE_COLLECTION, ConfigError, chroma_dir
from src.models import embedding_signature, get_embeddings


class RetrievalSetupError(ConfigError):
    """The vector DB is missing / empty / built with a different embedding model."""


@lru_cache(maxsize=8)
def _open_store(collection_name: str, persist_dir: str, signature: str) -> Chroma:
    embeddings = get_embeddings()  # built outside the try so real config errors are not masked
    try:
        store = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=persist_dir,
            create_collection_if_not_exists=False,
        )
        count = store._collection.count()
    except Exception as exc:
        raise RetrievalSetupError(
            f"Chroma collection '{collection_name}' not found in {persist_dir}. "
            "Build it first with:  python -m src.ingest"
        ) from exc

    if count == 0:
        raise RetrievalSetupError(
            f"Chroma collection '{collection_name}' is empty. Rebuild it with:  python -m src.ingest"
        )
    built_with = (store._collection.metadata or {}).get("embedding_signature")
    if built_with and built_with != signature:
        raise RetrievalSetupError(
            f"Collection '{collection_name}' was built with embeddings '{built_with}' but the current "
            f"setting is '{signature}'. Rebuild the DB with:  python -m src.ingest"
        )
    return store


def get_vectorstore(collection_name: str = SIMPLE_COLLECTION) -> Chroma:
    return _open_store(collection_name, chroma_dir(), embedding_signature())


def get_dense_retriever(collection_name: str = SIMPLE_COLLECTION, k: int = 4):
    return get_vectorstore(collection_name).as_retriever(search_kwargs={"k": k})
