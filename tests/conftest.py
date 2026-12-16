import pytest

from src.config import SEMANTIC_COLLECTION, SIMPLE_COLLECTION


def clear_caches():
    from src.models import _build_embeddings
    from src.retriever import dense, hybrid_rerank

    _build_embeddings.cache_clear()
    dense._open_store.cache_clear()
    hybrid_rerank._cached.cache_clear()


@pytest.fixture(scope="session")
def built_db(tmp_path_factory):
    """Ingest the real corpus into a temp Chroma DB using offline hashing embeddings."""
    monkeypatch = pytest.MonkeyPatch()
    db_dir = tmp_path_factory.mktemp("chroma")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("CHROMA_DIR", str(db_dir))
    clear_caches()

    from src import ingest
    from src.chunking.semantic import semantic_chunks
    from src.chunking.simple import simple_chunks
    from src.models import get_embeddings

    docs = ingest.load_documents()
    embeddings = get_embeddings()
    ingest.store_chunks(SIMPLE_COLLECTION, simple_chunks(docs), embeddings)
    ingest.store_chunks(SEMANTIC_COLLECTION, semantic_chunks(docs, embeddings), embeddings)
    yield {"dir": db_dir, "docs": docs}
    monkeypatch.undo()
    clear_caches()
