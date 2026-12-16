"""Build the two Chroma collections (simple + semantic chunking).

Usage (from the project root):
    python -m src.ingest                 # build both
    python -m src.ingest --only simple   # or: --only semantic

Re-running REPLACES the collections (the old version appended duplicates).
"""
import argparse
import time
import warnings
from typing import List

warnings.filterwarnings("ignore", category=DeprecationWarning)

import chromadb
from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.documents import Document

from src.chunking.semantic import semantic_chunks
from src.chunking.simple import simple_chunks
from src.config import SEMANTIC_COLLECTION, SIMPLE_COLLECTION, ConfigError, chroma_dir, raw_data_dir
from src.models import embedding_signature, get_embeddings


def load_documents() -> List[Document]:
    raw = raw_data_dir()
    if not raw.exists():
        raise ConfigError(f"{raw} does not exist. Run: python download_data.py")
    loader = DirectoryLoader(
        str(raw), glob="**/*.md", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"}
    )
    docs = [d for d in loader.load() if d.page_content.strip()]
    if not docs:
        raise ConfigError(f"No non-empty .md files found in {raw}. Run: python download_data.py")
    return docs


def _add_with_retry(store: Chroma, batch: List[Document], ids: List[str], attempts: int = 4):
    for attempt in range(1, attempts + 1):
        try:
            store.add_documents(batch, ids=ids)
            return
        except Exception as exc:  # quota / transient network errors (mainly with API embeddings)
            if attempt == attempts:
                raise
            wait = 20 * attempt
            print(f"   embedding call failed ({type(exc).__name__}); retrying in {wait}s...")
            time.sleep(wait)


def store_chunks(collection: str, chunks: List[Document], embeddings, batch_size: int = 128) -> int:
    """(Re)create `collection` and fill it with `chunks`."""
    client = chromadb.PersistentClient(path=chroma_dir())
    try:
        client.delete_collection(collection)
    except Exception:
        pass  # did not exist yet
    store = Chroma(
        client=client,
        collection_name=collection,
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine", "embedding_signature": embedding_signature()},
    )
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        ids = [f"{collection}-{start + i}" for i in range(len(batch))]
        _add_with_retry(store, batch, ids)
        print(f"   stored {min(start + batch_size, len(chunks))}/{len(chunks)}")
    return len(chunks)


def main():
    parser = argparse.ArgumentParser(description="Ingest ./data/raw into ChromaDB")
    parser.add_argument("--only", choices=["simple", "semantic"], help="build just one collection")
    args = parser.parse_args()

    print("1. Loading raw Markdown documents...")
    docs = load_documents()
    print(f"   Loaded {len(docs)} documents.")

    embeddings = get_embeddings()
    print(f"   Embeddings: {embedding_signature()}")

    if args.only in (None, "simple"):
        print("2. Simple chunking (fixed size)...")
        chunks = simple_chunks(docs)
        print(f"   Created {len(chunks)} simple chunks. Storing in ChromaDB...")
        store_chunks(SIMPLE_COLLECTION, chunks, embeddings)

    if args.only in (None, "semantic"):
        print("3. Semantic chunking (meaning-based)...")
        chunks = semantic_chunks(docs, embeddings)
        print(f"   Created {len(chunks)} semantic chunks. Storing in ChromaDB...")
        store_chunks(SEMANTIC_COLLECTION, chunks, embeddings)

    print(f"Success! Vector DB is ready in {chroma_dir()}")


if __name__ == "__main__":
    main()
