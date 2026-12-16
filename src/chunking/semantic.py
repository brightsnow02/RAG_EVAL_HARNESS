"""Strategy 2: meaning-based chunking (breakpoints where sentence embeddings diverge)."""
import warnings
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tqdm import tqdm

from src.config import env

warnings.filterwarnings("ignore", category=DeprecationWarning)


def semantic_chunks(
    docs: List[Document],
    embeddings,
    percentile: float = None,
    min_chunk_size: int = None,
    max_chunk_chars: int = None,
) -> List[Document]:
    from langchain_experimental.text_splitter import SemanticChunker

    percentile = percentile if percentile is not None else float(env("SEMANTIC_PERCENTILE", 90))
    min_chunk_size = min_chunk_size if min_chunk_size is not None else int(env("SEMANTIC_MIN_CHUNK", 100))
    max_chunk_chars = max_chunk_chars or int(env("SEMANTIC_MAX_CHARS", 1500))

    splitter = SemanticChunker(
        embeddings,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=percentile,
        min_chunk_size=min_chunk_size,
    )
    # Markdown tables have no sentence punctuation, so one "sentence" can be huge.
    # Cap chunk size so nothing is silently truncated by the embedding model.
    safety_net = RecursiveCharacterTextSplitter(chunk_size=max_chunk_chars, chunk_overlap=100)

    chunks: List[Document] = []
    for doc in tqdm(docs, desc="semantic chunking", unit="doc"):
        for piece in splitter.split_documents([doc]):
            if len(piece.page_content) > max_chunk_chars:
                chunks.extend(safety_net.split_documents([piece]))
            else:
                chunks.append(piece)
    return chunks
