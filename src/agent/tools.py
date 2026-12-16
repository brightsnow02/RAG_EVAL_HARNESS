"""Retrieval tools the agent can call.

Each tool returns (text_for_the_LLM, raw_documents). The raw documents travel
as the ToolMessage *artifact*, which is how the evaluator gets clean per-chunk
``retrieved_contexts`` for Ragas.
"""
import os
from typing import List, Tuple

from langchain_core.documents import Document
from langchain_core.tools import tool

from src.config import SEMANTIC_COLLECTION, SIMPLE_COLLECTION
from src.retriever.dense import get_dense_retriever
from src.retriever.hybrid_rerank import get_hybrid_rerank_retriever


def _format(docs: List[Document]) -> str:
    if not docs:
        return "No relevant documents found."
    parts = []
    for i, doc in enumerate(docs, start=1):
        source = os.path.basename(str(doc.metadata.get("source", "unknown")))
        parts.append(f"[{i}] (source: {source})\n{doc.page_content}")
    return "\n\n".join(parts)


@tool(response_format="content_and_artifact")
def search_simple_vector_db(query: str) -> Tuple[str, List[Document]]:
    """Search the knowledge base using simple fixed-size chunks and dense vector search. Best for general, conceptual questions."""
    docs = get_dense_retriever(collection_name=SIMPLE_COLLECTION, k=4).invoke(query)
    return _format(docs), docs


@tool(response_format="content_and_artifact")
def search_hybrid_rerank_db(query: str) -> Tuple[str, List[Document]]:
    """Search the knowledge base using semantic chunks, BM25 + vector hybrid search and cross-encoder reranking. Best for exact terms, numbers, names and detailed policy rules."""
    docs = get_hybrid_rerank_retriever(collection_name=SEMANTIC_COLLECTION, top_n=3).invoke(query)
    return _format(docs), docs


ALL_TOOLS = [search_simple_vector_db, search_hybrid_rerank_db]
STRATEGY_TOOLS = {
    "agent": ALL_TOOLS,  # the LLM decides which retriever to call
    "dense": [search_simple_vector_db],
    "hybrid": [search_hybrid_rerank_db],
}
