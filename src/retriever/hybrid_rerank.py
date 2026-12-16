"""Hybrid retrieval: BM25 + dense vectors, fused with Reciprocal Rank Fusion,
then re-ranked by a cross-encoder.

Implemented directly on ``langchain_core.BaseRetriever`` (instead of
EnsembleRetriever / ContextualCompressionRetriever, which moved packages in
LangChain 1.0), and the BM25 index is built once and cached.
"""
from functools import lru_cache
from typing import Any, Dict, List, Optional

import numpy as np
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict
from rank_bm25 import BM25Okapi

from src.config import SEMANTIC_COLLECTION, chroma_dir, env
from src.models import embedding_signature
from src.offline import tokenize
from src.retriever.dense import RetrievalSetupError, get_vectorstore


class CrossEncoderScorer:
    """Lazy wrapper around sentence-transformers' CrossEncoder (local, free)."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def predict(self, pairs):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RetrievalSetupError(
                    "Reranking needs sentence-transformers: pip install sentence-transformers"
                ) from exc
            self._model = CrossEncoder(self.model_name, max_length=512)
        return self._model.predict(list(pairs))


@lru_cache(maxsize=2)
def _default_scorer(model_name: str) -> CrossEncoderScorer:
    return CrossEncoderScorer(model_name)


def _doc_key(doc: Document):
    return (doc.metadata.get("source"), doc.page_content)


class HybridRerankRetriever(BaseRetriever):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    vectorstore: Any
    bm25: Any
    bm25_docs: List[Document]
    scorer: Any
    top_n: int = 3
    candidates: int = 10
    rrf_k: int = 60
    bm25_weight: float = 0.5
    dense_weight: float = 0.5

    def _bm25_search(self, query: str) -> List[Document]:
        scores = self.bm25.get_scores(tokenize(query))
        best = np.argsort(scores)[::-1][: self.candidates]
        return [self.bm25_docs[i] for i in best if scores[i] > 0]

    def _get_relevant_documents(
        self, query: str, *, run_manager: Optional[CallbackManagerForRetrieverRun] = None
    ) -> List[Document]:
        dense_hits = self.vectorstore.similarity_search(query, k=self.candidates)
        bm25_hits = self._bm25_search(query)

        fused: Dict[Any, float] = {}
        by_key: Dict[Any, Document] = {}
        for weight, hits in ((self.dense_weight, dense_hits), (self.bm25_weight, bm25_hits)):
            for rank, doc in enumerate(hits, start=1):
                key = _doc_key(doc)
                by_key[key] = doc
                fused[key] = fused.get(key, 0.0) + weight / (self.rrf_k + rank)
        if not fused:
            return []

        pool = [by_key[k] for k in sorted(fused, key=fused.get, reverse=True)[: self.candidates]]
        scores = self.scorer.predict([(query, d.page_content) for d in pool])
        ranked = sorted(zip(pool, scores), key=lambda pair: float(pair[1]), reverse=True)[: self.top_n]
        return [
            Document(page_content=d.page_content, metadata={**d.metadata, "rerank_score": float(s)})
            for d, s in ranked
        ]


def _build(collection_name: str, top_n: int, candidates: int, scorer) -> HybridRerankRetriever:
    store = get_vectorstore(collection_name)
    data = store.get(include=["documents", "metadatas"])
    texts = data["documents"] or []
    if not texts:
        raise RetrievalSetupError(
            f"Collection '{collection_name}' is empty. Rebuild it with:  python -m src.ingest"
        )
    docs = [Document(page_content=t, metadata=m or {}) for t, m in zip(texts, data["metadatas"])]
    bm25 = BM25Okapi([tokenize(t) for t in texts])
    return HybridRerankRetriever(
        vectorstore=store, bm25=bm25, bm25_docs=docs, scorer=scorer, top_n=top_n, candidates=candidates
    )


@lru_cache(maxsize=4)
def _cached(collection_name: str, top_n: int, candidates: int, persist_dir: str, signature: str, reranker: str):
    return _build(collection_name, top_n, candidates, _default_scorer(reranker))


def get_hybrid_rerank_retriever(
    collection_name: str = SEMANTIC_COLLECTION, top_n: int = 3, candidates: int = 10, scorer=None
) -> HybridRerankRetriever:
    if scorer is not None:  # injected scorer (tests) -> no caching
        return _build(collection_name, top_n, candidates, scorer)
    reranker = str(env("RERANKER_MODEL", "BAAI/bge-reranker-base"))
    return _cached(collection_name, top_n, candidates, chroma_dir(), embedding_signature(), reranker)
