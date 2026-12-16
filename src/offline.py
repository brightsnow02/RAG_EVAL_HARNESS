"""Tiny dependency-free stand-ins used for offline smoke tests / CI.

They are NOT meant for real evaluation - they let the whole pipeline
(ingest -> retrieve -> agent) run with no network, no API key and no model
downloads, which is exactly what the unit tests and CI need.
"""
import re
import zlib
from typing import List, Sequence, Tuple

import numpy as np
from langchain_core.embeddings import Embeddings

_TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> List[str]:
    return _TOKEN.findall(text.lower())


class HashingEmbeddings(Embeddings):
    """Deterministic bag-of-words embeddings (feature hashing, L2-normalised)."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _embed(self, text: str) -> List[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in tokenize(text):
            h = zlib.crc32(tok.encode("utf-8"))
            sign = 1.0 if (h >> 31) & 1 else -1.0
            vec[h % self.dim] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


class LexicalScorer:
    """Cross-encoder look-alike: scores a (query, passage) pair by word overlap."""

    def predict(self, pairs: Sequence[Tuple[str, str]]) -> List[float]:
        scores = []
        for query, passage in pairs:
            q, p = set(tokenize(query)), set(tokenize(passage))
            scores.append(len(q & p) / (len(q) or 1))
        return scores
