"""Strategy 1: fixed-size recursive chunking."""
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import env


def simple_chunks(docs: List[Document], chunk_size: int = None, chunk_overlap: int = None) -> List[Document]:
    chunk_size = chunk_size or int(env("SIMPLE_CHUNK_SIZE", 500))
    chunk_overlap = chunk_overlap if chunk_overlap is not None else int(env("SIMPLE_CHUNK_OVERLAP", 50))
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(docs)
