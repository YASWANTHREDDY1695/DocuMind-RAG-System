import math
import os
import re
from collections import Counter
from typing import List

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

import config

_embeddings = None


def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL_NAME)
    return _embeddings


def get_vector_store() -> Chroma:
    """
    Loads and returns the persisted Chroma vector store.
    Raises FileNotFoundError if the database directory does not exist or is empty.
    """
    if not os.path.exists(config.CHROMA_DB_PATH) or not os.listdir(config.CHROMA_DB_PATH):
        raise FileNotFoundError(
            f"Chroma DB directory at '{config.CHROMA_DB_PATH}' is empty or does not exist. "
            "Please run ingestion first."
        )
    return Chroma(persist_directory=config.CHROMA_DB_PATH, embedding_function=get_embeddings())


def _tokens(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


def keyword_rank(query: str, texts: List[str], limit: int) -> List[int]:
    """Ranks texts with BM25, which finds exact names and numbers that embeddings blur."""
    docs = [Counter(_tokens(t)) for t in texts]
    lengths = [sum(d.values()) for d in docs]
    average = (sum(lengths) / len(lengths)) if lengths else 0
    scores = [0.0] * len(docs)
    for term in set(_tokens(query)):
        containing = sum(1 for d in docs if term in d)
        if not containing:
            continue
        weight = math.log(1 + (len(docs) - containing + 0.5) / (containing + 0.5))
        for i, d in enumerate(docs):
            if term in d:
                tf = d[term]
                scores[i] += weight * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * lengths[i] / average))
    order = sorted(range(len(docs)), key=lambda i: -scores[i])
    return [i for i in order if scores[i] > 0][:limit]


def _chunk_key(doc: Document) -> str:
    return doc.metadata.get("chunk_id") or doc.page_content


_EVERY_DOCUMENT = re.compile(r"\b(all|both|each|every|compare|these)\b.{0,40}\b(documents?|docs?|files?|pdfs?|papers?)\b", re.I)


class HybridRetriever(BaseRetriever):
    """
    Combines meaning (embeddings) and exact wording (BM25) with reciprocal rank fusion.
    Questions about every document also get the best passage from each one.
    """
    k: int = config.TOP_K
    pool: int = 20

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun = None
    ) -> List[Document]:
        store = get_vector_store()
        stored = store.get(include=["documents", "metadatas"])
        everything = [Document(page_content=t, metadata=m or {}) for t, m in zip(stored["documents"], stored["metadatas"])]
        if not everything:
            raise FileNotFoundError("No documents are indexed yet.")

        by_meaning = store.similarity_search(query, k=min(self.pool, len(everything)))
        by_keyword = [everything[i] for i in keyword_rank(query, [d.page_content for d in everything], self.pool)]

        scores, found = Counter(), {}
        for ranking in (by_meaning, by_keyword):
            for rank, doc in enumerate(ranking):
                scores[_chunk_key(doc)] += 1 / (60 + rank)
                found.setdefault(_chunk_key(doc), doc)
        chosen = [found[key] for key, _ in scores.most_common(self.k)]

        if _EVERY_DOCUMENT.search(query):
            covered = {d.metadata.get("source") for d in chosen}
            for name in sorted({d.metadata.get("source") for d in everything} - covered - {None}):
                chosen += store.similarity_search(query, k=1, filter={"source": name})

        # People count pages from 1. The model is shown this number, so it never has to do the sum.
        for doc in chosen:
            doc.metadata.setdefault("source", "Unknown")
            doc.metadata["page_number"] = int(doc.metadata.get("page", 0)) + 1
        return chosen


def get_retriever(k: int = config.TOP_K) -> HybridRetriever:
    return HybridRetriever(k=k)


def list_ingested_documents() -> list:
    """
    Queries Chroma DB and returns a list of unique source filenames indexed.
    """
    try:
        metadatas = get_vector_store().get(include=["metadatas"]).get("metadatas", [])
    except FileNotFoundError:
        return []
    return sorted({m["source"] for m in metadatas if m and "source" in m})


def get_vector_stats() -> dict:
    """
    Returns system operational statistics, chunk counts, and model limits.
    """
    try:
        metadatas = get_vector_store().get(include=["metadatas"]).get("metadatas", [])
    except FileNotFoundError:
        metadatas = []
    return {
        "document_count": len({m["source"] for m in metadatas if m and "source" in m}),
        "total_chunks": len(metadatas),
        "embedding_model": config.EMBEDDING_MODEL_NAME,
        "llm_model": config.LLM_MODEL_NAME,
        "max_file_size_mb": config.MAX_UPLOAD_MB,
        "chunk_size": config.CHUNK_SIZE,
        "chunk_overlap": config.CHUNK_OVERLAP,
        "top_k": config.TOP_K,
        "max_query_length": config.MAX_QUERY_LENGTH,
    }
