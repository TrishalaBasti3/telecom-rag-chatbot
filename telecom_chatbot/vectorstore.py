"""Chroma vector-store helpers.

A thin wrapper around langchain_chroma.Chroma so ingest scripts and the
retriever share one persistence path and one embedding model.
"""

from __future__ import annotations

from langchain_chroma import Chroma

from .config import CHROMA_DIR
from .embeddings import get_embeddings


def get_collection(name: str) -> Chroma:
    """Return a persisted Chroma collection by name.

    The collection is created on disk under CHROMA_DIR if it does not yet
    exist. The same call is used both for ingestion (add documents) and for
    retrieval (similarity search).
    """
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=name,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DIR),
    )


def reset_collection(name: str) -> Chroma:
    """Drop and recreate a collection so re-ingestion is idempotent (FR-17).

    Without this, re-running an ingest script would append duplicate vectors.
    """
    collection = get_collection(name)
    try:
        collection.delete_collection()
    except Exception:
        # Collection may not exist yet on a first run — that's fine.
        pass
    return get_collection(name)


def collection_count(name: str) -> int:
    """Return how many vectors a collection holds (0 if missing/empty)."""
    try:
        return get_collection(name)._collection.count()
    except Exception:
        return 0
