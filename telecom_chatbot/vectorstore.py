"""Chroma vector-store helpers.

All collections share ONE persistent ChromaDB client. This is important on a
long-running server: separate clients (or separate langchain Chroma instances
each making their own client) can hold out-of-sync views, so after a collection
is deleted and recreated during ingestion, another client's handle goes stale
and queries fail with "Collection [uuid] does not exist". A single shared client
keeps every view consistent.
"""

from __future__ import annotations

from functools import lru_cache

import chromadb
from chromadb.config import Settings
from langchain_chroma import Chroma

from .config import CHROMA_DIR
from .embeddings import get_embeddings


@lru_cache(maxsize=1)
def get_client() -> "chromadb.ClientAPI":
    """Return a process-wide singleton persistent ChromaDB client."""
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False),
    )


def get_collection(name: str) -> Chroma:
    """Return a persisted Chroma collection by name, over the shared client.

    Used both for ingestion (add documents) and retrieval (similarity search).
    """
    return Chroma(
        client=get_client(),
        collection_name=name,
        embedding_function=get_embeddings(),
    )


def reset_collection(name: str) -> Chroma:
    """Drop and recreate a collection so re-ingestion is idempotent (FR-17).

    Without this, re-running an ingest script would append duplicate vectors.
    """
    try:
        get_client().delete_collection(name)
    except Exception:
        # Collection may not exist yet on a first run — that's fine.
        pass
    return get_collection(name)


def collection_count(name: str) -> int:
    """Return how many vectors a collection holds (0 if missing/empty).

    Reads through the shared client so the count is reliable — a flaky count
    would make the first-run bootstrap re-ingest (and churn collection ids)
    on every request.
    """
    try:
        return get_client().get_or_create_collection(name).count()
    except Exception:
        return 0
