"""First-run bootstrap: build the vector store if it is empty.

On a fresh cloud deploy the persisted `chroma_store/` is not present (it is
git-ignored), so the app ingests the committed data files once on startup.
Locally, if the store already has vectors, this is a no-op — the app starts
instantly without re-ingesting (NFR-05).
"""

from __future__ import annotations

from .config import COLLECTION_FAQ, COLLECTION_GUIDES, COLLECTION_TICKETS
from .vectorstore import collection_count


def ensure_ingested() -> None:
    """Ingest all sources once if any collection is empty."""
    collections = (COLLECTION_FAQ, COLLECTION_TICKETS, COLLECTION_GUIDES)
    if all(collection_count(name) > 0 for name in collections):
        return  # already built — nothing to do

    # Imported lazily so a warm start never pays the import cost.
    from .ingest_all import ingest_all

    ingest_all()
