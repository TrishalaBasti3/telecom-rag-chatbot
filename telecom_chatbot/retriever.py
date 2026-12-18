"""Merged retriever across the three knowledge collections (FR-06, FR-07, FR-08).

Fetches the top-3 documents from each of `faq`, `tickets`, and `guides` in
parallel (9 documents total), then formats them into a single, source-labelled
context block for prompt injection.

To register a new knowledge source (NFR-06), write a new ingest_*.py and add
its collection name to COLLECTIONS below.
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda, RunnableParallel

from .config import (
    COLLECTION_FAQ,
    COLLECTION_GUIDES,
    COLLECTION_TICKETS,
    SOURCE_LABELS,
    TOP_K,
)
from .vectorstore import get_collection

# Collections queried in parallel. Add new sources here (NFR-06).
COLLECTIONS = [COLLECTION_FAQ, COLLECTION_TICKETS, COLLECTION_GUIDES]


def _build_parallel_retriever() -> RunnableParallel:
    """Build a RunnableParallel that fans a query out to all collections."""
    branches = {}
    for name in COLLECTIONS:
        retriever = get_collection(name).as_retriever(
            search_kwargs={"k": TOP_K}
        )
        branches[name] = retriever
    return RunnableParallel(branches)


def _format_documents(results: dict[str, list[Document]]) -> str:
    """Flatten per-collection results into one source-labelled context string.

    Each document is prefixed with its source label (FAQ / TICKETS / GUIDES)
    so the LLM — and a reader auditing the answer — can trace provenance.
    """
    blocks: list[str] = []
    for name, docs in results.items():
        label = SOURCE_LABELS.get(name, name.upper())
        for doc in docs:
            blocks.append(f"[{label}] {doc.page_content.strip()}")
    if not blocks:
        return "(no relevant context found)"
    return "\n\n".join(blocks)


def get_context(question: str) -> str:
    """Retrieve and format context for a question. Used by the CLI and chain."""
    parallel = _build_parallel_retriever()
    results = parallel.invoke(question)
    return _format_documents(results)


def build_context_retriever():
    """Build a Runnable mapping a question → formatted context string.

    Built lazily (not at import) so it binds to the collections as they exist
    *after* any first-run ingestion. Binding at import time would capture
    collection handles that ingestion later deletes and recreates, causing
    "Collection does not exist" errors on a fresh deploy.
    """
    return _build_parallel_retriever() | RunnableLambda(_format_documents)
