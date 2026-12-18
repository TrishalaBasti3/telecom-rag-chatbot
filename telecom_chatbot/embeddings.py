"""Local embedding model (FR-09, NFR-02).

Uses sentence-transformers/all-MiniLM-L6-v2 via HuggingFace. The model is
auto-downloaded on first use (~90 MB) and then cached locally. No embedding
calls are made to external APIs.
"""

from __future__ import annotations

from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

from .config import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Return a process-wide singleton of the local embedding model.

    Caching avoids reloading the ~90 MB model for every ingest script and
    for each Streamlit rerun.
    """
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )
