"""Central configuration for the Telecom RAG chatbot.

All tunable constants live here so new knowledge sources or model swaps
require changing a single file (see NFR-06, Extensibility).
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env once at import time. NFR-03: no credentials in code.
load_dotenv()

# --- Paths ----------------------------------------------------------------

# Project root = parent of this package directory.
ROOT_DIR = Path(__file__).resolve().parent.parent

# Source data. The repo ships a capitalised "Data" dir; fall back to "data".
DATA_DIR = ROOT_DIR / "Data" if (ROOT_DIR / "Data").exists() else ROOT_DIR / "data"

FAQ_CSV = DATA_DIR / "faq.csv"
TICKETS_DB = DATA_DIR / "tickets.db"
GUIDE_PDF = DATA_DIR / "telecom_guide.pdf"

# Persisted Chroma vector store (NFR-05: restartable, no re-ingest on start).
CHROMA_DIR = ROOT_DIR / "chroma_store"

# --- Collections (FR-06) --------------------------------------------------

COLLECTION_FAQ = "faq"
COLLECTION_TICKETS = "tickets"
COLLECTION_GUIDES = "guides"

# Human-readable source labels injected into prompt context (FR-08).
SOURCE_LABELS = {
    COLLECTION_FAQ: "FAQ",
    COLLECTION_TICKETS: "TICKETS",
    COLLECTION_GUIDES: "GUIDES",
}

# --- Retrieval (FR-07) ----------------------------------------------------

TOP_K = 3  # documents fetched per collection → 9 total

# --- Embeddings (FR-09, NFR-02): local, no external API --------------------

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# --- Chunking (FR-16) -----------------------------------------------------

CHUNK_SIZE = 600
CHUNK_OVERLAP = 100

# --- LLM (FR-12, FR-13) ---------------------------------------------------

# NOTE: Groq retired "qwen/qwen3-32b" (the PRD's original id). "qwen/qwen3.8-27b"
# is the current Qwen reasoning model on Groq and the closest in-family match.
LLM_MODEL = "qwen/qwen3.8-27b"
LLM_TEMPERATURE = 0
LLM_REASONING_FORMAT = "parsed"

# Read at import for convenience; always re-read fresh in require_groq_key()
# so a key injected after import (e.g. Streamlit Cloud secrets) is still seen.
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


def require_groq_key() -> str:
    """Return the Groq API key or raise a clear error if it is missing."""
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Locally: copy .env.example to .env and "
            "add your key. On Streamlit Cloud: add it under Settings > Secrets "
            'as  GROQ_API_KEY = "gsk_...".  Get a key at https://console.groq.com'
        )
    return key
