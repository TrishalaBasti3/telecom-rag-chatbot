"""Ingest the telecom PDF guide into the `guides` collection (FR-16).

The PDF is loaded, then split into 600-character chunks with 100-character
overlap before embedding. Re-running is idempotent (FR-17).

Run:  python -m telecom_chatbot.ingest_guides
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from .config import CHUNK_OVERLAP, CHUNK_SIZE, COLLECTION_GUIDES, GUIDE_PDF
from .vectorstore import reset_collection


def _load_pdf_pages() -> list[Document]:
    """Read the PDF with pypdf, returning one Document per page.

    Mirrors the behaviour previously provided by langchain_community's
    PyPDFLoader (one page = one Document, tagged with a 0-based page index)
    without pulling in the sunset langchain-community package.
    """
    reader = PdfReader(str(GUIDE_PDF))
    pages: list[Document] = []
    for page_number, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if not text.strip():
            continue
        pages.append(
            Document(
                page_content=text,
                metadata={"source": str(GUIDE_PDF), "page": page_number},
            )
        )
    return pages


def load_guide_documents() -> list[Document]:
    """Load and chunk the PDF guide."""
    pages = _load_pdf_pages()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages)

    # Tag every chunk with the source label used in prompt context (FR-08).
    for chunk in chunks:
        chunk.metadata["source"] = COLLECTION_GUIDES
    return chunks


def ingest() -> int:
    """Load guide chunks into a fresh collection. Returns the count."""
    documents = load_guide_documents()
    if not documents:
        print(f"No content extracted from {GUIDE_PDF}")
        return 0
    collection = reset_collection(COLLECTION_GUIDES)
    collection.add_documents(documents)
    print(f"Ingested {len(documents)} guide chunks into '{COLLECTION_GUIDES}'.")
    return len(documents)


if __name__ == "__main__":
    ingest()
