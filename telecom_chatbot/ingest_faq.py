"""Ingest FAQ entries into the `faq` Chroma collection (FR-14).

Each CSV row (question, answer pair) becomes exactly one vector document.
Re-running is idempotent: the collection is reset before loading (FR-17).

Run:  python -m telecom_chatbot.ingest_faq
"""

from __future__ import annotations

import csv

from langchain_core.documents import Document

from .config import COLLECTION_FAQ, FAQ_CSV
from .vectorstore import reset_collection


def load_faq_documents() -> list[Document]:
    """Read faq.csv and build one Document per row."""
    documents: list[Document] = []
    with open(FAQ_CSV, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            question = (row.get("question") or "").strip()
            answer = (row.get("answer") or "").strip()
            if not question and not answer:
                continue
            # Embed question + answer together so retrieval matches either.
            content = f"Q: {question}\nA: {answer}"
            documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": COLLECTION_FAQ,
                        "faq_id": row.get("id", ""),
                        "category": (row.get("category") or "").strip(),
                        "question": question,
                    },
                )
            )
    return documents


def ingest() -> int:
    """Load FAQ documents into a fresh collection. Returns the count."""
    documents = load_faq_documents()
    if not documents:
        print(f"No FAQ rows found in {FAQ_CSV}")
        return 0
    collection = reset_collection(COLLECTION_FAQ)
    collection.add_documents(documents)
    print(f"Ingested {len(documents)} FAQ entries into '{COLLECTION_FAQ}'.")
    return len(documents)


if __name__ == "__main__":
    ingest()
