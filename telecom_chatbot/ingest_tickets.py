"""Ingest resolved support tickets into the `tickets` collection (FR-15).

Each resolved ticket from the SQLite `tickets` table becomes one vector
document. The description + resolution carry the reusable knowledge.
Re-running is idempotent (FR-17).

Run:  python -m telecom_chatbot.ingest_tickets
"""

from __future__ import annotations

import sqlite3

from langchain_core.documents import Document

from .config import COLLECTION_TICKETS, TICKETS_DB
from .vectorstore import reset_collection


def load_ticket_documents() -> list[Document]:
    """Read resolved tickets from tickets.db and build one Document each."""
    documents: list[Document] = []
    conn = sqlite3.connect(TICKETS_DB)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT ticket_id, category, issue_type, description, resolution, status
            FROM tickets
            WHERE status = 'resolved'
            """
        ).fetchall()
    finally:
        conn.close()

    for row in rows:
        content = (
            f"Issue: {row['issue_type']}\n"
            f"Description: {row['description']}\n"
            f"Resolution: {row['resolution']}"
        )
        documents.append(
            Document(
                page_content=content,
                metadata={
                    "source": COLLECTION_TICKETS,
                    "ticket_id": row["ticket_id"],
                    "category": row["category"],
                    "issue_type": row["issue_type"],
                },
            )
        )
    return documents


def ingest() -> int:
    """Load resolved tickets into a fresh collection. Returns the count."""
    documents = load_ticket_documents()
    if not documents:
        print(f"No resolved tickets found in {TICKETS_DB}")
        return 0
    collection = reset_collection(COLLECTION_TICKETS)
    collection.add_documents(documents)
    print(f"Ingested {len(documents)} tickets into '{COLLECTION_TICKETS}'.")
    return len(documents)


if __name__ == "__main__":
    ingest()
