"""Run all three ingest scripts in one shot.

Convenience entry point for first-time setup. Each underlying script is
idempotent, so this is safe to re-run after updating any data source.

Run:  python -m telecom_chatbot.ingest_all
"""

from __future__ import annotations

from . import ingest_faq, ingest_guides, ingest_tickets


def ingest_all() -> None:
    print("Ingesting all knowledge sources into chroma_store/ ...\n")
    faq = ingest_faq.ingest()
    tickets = ingest_tickets.ingest()
    guides = ingest_guides.ingest()
    print(
        f"\nDone. {faq} FAQ entries, {tickets} tickets, "
        f"{guides} guide chunks indexed."
    )


if __name__ == "__main__":
    ingest_all()
