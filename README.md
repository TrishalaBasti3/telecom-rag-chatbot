# NovaCell Telecom RAG Customer-Care Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that resolves Tier-1 telecom
support queries — connectivity, data, roaming, SIM/eSIM, billing, voice,
device, and account questions — by grounding **every** answer in curated
knowledge (FAQ, resolved tickets, PDF guides). It never answers from the
model's internal knowledge, and escalates to **611 / MyTelecom app** when the
context is insufficient.

Built per [PRD.md](PRD.md).

## Architecture

```
User question
     │
     ▼
Merged Retriever (parallel)           Embeddings: all-MiniLM-L6-v2 (local)
  ├── ChromaDB · faq      top-3       Vector store: ChromaDB → chroma_store/
  ├── ChromaDB · tickets  top-3       LLM: qwen/qwen3-32b via Groq (temp=0)
  └── ChromaDB · guides   top-3       Framework: LangChain (LCEL)
     │  (9 source-labelled docs)      UI: Streamlit + CLI
     ▼
ChatPromptTemplate → Qwen3-32B (Groq) → StrOutputParser → streamed answer
```

## Project layout

| Path | Purpose |
|---|---|
| `telecom_chatbot/config.py` | All paths, model names, and constants |
| `telecom_chatbot/embeddings.py` | Local HuggingFace embedding singleton |
| `telecom_chatbot/vectorstore.py` | Chroma collection helpers (idempotent reset) |
| `telecom_chatbot/ingest_faq.py` | FAQ CSV → `faq` collection |
| `telecom_chatbot/ingest_tickets.py` | SQLite tickets → `tickets` collection |
| `telecom_chatbot/ingest_guides.py` | PDF (600/100 chunks) → `guides` collection |
| `telecom_chatbot/ingest_all.py` | Run all three ingest scripts |
| `telecom_chatbot/retriever.py` | Parallel merge + source labelling |
| `telecom_chatbot/chain.py` | LCEL chain (prompt + Groq LLM + parser) |
| `main.py` | CLI REPL |
| `app.py` | Streamlit web UI |

## Setup

Requires **Python 3.11+**.

```bash
# 1. Install dependencies
uv sync          # or:  pip install -e .

# 2. Configure your Groq API key (free at https://console.groq.com)
cp .env.example .env
#   then edit .env and set GROQ_API_KEY

# 3. Build the vector store (one-time; idempotent re-runs)
python -m telecom_chatbot.ingest_all
```

The embedding model (~90 MB) auto-downloads on first run. The Chroma store
persists to `chroma_store/`, so subsequent starts do **not** re-ingest.

## Run

```bash
# Web UI
streamlit run app.py

# CLI REPL  (type `quit` to exit)
python main.py
```

## Updating knowledge (no redeploy)

Support ops can refresh content and re-run a single ingest script:

```bash
# After editing Data/faq.csv
python -m telecom_chatbot.ingest_faq

# After seeding new rows into Data/tickets.db
python -m telecom_chatbot.ingest_tickets

# After replacing Data/telecom_guide.pdf
python -m telecom_chatbot.ingest_guides
```

## Adding a new knowledge source (NFR-06)

1. Write a new `telecom_chatbot/ingest_<source>.py` that builds `Document`s and
   loads them into a named collection.
2. Add the collection name (and a `SOURCE_LABELS` entry) in `config.py`.
3. Register it in `COLLECTIONS` in `retriever.py`.

## Design notes

- **Grounded only (FR-10/11):** the system prompt forbids outside knowledge and
  mandates a "call 611 / MyTelecom app" fallback when context is thin.
- **Deterministic (FR-12):** LLM temperature is 0.
- **Local embeddings (NFR-02):** no embedding calls leave the machine.
- **No secrets in code (NFR-03):** keys load from `.env`; `.env.example` ships
  without secrets.
- **Restartable (NFR-05):** Chroma persists to disk; the app never re-ingests
  on start.
