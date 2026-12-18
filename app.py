"""Streamlit web UI for the Telecom RAG chatbot (FR-01..FR-05).

- Free-text questions with streamed, grounded answers.
- Clickable sample questions in the sidebar.
- Session-scoped conversation history + a Clear button.

Run:  streamlit run app.py
"""

from __future__ import annotations

import os

import streamlit as st

# Build the vector store fresh in memory on this host. Streamlit Cloud reuses
# disk across hot-reloads/deploys, where a persisted Chroma store can keep stale
# collection ids alive. In-memory rebuilds cleanly each start (data is tiny).
# Set BEFORE importing the package so the first client is created in this mode.
os.environ.setdefault("TELECOM_CHROMA_INMEMORY", "1")

# Bridge Streamlit Cloud secrets into the environment BEFORE importing the
# telecom_chatbot package, so config.py sees GROQ_API_KEY. Wrapped in try/except
# because st.secrets raises if no secrets file exists (e.g. pure local runs).
try:
    if "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = str(st.secrets["GROQ_API_KEY"])
except Exception:
    pass

from telecom_chatbot.bootstrap import ensure_ingested  # noqa: E402
from telecom_chatbot.chain import build_chain  # noqa: E402
from telecom_chatbot.sample_questions import SAMPLE_QUESTIONS  # noqa: E402

st.set_page_config(page_title="NovaCell Care Assistant", page_icon="📶")


@st.cache_resource(show_spinner="Preparing the knowledge base and model…")
def _get_chain():
    """Build the chain once per server process (NFR-05).

    On a fresh deploy this also builds the vector store from the committed
    data files; on a warm start it is a no-op.
    """
    ensure_ingested()
    return build_chain()


def _init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []  # list[dict(role, content)]
    if "pending" not in st.session_state:
        st.session_state.pending = None  # question queued from sidebar click


def _render_sidebar() -> None:
    with st.sidebar:
        st.header("📶 NovaCell Care")
        st.caption(
            "Answers are grounded only in NovaCell's FAQ, resolved tickets, "
            "and official guides."
        )

        st.subheader("Sample questions")
        for i, q in enumerate(SAMPLE_QUESTIONS):
            # FR-02: clicking a sample sends it instantly.
            if st.button(q, key=f"sample_{i}", use_container_width=True):
                st.session_state.pending = q

        st.divider()
        # FR-04: clear conversation resets the session.
        if st.button("🗑️ Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pending = None
            st.rerun()


def _answer(question: str) -> None:
    """Append the question, stream the grounded answer, and store it (FR-03/05)."""
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    chain = _get_chain()
    with st.chat_message("assistant"):
        try:
            # FR-05: token-by-token streaming.
            answer = st.write_stream(chain.stream({"question": question}))
        except Exception as exc:  # surface config/API errors plainly
            answer = (
                "⚠️ I couldn't reach the answer service. Please try again, or "
                "call 611 / use the MyTelecom app.\n\n"
                f"_Details: {exc}_"
            )
            st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})


def main() -> None:
    _init_state()
    _render_sidebar()

    st.title("NovaCell Telecom Care Assistant")

    # Replay history (FR-03).
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # A sidebar click queues a question; handle it before the input box.
    if st.session_state.pending:
        question = st.session_state.pending
        st.session_state.pending = None
        _answer(question)

    # FR-01: free-text input.
    if prompt := st.chat_input("Ask about data, billing, SIM, roaming…"):
        _answer(prompt)


if __name__ == "__main__":
    main()
