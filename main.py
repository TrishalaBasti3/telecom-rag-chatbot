"""CLI REPL for the Telecom RAG chatbot (FR-18, FR-19).

An interactive terminal interface for non-browser use. Responses stream
token-by-token. Type `quit` (or `exit`) to leave the session.

Run:  python main.py
"""

from __future__ import annotations

from telecom_chatbot.chain import build_chain
from telecom_chatbot.sample_questions import SAMPLE_QUESTIONS

BANNER = """\
================================================================
  NovaCell Telecom Care Assistant  (CLI)
  Grounded answers from FAQ, resolved tickets, and guides.
  Type your question, or `quit` to exit.
================================================================
"""


def main() -> None:
    print(BANNER)
    print("Try one of these:")
    for q in SAMPLE_QUESTIONS[:4]:
        print(f"  • {q}")
    print()

    chain = build_chain()

    while True:
        try:
            question = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in {"quit", "exit"}:
            print("Goodbye!")
            break

        print("Bot > ", end="", flush=True)
        for token in chain.stream({"question": question}):
            print(token, end="", flush=True)
        print("\n")


if __name__ == "__main__":
    main()
