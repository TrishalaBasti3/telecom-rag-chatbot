"""LCEL chain: retrieve → prompt → LLM → parse (System Architecture §9).

Wires the merged retriever into a ChatPromptTemplate, the Qwen3-32B model on
Groq (temperature 0, FR-12/FR-13), and a StrOutputParser. The system prompt
enforces grounded-only answering (FR-10) and graceful escalation (FR-11).
"""

from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq

from .config import (
    LLM_MODEL,
    LLM_REASONING_FORMAT,
    LLM_TEMPERATURE,
    require_groq_key,
)
from .retriever import build_context_retriever

SYSTEM_PROMPT = """\
You are NovaCell's telecom customer-care assistant. You help subscribers with \
Tier-1 questions about connectivity, data, roaming, SIM/eSIM, billing, voice, \
device, and account topics.

STRICT GROUNDING RULES:
- Answer using ONLY the context provided below. Do NOT use any outside or \
prior knowledge, and never invent prices, policies, steps, or facts.
- If the context does not contain enough information to answer confidently, \
say so plainly and tell the user to call 611 or use the MyTelecom app. Do not \
guess.
- You have no access to live account data (balances, usage, personal billing). \
If asked for personal account details, explain that and direct the user to the \
MyTelecom app or 611.
- Be concise, friendly, and give clear step-by-step guidance when the context \
supports it.

CONTEXT (each item is labelled by source: FAQ, TICKETS, or GUIDES):
{context}
"""

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ]
)


def build_llm() -> ChatGroq:
    """Construct the Groq-hosted Qwen3-32B chat model (FR-12, FR-13)."""
    require_groq_key()
    return ChatGroq(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        reasoning_format=LLM_REASONING_FORMAT,
    )


def build_chain():
    """Assemble the full LCEL chain.

    Input:  {"question": str}  (the question is also routed to the retriever)
    Output: str               (the assistant's answer)
    """
    llm = build_llm()
    context_retriever = build_context_retriever()
    return (
        {
            "context": (lambda x: x["question"]) | context_retriever,
            "question": RunnablePassthrough() | (lambda x: x["question"]),
        }
        | PROMPT
        | llm
        | StrOutputParser()
    )
