import os
from typing import Any, Dict, List

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage , HumanMessage

load_dotenv()
from app.config import Settings 

settings = Settings()

def build_answer_chain(model_name: str | None = None):
    """Build a LangChain answer generation chain using Groq."""
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise RuntimeError("GROQ_API_KEY is not set")

    llm = ChatGroq(
        groq_api_key=groq_api_key,
        model_name=model_name or os.getenv("LLM_MODEL", "llama-3.1-8b-instant"),
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                settings.prompt_template_system,
            ),
            (
                "human",
                settings.prompt_template_human,
            ),
        ]
    )

    return prompt | llm | StrOutputParser()


def _format_history_text(
    conversation_history: list[BaseMessage] | None,
) -> str:
    if not conversation_history:
        return "No prior conversation."

    lines = []

    for message in conversation_history:
        if isinstance(message, HumanMessage):
            role = "User"
        else:
            role = "Assistant"

        text = message.content.strip()

        if text:
            lines.append(f"{role}: {text}")

    return "\n".join(lines) if lines else "No prior conversation."

def generate_answer(
    query: str,
    context_chunks: List[Dict[str, Any]],
    conversation_history: list[BaseMessage] | None = None,
) -> str:
    """Generate an answer from retrieved context with a LangChain chain."""
    if not context_chunks:
        return "I could not find any relevant information for that question."

    context_text = "\n\n".join(
        str(chunk.get("text", "")).strip() for chunk in context_chunks if chunk.get("text")
    )

    if not context_text:
        return "I found relevant context, but it was empty."

    history_text = _format_history_text(conversation_history)

    try:
        chain = build_answer_chain()
        answer = chain.invoke(
            {"question": query, "context": context_text, "history": history_text}
        )
        return answer
    except Exception:
        preview = context_text[:700].rstrip()
        suffix = "..." if len(context_text) > 700 else ""
        return f"Based on the retrieved context, the most relevant passage is: {preview}{suffix}"
