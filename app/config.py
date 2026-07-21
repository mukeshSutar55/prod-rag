"""Application configuration for the RAG chatbot."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    """Application settings loaded from environment variables."""
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "nvidia/nemotron-3-embed-1b:free"
    )
    llm_model: str = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
    groq_api_key: str = os.getenv("GROQ_API_KEY")
    prompt_template_system: str = os.getenv(
    "RAG_PROMPT_TEMPLATE",
                "You are an expert assistant. Answer the user's question using only the provided context and the prior conversation history. Do not add information that is not supported by the context. If the question cannot be answered from the context, say so clearly.",
    )
    prompt_template_human: str = os.getenv(
        "RAG_PROMPT_TEMPLATE_HUMAN",
        "Conversation history:\n{history}\n\nRetrieved context:\n{context}\n\nAnswer the question in a clean, concise format. Use bullets, numbered steps, or short paragraphs when helpful. If the user request implies a chart, diagram, or plot and it can be derived from the context, describe the visualization with axes, labels, and data points. Focus on accuracy, clarity, and only the retrieved context. Question: {question}",
    )
    route_question_prompt: str = os.getenv(
    "ROUTE_QUESTION_PROMPT",
    "Classify the user's message as exactly one word:\n"
    "'vectorstore' if answering it requires looking up information from "
    "the user's uploaded document.\n"
    "'web_search' if it needs current events, external facts, or general "
    "knowledge that a personal document wouldn't contain (e.g. 'who won "
    "the game last night', 'what's the latest version of X', 'search the "
    "web for...').\n"
    "'direct' if it's a greeting, chit-chat, or something answerable with "
    "no lookup at all.\n"
    "Respond with only that one word.",
)

    grade_document_prompt: str = os.getenv(
    "GRADE_DOCUMENT_PROMPT",
    "You grade whether a passage is relevant to a question. Respond with only 'yes' or 'no'.",
)

    transform_query_prompt: str = os.getenv(
    "TRANSFORM_QUERY_PROMPT",
    "Rewrite the user's question to be more effective for vector search "
    "retrieval against a document index. Return only the rewritten question.",
)

    grade_generation_prompt: str = os.getenv(
    "GRADE_GENERATION_PROMPT",
    "Check whether an answer is grounded in the given context (not "
    "hallucinated) and actually addresses the question. Respond with "
    "exactly one of: 'supported', 'not_supported', 'not_useful'.",
)

    direct_answer_prompt: str = os.getenv(
    "DIRECT_ANSWER_PROMPT",
    "You are a helpful assistant. Use the conversation history for context if relevant.",
)


settings = Settings()
