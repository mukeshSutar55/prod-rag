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


settings = Settings()
