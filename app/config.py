"""Application configuration for the RAG chatbot."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    chunk_size: int = 500
    chunk_overlap: int = 50
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4")
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")


settings = Settings()
