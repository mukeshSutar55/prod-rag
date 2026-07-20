import os
import requests
from dotenv import load_dotenv
from config import Settings

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

if not OPENROUTER_API_KEY:
    raise RuntimeError("OPENROUTER_API_KEY is not set")

settings = Settings()

def embed_chunks(chunks: list[dict], model: str = settings.embedding_model) -> list[list[float]]:
    """
    Convert a list of chunk dicts into embeddings using OpenRouter.
    Each chunk should contain text under chunk['text'].
    """
    texts = [chunk["text"] for chunk in chunks]
    if not texts:
        return []

    url = "https://openrouter.ai/api/v1/embeddings"
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "input": texts,
        "encoding_format": "float",
    }

    response = requests.post(url, headers=headers, json=payload)
    response.raise_for_status()

    data = response.json()
    embeddings = [item["embedding"] for item in data["data"]]
    return embeddings