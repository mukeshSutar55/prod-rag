import os
import requests
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    raise RuntimeError("OPENROUTER_API_KEY is not set")


def embed_chunks(chunks: list[dict], model: str = "nvidia/nemotron-3-embed-1b:free"):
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

    response = requests.post(url, headers=headers, json=payload, timeout=60)

    try:
        response.raise_for_status()
    except requests.HTTPError as e:
        # surfaces the actual OpenRouter error body, not just the status code
        raise RuntimeError(f"OpenRouter embeddings request failed: {response.text}") from e

    data = response.json()
    embeddings = [item["embedding"] for item in data["data"]]

    if len(embeddings) != len(texts):
        raise RuntimeError(
            f"Expected {len(texts)} embeddings, got {len(embeddings)}"
        )

    return embeddings

