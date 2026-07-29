import os
import time
from typing import List, Optional, Dict, Any

import requests
from dotenv import load_dotenv
load_dotenv()
from pinecone import Pinecone, ServerlessSpec

from app.chat.embeddings import embed_chunks
from app.chat.ingestion import Chunk, ingest_file


PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
if not PINECONE_API_KEY:
    raise RuntimeError("PINECONE_API_KEY is not set")

EMBED_DIM = 2048
RETRYABLE_STATUS_CODES = {429, 529}
MAX_RETRIES = 5

pc = Pinecone(api_key=PINECONE_API_KEY)


def get_pinecone_index(index_name: str, dimension: int = EMBED_DIM):
    existing = [i.name for i in pc.list_indexes()]
    if index_name not in existing:
        pc.create_index(
            name=index_name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    return pc.Index(index_name)


def get_index_stats(index_name: str):
    """Return Pinecone index statistics for debugging."""
    index = get_pinecone_index(index_name)
    return index.describe_index_stats()


def _embed_with_retry(batch: List[Chunk]) -> List[List[float]]:
    """Calls embed_chunks with exponential backoff on 429/529."""
    for attempt in range(MAX_RETRIES):
        try:
            return embed_chunks(batch)
        except requests.HTTPError as e:
            status = e.response.status_code if e.response is not None else None
            if status in RETRYABLE_STATUS_CODES and attempt < MAX_RETRIES - 1:
                wait = 2 ** attempt  # 1, 2, 4, 8, 16 seconds
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("Unreachable")


def store_chunks(
    chunks: List[Chunk], 
    index_name: str, 
    namespace: Optional[str] = None, 
    batch_size: int = 96
) -> Dict[str, Any]:
    """Embed chunks via OpenRouter (with retry) and upsert into Pinecone batch-by-batch.

    Supports writing to a specific Pinecone namespace for multi-tenancy.
    """
    if not chunks:
        raise ValueError("chunks must not be empty")

    index = get_pinecone_index(index_name)
    stored_ids: List[str] = []

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]

        try:
            vectors_out = _embed_with_retry(batch)
        except Exception as e:
            raise RuntimeError(
                f"Failed to embed batch {i}-{i + len(batch)} after retries. "
                f"{len(stored_ids)}/{len(chunks)} chunks were already stored "
                f"successfully before this failure. Error: {e}"
            ) from e

        if len(vectors_out) != len(batch):
            raise RuntimeError(
                f"Embedding count mismatch: got {len(vectors_out)} for {len(batch)} chunks. "
                f"{len(stored_ids)}/{len(chunks)} chunks were already stored successfully."
            )

        cleaned_vectors = []
        for j, vec in enumerate(vectors_out):
            if not isinstance(vec, list):
                raise RuntimeError(
                    f"Embedding output for chunk {j} is not a list; got {type(vec).__name__}."
                )
            cleaned = []
            for value in vec:
                if isinstance(value, (int, float)):
                    cleaned.append(float(value))
                else:
                    raise RuntimeError(
                        f"Invalid embedding value type {type(value).__name__} "
                        f"in chunk {j}. Only numeric values are allowed."
                    )
            cleaned_vectors.append(cleaned)

        vectors = [
            {
                "id": chunk["chunk_id"],
                "values": cleaned_vectors[j],
                "metadata": {
                    "source": chunk["source"],
                    "text": chunk["text"],
                },
            }
            for j, chunk in enumerate(batch)
        ]

        try:
            # Pass namespace parameter during upsert
            index.upsert(vectors=vectors, namespace=namespace)
        except Exception as e:
            raise RuntimeError(
                f"Pinecone upsert failed for batch {i}-{i + len(batch)} in namespace '{namespace}'. "
                f"First vector id={vectors[0]['id']} length={len(vectors[0]['values'])}. Error: {e}"
            ) from e

        stored_ids.extend(v["id"] for v in vectors)

    return {"index": index, "stored_chunk_ids": stored_ids, "namespace": namespace}


def ingest_and_store(
    file_path: str, 
    source_name: str, 
    index_name: str, 
    namespace: Optional[str] = None
):
    """Ingest a file and store its chunks in Pinecone under an optional namespace."""
    chunks = ingest_file(file_path, source_name=source_name)
    return store_chunks(chunks, index_name=index_name, namespace=namespace)