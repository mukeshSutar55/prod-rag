import os
from typing import List

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

from app.chat.embeddings import embed_chunks
from app.chat.ingestion import Chunk, ingest_file

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
if not PINECONE_API_KEY:
    raise RuntimeError("PINECONE_API_KEY is not set")

# nvidia/nemotron-3-embed-1b:free outputs 2048-dim vectors
EMBED_DIM = 2048

pc = Pinecone(api_key=PINECONE_API_KEY)


def get_pinecone_index(index_name: str, dimension: int = EMBED_DIM):
    """Return a Pinecone index, creating it if it does not exist."""
    existing = [i.name for i in pc.list_indexes()]
    if index_name not in existing:
        pc.create_index(
            name=index_name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    return pc.Index(index_name)


def store_chunks(chunks: List[Chunk], index_name: str, batch_size: int = 96):
    """Embed a list of chunks via OpenRouter and upsert them into Pinecone."""
    if not chunks:
        raise ValueError("chunks must not be empty")

    index = get_pinecone_index(index_name)

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        vectors_out = embed_chunks(batch)

        if len(vectors_out) != len(batch):
            raise RuntimeError(
                f"Embedding count mismatch: got {len(vectors_out)} "
                f"for {len(batch)} chunks"
            )

        vectors = [
            {
                "id": chunk["chunk_id"],
                "values": vectors_out[j],
                "metadata": {
                    "source": chunk["source"],
                    "text": chunk["text"],
                    "page": chunk["page"]
                },
            }
            for j, chunk in enumerate(batch)
        ]

        index.upsert(vectors=vectors)

    return index


def ingest_and_store(file_path: str, source_name: str, index_name: str):
    """Full pipeline: load -> chunk -> embed -> store."""
    chunks = ingest_file(file_path, source_name=source_name)
    return store_chunks(chunks, index_name=index_name)