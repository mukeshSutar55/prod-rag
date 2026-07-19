
import uuid
from functools import lru_cache
from pathlib import Path
from typing import List, TypedDict

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyMuPDFLoader,
    TextLoader,
)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings



LOADER_MAP = {
    ".pdf": PyMuPDFLoader,
    ".docx": Docx2txtLoader,
    ".txt": TextLoader,
}


def load_document(file_path: str) -> List[Document]:
    """Loads a file into a list of LangChain Documents. Each Document carries
    page_content plus metadata (e.g. `page` for PDFs, `source` for all types).
    """
    ext = Path(file_path).suffix.lower()
    loader_cls = LOADER_MAP.get(ext)
    if loader_cls is None:
        raise ValueError(f"Unsupported file type: {ext}")

    loader = loader_cls(file_path)
    docs = loader.load()

    if not docs or not any(d.page_content.strip() for d in docs):
        raise ValueError("No extractable text found in document.")

    return docs


 #Chunking

class Chunk(TypedDict):
    chunk_id: str
    text: str
    source: str
    page: int | None


def chunk_documents(docs: List[Document], source_name: str) -> List[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    split_docs = splitter.split_documents(docs)

    chunks: List[Chunk] = []
    for d in split_docs:
        text = d.page_content.strip()
        if not text:
            continue
        
        page = d.metadata.get("page")
        page = page + 1 if isinstance(page, int) else None

        chunks.append(
            Chunk(
                chunk_id=str(uuid.uuid4()),
                text=text,
                source=source_name,
                page=page,
            )
        )
    return chunks



# ---------- Full ingestion entrypoint ----------

def ingest_file(file_path: str, source_name: str) -> List[Chunk]:
    """Loads, chunks, and returns chunks ready for embedding + indexing."""
    docs = load_document(file_path)
    return chunk_documents(docs, source_name=source_name)