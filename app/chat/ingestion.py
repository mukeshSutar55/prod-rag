import uuid
from typing import List, Optional, TypedDict

from langchain_docling import DoclingLoader
from langchain_docling.loader import ExportType


class Chunk(TypedDict):
    chunk_id: str
    text: str
    source: str
    page: Optional[int]


def load_and_chunk_document(file_path: str):
    """Loads and chunks a document using Docling.

    Docling parses PDF/DOCX/PPTX/HTML natively, preserving layout and table
    structure, and DOC_CHUNKS mode returns pre-chunked LangChain Documents
    (each chunk carries provenance metadata like page number).
    """
    loader = DoclingLoader(
        file_path=file_path,
        export_type=ExportType.DOC_CHUNKS,
    )
    docs = loader.load()

    if not docs or not any(d.page_content.strip() for d in docs):
        raise ValueError("No extractable text found in document.")

    return docs


def _extract_page(doc) -> Optional[int]:
    """Pull the first page number out of Docling's dl_meta provenance, if present."""
    dl_meta = doc.metadata.get("dl_meta", {})
    doc_items = dl_meta.get("doc_items", [])
    for item in doc_items:
        prov = item.get("prov", [])
        if prov:
            return prov[0].get("page_no")
    return None


def chunk_documents(docs, source_name: str) -> List[Chunk]:
    chunks: List[Chunk] = []
    for d in docs:
        text = d.page_content.strip()
        if not text:
            continue

        chunks.append(
            Chunk(
                chunk_id=str(uuid.uuid4()),
                text=text,
                source=source_name,
                page=_extract_page(d),
            )
        )
    return chunks


# ---------- Full ingestion entrypoint ----------

def ingest_file(file_path: str, source_name: str) -> List[Chunk]:
    """Loads, chunks (via Docling), and returns chunks ready for embedding + indexing."""
    docs = load_and_chunk_document(file_path)
    return chunk_documents(docs, source_name=source_name)

