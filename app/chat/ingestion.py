import logging
import os
import time
import uuid
from typing import List, Optional, TypedDict

from dotenv import load_dotenv
from langchain_docling import DoclingLoader
from langchain_docling.loader import ExportType
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions

load_dotenv()
logger = logging.getLogger(__name__)


class Chunk(TypedDict):
    chunk_id: str
    text: str
    source: str
    page: Optional[int]



DOCLING_OCR = False
DOCLING_TABLE_STRUCTURE = True

_converter: Optional[DocumentConverter] = None


def _get_converter() -> DocumentConverter:
    global _converter
    if _converter is None:
        logger.info(
            "Building Docling converter (do_ocr=%s, do_table_structure=%s) — "
            "this happens once per process, not once per document.",
            DOCLING_OCR, DOCLING_TABLE_STRUCTURE,
        )
        start = time.perf_counter()
        pipeline_options = PdfPipelineOptions(
            do_ocr=DOCLING_OCR,
            do_table_structure=DOCLING_TABLE_STRUCTURE,
        )
        _converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
            }
        )
        logger.info("Docling converter built in %.1fs", time.perf_counter() - start)
    return _converter


def load_and_chunk_document(file_path: str):
    """Load and chunk a document using Docling. No fallback — Docling is a
    required dependency, and any failure here is surfaced to the caller
    rather than silently degraded to a lower-quality extraction."""
    start = time.perf_counter()
    try:
        loader = DoclingLoader(
            file_path=file_path,
            export_type=ExportType.DOC_CHUNKS,
            converter=_get_converter(),
        )
        docs = loader.load()
    except Exception:
        logger.exception("Docling failed to load file_path=%s", file_path)
        raise
    elapsed = time.perf_counter() - start
    logger.info("Docling loaded+chunked file_path=%s in %.1fs (%d doc chunks)",
                file_path, elapsed, len(docs) if docs else 0)

    if not docs or not any(d.page_content.strip() for d in docs):
        logger.warning(
            "Docling returned no extractable text for file_path=%s "
            "(possibly a scanned PDF with no OCR layer, or a corrupted file)",
            file_path,
        )
        raise ValueError(
            "Docling could not extract any text from this document. "
            "It may be a scanned PDF with no OCR layer, corrupted, or empty."
        )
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
    logger.info(
        "Chunked source=%s into %d chunk(s)", source_name, len(chunks)
    )
    return chunks


# ---------- Full ingestion entrypoint ----------

def ingest_file(file_path: str, source_name: str) -> List[Chunk]:
    """Loads, chunks (via Docling), and returns chunks ready for embedding + indexing."""
    start = time.perf_counter()
    docs = load_and_chunk_document(file_path)
    chunks = chunk_documents(docs, source_name=source_name)
    logger.info("ingest_file total for source=%s: %.1fs", source_name, time.perf_counter() - start)
    return chunks