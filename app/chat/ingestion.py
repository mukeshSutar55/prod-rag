import os
import uuid
from pathlib import Path
from typing import List, Optional, TypedDict
from dotenv import load_dotenv
load_dotenv()

try:
    from langchain_docling import DoclingLoader
    from langchain_docling.loader import ExportType
except Exception:  # pragma: no cover - environment may block the plugin
    DoclingLoader = None
    ExportType = None


class Chunk(TypedDict):
    chunk_id: str
    text: str
    source: str
    page: Optional[int]


def load_and_chunk_document(file_path: str):
    """Load and chunk a document, falling back to plain text when Docling is unavailable."""
    if DoclingLoader is not None and ExportType is not None:
        try:
            loader = DoclingLoader(
                file_path=file_path,
                export_type=ExportType.DOC_CHUNKS,
            )
            docs = loader.load()
            if docs and any(d.page_content.strip() for d in docs):
                return docs
        except Exception:
            pass

    return _fallback_load_text(file_path)


def _fallback_load_text(file_path: str):
    """Read text from a file when Docling cannot be used."""
    path = Path(file_path)
    if not path.exists():
        raise ValueError(f"File not found: {file_path}")

    suffix = path.suffix.lower()
    text = ""

    if suffix in {".txt", ".md", ".html", ".htm"}:
        raw_bytes = path.read_bytes()
        if not raw_bytes:
            raise ValueError(f"Uploaded file is empty: {file_path}")

        for encoding in ["utf-8", "utf-16", "utf-16-le", "utf-16-be", "cp1252", "latin-1"]:
            try:
                text = raw_bytes.decode(encoding)
                if text.strip():
                    break
            except Exception:
                continue
        else:
            try:
                text = raw_bytes.decode("utf-8", errors="replace")
            except Exception:
                text = ""
    elif suffix == ".docx":
        try:
            from docx import Document

            doc = Document(file_path)
            text = "\n".join(p.text for p in doc.paragraphs if p.text)
        except ImportError as e:
            raise RuntimeError(
                "python-docx is required to extract DOCX files. "
                "Install it with `pip install python-docx`."
            ) from e
        except Exception as e:
            raise RuntimeError(f"Failed to read DOCX file: {e}") from e
    elif suffix == ".pdf":
        try:
            import fitz

            doc = fitz.open(file_path)
            pages = []
            for page in doc:
                page_text = page.get_text("text")
                if page_text:
                    pages.append(page_text)
            text = "\n".join(pages)
        except ImportError as e:
            raise RuntimeError(
                "pymupdf is required to extract PDF files. "
                "Install it with `pip install pymupdf`."
            ) from e
        except Exception as e:
            raise RuntimeError(f"Failed to read PDF file: {e}") from e
    elif suffix == ".pptx":
        try:
            from pptx import Presentation

            presentation = Presentation(file_path)
            slides = []
            for slide in presentation.slides:
                for shape in slide.shapes:
                    if hasattr(shape, "text"):
                        slides.append(shape.text)
            text = "\n".join(slides)
        except ImportError as e:
            raise RuntimeError(
                "python-pptx is required to extract PPTX files. "
                "Install it with `pip install python-pptx`."
            ) from e
        except Exception as e:
            raise RuntimeError(f"Failed to read PPTX file: {e}") from e
    elif suffix in {".html", ".htm"}:
        try:
            html = path.read_text(encoding="utf-8", errors="ignore")
            from html.parser import HTMLParser

            class _TextExtractor(HTMLParser):
                def __init__(self):
                    super().__init__()
                    self.result = []

                def handle_data(self, data):
                    self.result.append(data)

            parser = _TextExtractor()
            parser.feed(html)
            text = "\n".join(parser.result)
        except Exception as e:
            raise RuntimeError(f"Failed to read HTML file: {e}") from e
    else:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception as e:
            raise RuntimeError(f"Failed to read file as text: {e}") from e

    if not text.strip():
        raise ValueError(
            f"No extractable text found in document. "
            f"If this is a PDF/DOCX/PPTX, make sure the required parser libraries are installed. "
            f"File extension: {suffix}"
        )

    class _SimpleDoc:
        def __init__(self, content: str):
            self.page_content = content
            self.metadata = {}

    return [_SimpleDoc(text)]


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

