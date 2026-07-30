from __future__ import annotations

from io import BytesIO
from pathlib import Path

from docx import Document
from pypdf import PdfReader

from .models import Chunk, ExtractedDocument

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}
MAX_FILES = 3
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_PAGES = 100


class DocumentError(ValueError):
    """Raised when an uploaded document cannot be safely processed."""


def _read_pdf(data: bytes) -> list[str]:
    try:
        return [(page.extract_text() or "").strip() for page in PdfReader(BytesIO(data)).pages]
    except Exception as exc:
        raise DocumentError("The PDF could not be read.") from exc


def _read_docx(data: bytes) -> list[str]:
    try:
        document = Document(BytesIO(data))
    except Exception as exc:
        raise DocumentError("The DOCX file could not be read.") from exc
    paragraphs = [paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()]
    return ["\n".join(paragraphs)]


def _read_txt(data: bytes) -> list[str]:
    try:
        return [data.decode("utf-8").strip()]
    except UnicodeDecodeError as exc:
        raise DocumentError("TXT files must use UTF-8 encoding.") from exc


def extract_document(name: str, data: bytes) -> ExtractedDocument:
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise DocumentError("Only PDF, DOCX, and TXT files are supported.")
    if not data:
        raise DocumentError("The uploaded file is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise DocumentError("Each file must be 10 MB or smaller.")

    readers = {".pdf": _read_pdf, ".docx": _read_docx, ".txt": _read_txt}
    pages = readers[suffix](data)
    if not pages or not any(page.strip() for page in pages):
        raise DocumentError("No readable text was found in the file.")
    return ExtractedDocument(name=name, pages=pages)


def validate_session(documents: list[ExtractedDocument]) -> None:
    if len(documents) > MAX_FILES:
        raise DocumentError("Upload no more than three files per session.")
    if sum(len(document.pages) for document in documents) > MAX_PAGES:
        raise DocumentError("The session limit is 100 extracted pages.")


def chunk_documents(
    documents: list[ExtractedDocument], chunk_words: int = 180, overlap_words: int = 30
) -> list[Chunk]:
    if chunk_words <= overlap_words:
        raise ValueError("chunk_words must exceed overlap_words")
    validate_session(documents)
    chunks: list[Chunk] = []
    source_number = 1
    step = chunk_words - overlap_words
    for document in documents:
        for page_number, page_text in enumerate(document.pages, start=1):
            words = page_text.split()
            for start in range(0, len(words), step):
                text = " ".join(words[start : start + chunk_words]).strip()
                if text:
                    chunks.append(
                        Chunk(
                            source_id=f"S{source_number}",
                            filename=document.name,
                            page=page_number,
                            text=text,
                        )
                    )
                    source_number += 1
                if start + chunk_words >= len(words):
                    break
    return chunks

