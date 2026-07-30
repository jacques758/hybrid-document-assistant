from io import BytesIO
from typing import ClassVar

import pytest
from docx import Document

from hybrid_assistant.ingest import (
    MAX_FILE_BYTES,
    DocumentError,
    chunk_documents,
    extract_document,
)
from hybrid_assistant.models import ExtractedDocument


def test_extracts_txt() -> None:
    result = extract_document("notes.txt", b"Privacy matters.")
    assert result.pages == ["Privacy matters."]


def test_extracts_pdf_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    class Page:
        def extract_text(self) -> str:
            return "Page-level evidence."

    class Reader:
        pages: ClassVar[list[Page]] = [Page()]

        def __init__(self, stream: BytesIO) -> None:
            assert stream.read() == b"%PDF-test"

    monkeypatch.setattr("hybrid_assistant.ingest.PdfReader", Reader)
    assert extract_document("notes.pdf", b"%PDF-test").pages == ["Page-level evidence."]


def test_extracts_docx() -> None:
    document = Document()
    document.add_paragraph("Employee records are private.")
    buffer = BytesIO()
    document.save(buffer)
    assert "Employee records" in extract_document("notes.docx", buffer.getvalue()).pages[0]


def test_rejects_unsupported_empty_and_oversized_files() -> None:
    with pytest.raises(DocumentError, match="Only PDF"):
        extract_document("notes.csv", b"a,b")
    with pytest.raises(DocumentError, match="empty"):
        extract_document("notes.txt", b"")
    with pytest.raises(DocumentError, match="10 MB"):
        extract_document("notes.txt", b"x" * (MAX_FILE_BYTES + 1))


def test_maps_chunks_to_page_and_source() -> None:
    chunks = chunk_documents([ExtractedDocument("guide.txt", ["alpha beta", "gamma delta"])])
    assert [(item.source_id, item.page) for item in chunks] == [("S1", 1), ("S2", 2)]


def test_session_file_and_page_limits() -> None:
    with pytest.raises(DocumentError, match="three files"):
        chunk_documents([ExtractedDocument(f"{i}.txt", ["x"]) for i in range(4)])
    with pytest.raises(DocumentError, match="100"):
        chunk_documents([ExtractedDocument("large.pdf", ["x"] * 101)])
