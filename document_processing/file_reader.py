"""Read plain text, PDF and DOCX documents from paths or uploaded file objects."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Tuple

SUPPORTED_EXTENSIONS = {"txt", "pdf", "docx"}


def _extension(filename: str) -> str:
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


def _read_bytes(source) -> bytes:
    if isinstance(source, (str, Path)):
        return Path(source).read_bytes()
    if hasattr(source, "getvalue"):
        return source.getvalue()
    if hasattr(source, "read"):
        data = source.read()
        if hasattr(source, "seek"):
            source.seek(0)
        return data
    raise TypeError("Unsupported file source")


def read_txt(source, encoding: str = "utf-8") -> str:
    """Decode a .txt file, with a fallback for legacy Windows encodings."""
    data = _read_bytes(source)
    for candidate in (encoding, "utf-8-sig", "cp1252", "latin-1"):
        try:
            return data.decode(candidate)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def read_pdf(source) -> str:
    """Extract text from every page of a PDF using pypdf."""
    try:
        from pypdf import PdfReader
    except ImportError:
        return ""
    reader = PdfReader(io.BytesIO(_read_bytes(source)))
    pages = [(page.extract_text() or "") for page in reader.pages]
    return "\n".join(pages)


def read_docx(source) -> str:
    """Extract paragraphs and table text from a DOCX using python-docx."""
    try:
        from docx import Document
    except ImportError:
        return ""
    document = Document(io.BytesIO(_read_bytes(source)))
    parts = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            parts.extend(cell.text for cell in row.cells)
    return "\n".join(parts)


def read_document(source, filename: str | None = None) -> Tuple[str, str]:
    """Return ``(extracted_text, error_message)`` for an uploaded file.

    Invalid formats, encrypted PDFs and unreadable files produce a friendly
    error instead of raising an exception into the Streamlit app.
    """
    if filename is None:
        filename = getattr(source, "name", "")
        if not filename and isinstance(source, (str, Path)):
            filename = str(source)

    extension = _extension(str(filename))
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        return "", f"Unsupported file type '.{extension}'. Please upload {supported}."

    try:
        if extension == "txt":
            text = read_txt(source)
        elif extension == "pdf":
            text = read_pdf(source)
        else:
            text = read_docx(source)
    except Exception as error:
        return "", f"Could not read '{filename}': {error}"

    if extension in ("pdf", "docx") and not text.strip():
        return "", (
            f"No readable text was found in '{filename}'. "
            "Scanned PDFs may need OCR before comparison."
        )
    return text, ""
