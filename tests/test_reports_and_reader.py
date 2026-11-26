import io

from document_processing import read_document
from reports import build_report_data, generate_csv_report, generate_text_report
from similarity import analyze_documents


def test_read_txt_from_bytes():
    source = io.BytesIO("Hello world".encode("utf-8"))
    text, error = read_document(source, "notes.txt")
    assert error == ""
    assert text == "Hello world"


def test_invalid_file_extension_is_reported():
    text, error = read_document(io.BytesIO(b"data"), "notes.exe")
    assert text == ""
    assert "Unsupported file type" in error


def test_corrupt_pdf_is_reported_gracefully():
    text, error = read_document(io.BytesIO(b"%PDF-1.4 broken content"), "broken.pdf")
    assert text == ""
    assert error != ""


def test_report_contains_required_sections():
    result = analyze_documents("alpha beta gamma", "alpha beta gamma", n=2)
    data = build_report_data(result)
    text_report = generate_text_report(data)
    csv_report = generate_csv_report(data)
    assert "Text Similarity Report" in text_report
    assert "SIMILARITY METRICS" in text_report
    assert "FINAL INTERPRETATION" in text_report
    assert "does not prove plagiarism" in text_report
    assert "Jaccard similarity (%)" in csv_report
    assert "Document A" in csv_report
