"""
PDF text extraction.

pdfplumber gives better layout-aware extraction for contracts (tables,
indentation), so it's tried first. PyPDF2 is used as a fallback for PDFs
that pdfplumber can't parse (e.g. unusual encodings).
"""

import os
import shutil


class PDFReadError(Exception):
    """Raised when no text could be extracted from a PDF."""
    pass


def _extract_with_pdfplumber(path):
    import pdfplumber

    pages = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                pages.append(page_text)
    return "\n\n".join(pages).strip()


def _extract_with_pypdf2(path):
    from PyPDF2 import PdfReader

    reader = PdfReader(path)
    pages = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        if page_text:
            pages.append(page_text)
    return "\n\n".join(pages).strip()


# Tesseract language codes for the languages the app supports. Only the
# ones actually installed on the machine are used.
_OCR_LANGS = ["eng", "hin", "tam", "tel", "kan"]
_WINDOWS_TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def _extract_with_ocr(path, max_pages=15):
    """OCR fallback for scanned / image-only PDFs.

    Needs: pip install pymupdf pytesseract pillow, plus the Tesseract
    program itself (see README). Returns "" if OCR isn't available, so
    the caller can show the normal "could not extract" message.
    """
    try:
        import io
        import fitz  # PyMuPDF
        import pytesseract
        from PIL import Image
    except ImportError:
        return ""

    if not shutil.which("tesseract") and os.path.exists(_WINDOWS_TESSERACT):
        pytesseract.pytesseract.tesseract_cmd = _WINDOWS_TESSERACT
    elif not shutil.which("tesseract"):
        return ""

    try:
        installed = set(pytesseract.get_languages(config=""))
    except Exception:
        return ""
    langs = "+".join(l for l in _OCR_LANGS if l in installed) or "eng"

    pages = []
    try:
        doc = fitz.open(path)
        for i, page in enumerate(doc):
            if i >= max_pages:
                break
            pix = page.get_pixmap(dpi=250)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            page_text = pytesseract.image_to_string(img, lang=langs)
            if page_text.strip():
                pages.append(page_text.strip())
    except Exception:
        return ""
    return "\n\n".join(pages).strip()


def extract_text(path):
    """
    Extract text from a PDF file at `path`.

    Returns the extracted text as a string. Raises PDFReadError if the
    file is missing, not a valid PDF, or contains no extractable text
    (e.g. a scanned image with no OCR layer).
    """
    if not os.path.exists(path):
        raise PDFReadError(f"File not found: {path}")

    text = ""

    try:
        text = _extract_with_pdfplumber(path)
    except Exception:
        text = ""

    if not text:
        try:
            text = _extract_with_pypdf2(path)
        except Exception:
            text = ""

    if not text:
        text = _extract_with_ocr(path)

    if not text:
        raise PDFReadError(
            "Could not extract any text from this PDF. It looks like a "
            "scanned/image-only document. Install Tesseract OCR (see "
            "README) or upload a PDF with selectable text."
        )

    return text
