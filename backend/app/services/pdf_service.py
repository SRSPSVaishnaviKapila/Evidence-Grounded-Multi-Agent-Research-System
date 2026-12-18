from pathlib import Path

# Attempt to load pymupdf first; fall back to pypdf if blocked by Windows
# Application Control (Smart App Control / WDAC) or if unavailable.
try:
    import pymupdf
    _HAVE_PYMUPDF = True
except (ImportError, ModuleNotFoundError):
    _HAVE_PYMUPDF = False

try:
    import pypdf
    _HAVE_PYPDF = True
except (ImportError, ModuleNotFoundError):
    _HAVE_PYPDF = False


def get_pdf_page_count(pdf_path: str) -> int:
    """
    Get the total number of pages in a PDF document.
    """
    if _HAVE_PYMUPDF:
        document = pymupdf.open(str(pdf_path))
        page_count = len(document)
        document.close()
        return page_count
    elif _HAVE_PYPDF:
        reader = pypdf.PdfReader(str(pdf_path))
        return len(reader.pages)
    else:
        raise ImportError(
            "Neither PyMuPDF nor pypdf is available for PDF processing. "
            "Note: On Windows with Application Control policy enforced, "
            "install pure-Python pypdf ('pip install pypdf')."
        )


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract text from all pages of a PDF.
    """
    if _HAVE_PYMUPDF:
        document = pymupdf.open(str(pdf_path))
        extracted_text = []
        for page_number, page in enumerate(document, start=1):
            text = page.get_text()
            extracted_text.append(
                f"\n--- Page {page_number} ---\n{text}"
            )
        document.close()
        return "\n".join(extracted_text)
    elif _HAVE_PYPDF:
        reader = pypdf.PdfReader(str(pdf_path))
        extracted_text = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            extracted_text.append(
                f"\n--- Page {page_number} ---\n{text}"
            )
        return "\n".join(extracted_text)
    else:
        raise ImportError(
            "Neither PyMuPDF nor pypdf is available for PDF extraction. "
            "Note: On Windows with Application Control policy enforced, "
            "install pure-Python pypdf ('pip install pypdf')."
        )


def save_extracted_text(
    text: str,
    output_path: str
):
    """
    Save extracted PDF text into a .txt file.
    """
    path = Path(output_path)
    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )
    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:
        file.write(text)
