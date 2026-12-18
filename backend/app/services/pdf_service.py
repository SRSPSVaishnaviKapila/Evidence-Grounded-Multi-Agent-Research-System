from __future__ import annotations

import re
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


_LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\u00a0": " ",
}


def normalize_extracted_text(text: str) -> str:
    """Normalize common PDF ligatures and excessive whitespace."""
    if not text:
        return ""
    normalized = text
    for lig, replacement in _LIGATURES.items():
        normalized = normalized.replace(lig, replacement)
    normalized = re.sub(r"[ \t]+\n", "\n", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def _format_markdown_table(rows: list[list[str]], page_number: int) -> str:
    if len(rows) < 2:
        return ""
    col_count = max(len(r) for r in rows)
    if col_count < 2:
        return ""

    padded = [
        [str(cell or "").strip().replace("|", "\\|") for cell in row]
        + [""] * (col_count - len(row))
        for row in rows
    ]
    header = padded[0]
    separator = ["---"] * col_count
    lines = [
        f"[Table - Page {page_number}]",
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    for row in padded[1:]:
        if any(cell for cell in row):
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) if len(lines) > 3 else ""


def _looks_like_table_row(cells: list[str]) -> bool:
    if len(cells) < 2:
        return False
    # Exclude normal 2-column prose lines where cells are long sentence fragments
    if len(cells) == 2 and all(len(c) > 35 for c in cells):
        return False
    has_numeric = any(re.search(r"\d", c) for c in cells)
    max_len = max(len(c) for c in cells)
    avg_len = sum(len(c) for c in cells) / len(cells)
    if has_numeric and max_len <= 48 and avg_len <= 34:
        return True
    return len(cells) >= 3 and max_len <= 42 and avg_len <= 28


def extract_tables_from_page_layout(
    layout_text: str,
    page_number: int,
) -> list[str]:
    """
    Detect aligned multi-column table blocks from layout-preserved page text
    and convert them to Markdown tables preserving row-column associations.
    """
    if not layout_text:
        return []

    tables: list[str] = []
    current_rows: list[list[str]] = []

    def flush_block():
        if len(current_rows) >= 3:
            # Verify block contains numeric/experimental values (not just author list)
            numeric_rows = sum(
                1 for r in current_rows if any(re.search(r"\d", c) for c in r)
            )
            if numeric_rows >= 2:
                md = _format_markdown_table(current_rows, page_number)
                if md:
                    tables.append(md)
        current_rows.clear()

    for raw_line in layout_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            flush_block()
            continue

        cells = [
            normalize_extracted_text(c)
            for c in re.split(r"\s{3,}", stripped)
            if c.strip()
        ]
        if _looks_like_table_row(cells):
            # Keep column count reasonably consistent within a table block
            if current_rows and abs(len(cells) - len(current_rows[0])) > 2:
                flush_block()
            current_rows.append(cells)
        else:
            # Keep header row right above numeric rows if it has >=2 columns
            if (
                len(cells) >= 2
                and len(current_rows) == 0
                and all(len(c) <= 45 for c in cells)
            ):
                current_rows.append(cells)
            else:
                flush_block()

    flush_block()
    return tables


def extract_tables_from_pdf(pdf_path: str) -> dict[int, list[str]]:
    """
    Extract Markdown-formatted tables per page from a PDF file.
    """
    tables_by_page: dict[int, list[str]] = {}
    pypdf_reader = pypdf.PdfReader(str(pdf_path)) if _HAVE_PYPDF else None

    if _HAVE_PYMUPDF:
        document = pymupdf.open(str(pdf_path))
        try:
            for page_number, page in enumerate(document, start=1):
                page_tables: list[str] = []
                if hasattr(page, "find_tables"):
                    try:
                        found = page.find_tables()
                        for tbl in getattr(found, "tables", []):
                            raw_rows = tbl.extract() or []
                            cleaned_rows = [
                                [
                                    normalize_extracted_text(str(cell or "")).replace("\n", " ")
                                    for cell in row
                                ]
                                for row in raw_rows
                                if any(cell for cell in row)
                            ]
                            md = _format_markdown_table(cleaned_rows, page_number)
                            if md:
                                page_tables.append(md)
                    except Exception:
                        pass
                if not page_tables and pypdf_reader is not None and page_number <= len(pypdf_reader.pages):
                    try:
                        layout_text = pypdf_reader.pages[page_number - 1].extract_text(
                            extraction_mode="layout"
                        ) or ""
                        page_tables = extract_tables_from_page_layout(
                            layout_text, page_number
                        )
                    except Exception:
                        pass
                if page_tables:
                    tables_by_page[page_number] = page_tables
        finally:
            document.close()
        return tables_by_page

    if pypdf_reader is not None:
        for page_number, page in enumerate(pypdf_reader.pages, start=1):
            try:
                layout_text = page.extract_text(extraction_mode="layout") or ""
            except Exception:
                layout_text = ""
            page_tables = extract_tables_from_page_layout(layout_text, page_number)
            if page_tables:
                tables_by_page[page_number] = page_tables
        return tables_by_page

    return tables_by_page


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
    Extract normalized text and Markdown-formatted tables from all pages of a PDF.
    """
    tables_by_page = extract_tables_from_pdf(pdf_path)

    if _HAVE_PYMUPDF:
        document = pymupdf.open(str(pdf_path))
        extracted_text = []
        try:
            for page_number, page in enumerate(document, start=1):
                text = normalize_extracted_text(page.get_text() or "")
                page_tables = tables_by_page.get(page_number, [])
                if page_tables:
                    text = f"{text}\n\n" + "\n\n".join(page_tables)
                extracted_text.append(
                    f"\n--- Page {page_number} ---\n{text}"
                )
        finally:
            document.close()
        return "\n".join(extracted_text)
    elif _HAVE_PYPDF:
        reader = pypdf.PdfReader(str(pdf_path))
        extracted_text = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = normalize_extracted_text(page.extract_text() or "")
            page_tables = tables_by_page.get(page_number, [])
            if page_tables:
                text = f"{text}\n\n" + "\n\n".join(page_tables)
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
