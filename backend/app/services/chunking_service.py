from __future__ import annotations

import re
from typing import Optional


_SECTION_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("abstract", re.compile(r"^(?:\d+\.?\s+)?abstract\b", re.IGNORECASE)),
    ("introduction", re.compile(r"^(?:\d+\.?\s+)?introduction\b", re.IGNORECASE)),
    ("related_work", re.compile(r"^(?:\d+\.?\s+)?(?:related\s+work|background|prior\s+work|literature\s+review)\b", re.IGNORECASE)),
    ("dataset", re.compile(r"^(?:\d+(?:\.\d+)?\.?\s+)?(?:data|datasets?|materials?\s+and\s+methods?|cohort|data\s+collection)\b", re.IGNORECASE)),
    ("model", re.compile(r"^(?:\d+(?:\.\d+)?\.?\s+)?(?:model\s+architecture|architecture|proposed\s+model|model\s+design)\b", re.IGNORECASE)),
    ("methodology", re.compile(r"^(?:\d+(?:\.\d+)?\.?\s+)?(?:methods?|methodology|approach|framework|problem\s+formulation|training|implementation)\b", re.IGNORECASE)),
    ("experiments", re.compile(r"^(?:\d+(?:\.\d+)?\.?\s+)?(?:experiments?|experimental\s+setup|evaluation|ablation)\b", re.IGNORECASE)),
    ("results", re.compile(r"^(?:\d+(?:\.\d+)?\.?\s+)?(?:results?|findings|performance|experimental\s+results)\b", re.IGNORECASE)),
    ("limitations", re.compile(r"^(?:\d+(?:\.\d+)?\.?\s+)?(?:limitations?|threats\s+to\s+validity)\b", re.IGNORECASE)),
    ("discussion", re.compile(r"^(?:\d+(?:\.\d+)?\.?\s+)?discussion\b", re.IGNORECASE)),
    ("future_work", re.compile(r"^(?:\d+(?:\.\d+)?\.?\s+)?(?:future\s+work|future\s+directions?)\b", re.IGNORECASE)),
    ("conclusion", re.compile(r"^(?:\d+(?:\.\d+)?\.?\s+)?(?:conclusions?|summary)\b", re.IGNORECASE)),
    ("acknowledgements", re.compile(r"^(?:\d+\.?\s+)?acknowledg(?:e)?ments?\b", re.IGNORECASE)),
    ("references", re.compile(r"^(?:\d+\.?\s+)?(?:references|bibliography)\b", re.IGNORECASE)),
]


def detect_section_name(line: str) -> Optional[str]:
    """Identify standard academic section headings from a line of text."""
    cleaned = line.strip()
    if (
        not cleaned
        or len(cleaned) > 75
        or cleaned.endswith((".", ",", ";", ":"))
        or not (cleaned[0].isupper() or cleaned[0].isdigit())
    ):
        return None
    # Ignore numbered bibliography entries or figure/table captions
    if re.match(r"^(?:Table|Figure|Fig\.?)\s+\d+", cleaned, re.IGNORECASE):
        return None
    for section_name, pattern in _SECTION_PATTERNS:
        if pattern.match(cleaned):
            return section_name
    return None


def split_text_by_pages(text: str):
    """
    Split extracted PDF text using page markers.
    """
    pattern = r"--- Page (\d+) ---"
    parts = re.split(pattern, text)
    pages = []

    for i in range(1, len(parts), 2):
        page_number = int(parts[i])
        page_text = parts[i + 1].strip()
        if page_text:
            pages.append({
                "page_number": page_number,
                "text": page_text,
            })

    return pages


def _split_prose_cleanly(
    text: str,
    chunk_size: int,
    overlap: int,
) -> list[str]:
    """Split prose on sentence/newline/word boundaries without mid-word cuts."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    pieces: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer paragraph, newline, sentence, then space boundary
            window = text[start:end]
            cut = -1
            for sep in ("\n\n", "\n", ". ", "; ", " "):
                pos = window.rfind(sep)
                if pos >= int(chunk_size * 0.45):
                    cut = pos + len(sep)
                    break
            if cut > 0:
                end = start + cut

        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)

        if end >= text_len:
            break
        next_start = max(start + 1, end - overlap)
        # Advance to next word boundary when overlapping
        if next_start > 0 and next_start < text_len and not text[next_start - 1].isspace():
            space_idx = text.find(" ", next_start)
            if space_idx != -1 and space_idx < end:
                next_start = space_idx + 1
        start = next_start

    return pieces


def _split_table_preserving_header(
    table_block: str,
    max_len: int,
) -> list[str]:
    """Keep a Markdown table together or repeat its header on splits."""
    if len(table_block) <= max_len:
        return [table_block]

    lines = table_block.splitlines()
    if len(lines) <= 4:
        return [table_block]

    # First 3 lines typically: [Table - Page N], | header |, | --- |
    header_lines = [l for l in lines[:3]]
    header_prefix = "\n".join(header_lines)
    chunks: list[str] = []
    current_lines = list(header_lines)
    current_len = len(header_prefix)

    for row_line in lines[3:]:
        if current_len + len(row_line) + 1 > max_len and len(current_lines) > len(header_lines):
            chunks.append("\n".join(current_lines))
            current_lines = list(header_lines)
            current_len = len(header_prefix)
        current_lines.append(row_line)
        current_len += len(row_line) + 1

    if len(current_lines) > len(header_lines):
        chunks.append("\n".join(current_lines))
    return chunks or [table_block]


def create_chunks(
    text: str,
    paper_id: int,
    chunk_size: int = 1200,
    overlap: int = 200,
):
    """
    Create section-aware, table-preserving overlapping chunks while
    retaining exact page numbers and paper metadata.
    """
    pages = split_text_by_pages(text)
    chunks = []
    chunk_counter = 1
    active_section = "front_matter"

    table_block_pattern = re.compile(
        r"(\[Table - Page \d+\]\n(?:\|[^\n]*\n?)+)",
        flags=re.MULTILINE,
    )

    for page in pages:
        page_number = page["page_number"]
        page_text = page["text"]

        # Separate extracted table blocks from prose so tables stay intact
        segments = table_block_pattern.split(page_text)
        for seg in segments:
            seg = seg.strip()
            if not seg:
                continue

            if seg.startswith("[Table - Page "):
                for table_piece in _split_table_preserving_header(
                    seg, max(chunk_size, 1600)
                ):
                    chunks.append({
                        "chunk_id": f"P{paper_id}_C{chunk_counter}",
                        "paper_id": paper_id,
                        "page_number": page_number,
                        "section": "tables",
                        "has_table": True,
                        "text": table_piece,
                    })
                    chunk_counter += 1
                continue

            # Walk lines to group prose by section transitions on this page
            section_buffers: list[tuple[str, list[str]]] = []
            current_lines: list[str] = []
            for line in seg.splitlines():
                detected = (
                    None
                    if active_section == "references"
                    else detect_section_name(line)
                )
                if detected and detected != active_section:
                    existing_text = "\n".join(current_lines).strip()
                    if existing_text:
                        if len(existing_text) < 80 and not section_buffers:
                            # Keep brief parent heading attached to next section
                            active_section = detected
                        else:
                            section_buffers.append((active_section, current_lines))
                            current_lines = []
                            active_section = detected
                    else:
                        active_section = detected
                current_lines.append(line)
            if current_lines:
                section_buffers.append((active_section, current_lines))

            for section_name, lines in section_buffers:
                section_text = "\n".join(lines).strip()
                if not section_text:
                    continue
                for piece in _split_prose_cleanly(
                    section_text, chunk_size, overlap
                ):
                    chunks.append({
                        "chunk_id": f"P{paper_id}_C{chunk_counter}",
                        "paper_id": paper_id,
                        "page_number": page_number,
                        "section": section_name,
                        "has_table": bool(
                            re.search(r"\bTable\s+\d+\b", piece)
                        ),
                        "text": piece,
                    })
                    chunk_counter += 1

    return chunks
