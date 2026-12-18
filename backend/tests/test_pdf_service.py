import tempfile
import unittest
from pathlib import Path

from app.services.chunking_service import create_chunks, detect_section_name
from app.services.pdf_service import (
    extract_tables_from_page_layout,
    extract_tables_from_pdf,
    extract_text_from_pdf,
    get_pdf_page_count,
    normalize_extracted_text,
    save_extracted_text,
)


class PDFServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base_dir = Path(__file__).resolve().parent.parent
        cls.sample_pdf = base_dir / "data" / "papers" / "paper_1.pdf"

    def test_get_pdf_page_count_real_pdf(self):
        if not self.sample_pdf.exists():
            self.skipTest(f"Sample PDF not found at {self.sample_pdf}")
        page_count = get_pdf_page_count(str(self.sample_pdf))
        self.assertEqual(page_count, 7)

    def test_extract_text_from_pdf_real_pdf(self):
        if not self.sample_pdf.exists():
            self.skipTest(f"Sample PDF not found at {self.sample_pdf}")
        text = extract_text_from_pdf(str(self.sample_pdf))
        self.assertIn("--- Page 1 ---", text)
        self.assertIn("CheXNet", text)
        self.assertIn("[Table - Page 3]", text)
        self.assertIn("| Pneumonia | 0.633 | 0.713 | 0.7680 |", text)

    def test_extract_tables_from_real_pdf_preserves_rows_and_headers(self):
        if not self.sample_pdf.exists():
            self.skipTest(f"Sample PDF not found at {self.sample_pdf}")
        tables = extract_tables_from_pdf(str(self.sample_pdf))
        self.assertIn(3, tables)
        table_md = tables[3][0]
        self.assertIn("CheXNet (ours)", table_md)
        self.assertIn("0.8094", table_md)
        self.assertIn("0.7680", table_md)

    def test_extract_tables_from_layout_text_synthetic(self):
        layout = (
            "Model       Accuracy    Precision    Recall\n"
            "Model A     92.5%       91.2%        90.8%\n"
            "Model B     95.1%       94.3%        93.7%\n"
        )
        tables = extract_tables_from_page_layout(layout, page_number=4)
        self.assertEqual(len(tables), 1)
        self.assertIn("[Table - Page 4]", tables[0])
        self.assertIn("| Model | Accuracy | Precision | Recall |", tables[0])
        self.assertIn("| Model B | 95.1% | 94.3% | 93.7% |", tables[0])

    def test_normalize_ligatures_and_save_extracted_text(self):
        raw = "Classi\ufb01cation of \ufb02uids\n\n\nNext line   "
        self.assertEqual(
            normalize_extracted_text(raw),
            "Classification of fluids\n\nNext line",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "extracted" / "output.txt"
            sample_content = "--- Page 1 ---\nTest paper content."
            save_extracted_text(sample_content, str(out_path))
            self.assertTrue(out_path.exists())
            with open(out_path, "r", encoding="utf-8") as f:
                saved = f.read()
            self.assertEqual(saved, sample_content)

    def test_section_aware_and_table_preserving_chunking(self):
        doc = (
            "\n--- Page 1 ---\n"
            "Abstract\n"
            "This paper proposes a reliable model.\n"
            "1. Introduction\n"
            "Background motivation.\n"
            "\n--- Page 2 ---\n"
            "4. Results\n"
            "Model B outperformed Model A.\n\n"
            "[Table - Page 2]\n"
            "| Model | Accuracy | F1 |\n"
            "| --- | --- | --- |\n"
            "| Model A | 92.5% | 0.91 |\n"
            "| Model B | 95.1% | 0.94 |\n"
            "\n--- Page 3 ---\n"
            "References\n"
            "[1] Some cited paper about methodology.\n"
        )
        chunks = create_chunks(doc, paper_id=7)
        self.assertTrue(all(c["paper_id"] == 7 for c in chunks))
        table_chunks = [c for c in chunks if c["has_table"]]
        self.assertTrue(table_chunks)
        self.assertEqual(table_chunks[0]["page_number"], 2)
        self.assertIn("| Model B | 95.1% | 0.94 |", table_chunks[0]["text"])
        ref_chunks = [c for c in chunks if c["page_number"] == 3]
        self.assertEqual(ref_chunks[0]["section"], "references")
        self.assertIsNone(detect_section_name("datasets have enabled progress"))


if __name__ == "__main__":
    unittest.main()
