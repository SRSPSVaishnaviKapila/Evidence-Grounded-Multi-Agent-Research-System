import os
import tempfile
import unittest
from pathlib import Path

from app.services.pdf_service import (
    extract_text_from_pdf,
    get_pdf_page_count,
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

    def test_save_extracted_text(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "extracted" / "output.txt"
            sample_content = "--- Page 1 ---\nTest paper content."
            save_extracted_text(sample_content, str(out_path))
            self.assertTrue(out_path.exists())
            with open(out_path, "r", encoding="utf-8") as f:
                saved = f.read()
            self.assertEqual(saved, sample_content)


if __name__ == "__main__":
    unittest.main()

