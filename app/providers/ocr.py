import re
from zipfile import ZipFile

import pymupdf
import pytesseract
from docx import Document as DocxDocument
from PIL import Image
from pypdf import PdfReader

from app.core.config import get_settings


class TesseractOCRProvider:
    """Local PDF/DOCX text extraction and Tesseract OCR for images/scanned PDF pages."""

    def validate_signature(self, data: bytes, suffix: str) -> bool:
        signatures = {".pdf": b"%PDF-", ".png": b"\x89PNG\r\n\x1a\n",
                      ".jpg": b"\xff\xd8\xff", ".jpeg": b"\xff\xd8\xff", ".docx": b"PK\x03\x04"}
        return suffix in signatures and data.startswith(signatures[suffix])

    def extract_text(self, path: str, file_type: str) -> tuple[str, float]:
        if file_type == ".pdf":
            reader = PdfReader(path)
            if len(reader.pages) > 100:
                raise ValueError("PDF exceeds the 100-page processing limit")
            pages = [page.extract_text() or "" for page in reader.pages]
            used_ocr = any(not page.strip() for page in pages)
            if used_ocr:
                pytesseract.pytesseract.tesseract_cmd = get_settings().tesseract_cmd
                pdf = pymupdf.open(path)
                try:
                    for index, page_text in enumerate(pages):
                        if not page_text.strip():
                            rect = pdf[index].rect
                            if rect.width * rect.height > 10_000_000:
                                raise ValueError("PDF page dimensions exceed the OCR processing limit")
                            pixmap = pdf[index].get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
                            image = Image.frombytes("RGB", [pixmap.width, pixmap.height], pixmap.samples)
                            pages[index] = pytesseract.image_to_string(image)
                finally:
                    pdf.close()
            text = "\n".join(pages).strip()
            if not text:
                raise ValueError("No text could be extracted from this PDF.")
            return text, 0.9 if used_ocr else 0.98
        if file_type == ".docx":
            with ZipFile(path) as archive:
                members = archive.infolist()
                if len(members) > 500 or sum(member.file_size for member in members) > 100 * 1024 * 1024:
                    raise ValueError("DOCX archive exceeds processing limits")
            document = DocxDocument(path)
            text = "\n".join(p.text for p in document.paragraphs if p.text.strip())
            if not text:
                raise ValueError("No text was found in the document.")
            return text, 0.98
        pytesseract.pytesseract.tesseract_cmd = get_settings().tesseract_cmd
        with Image.open(path) as image:
            if image.width * image.height > 40_000_000:
                raise ValueError("Image dimensions exceed the OCR processing limit")
            image.verify()
        with Image.open(path) as image:
            if image.width * image.height > 40_000_000:
                raise ValueError("Image dimensions exceed the OCR processing limit")
            data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
        words = [(word, float(conf)) for word, conf in zip(data["text"], data["conf"])
                 if word.strip() and conf not in ("-1", -1)]
        text = " ".join(word for word, _ in words).strip()
        confidence = (sum(score for _, score in words) / len(words) / 100) if words else 0.0
        if not text:
            raise ValueError("No text could be recognized in the image.")
        return text, round(max(0.0, min(1.0, confidence)), 3)

    def classify_document(self, text: str) -> str:
        value = text.lower()
        for kind, terms in {
            "LAB_RESULT": ("laboratory", "lab result", "hemoglobin", "glucose", "cholesterol", "reference range"),
            "PRESCRIPTION": ("prescription", "dosage", "take once", "tablet", "capsule"),
            "MEDICAL_RECORD": ("medical record", "patient history", "diagnosis", "clinical notes"),
            "EXAMINATION": ("examination", "physical exam", "vital signs"),
        }.items():
            if any(term in value for term in terms):
                return kind
        return "ADMINISTRATIVE" if text else "UNKNOWN"

    def extract_structured_data(self, text: str) -> dict:
        dates = re.findall(r"\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})\b", text)
        numeric = re.findall(r"\b[A-Za-z][A-Za-z /-]{1,35}:?\s*[-+]?\d+(?:[.,]\d+)?\s*(?:mg/dL|mmol/L|g/dL|%)?", text)
        return {"dates": dates[:20], "observations": numeric[:100], "requires_human_review": True}


ocr_provider = TesseractOCRProvider()

