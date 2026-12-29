"""Resume parser for PDF and DOCX files (in-memory only; never persists uploads).

Features:
- Native PDF extraction (PyMuPDF) and DOCX extraction including tables (python-docx)
- Tesseract OCR fallback when a PDF page has no native text (rendered via PyMuPDF, no Poppler needed)
- Language detection (langdetect if installed, plus script fallback)
- Entity extraction (spaCy en_core_web_sm if installed, plus lightweight regex fallback)
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path

ALLOWED_RESUME_EXTENSIONS = {".pdf", ".docx"}
_BULLET_PREFIX_RE = re.compile(r"^[\s•●▪◦‣⁃\-–—\*]+")
_WHITESPACE_RE = re.compile(r"\s+")
_DATE_RANGE_RE = re.compile(
    r"\b(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+)?20\d{2}\s*(?:[-–—to]+\s*(?:Present|Current|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+20\d{2}|20\d{2}))?",
    re.IGNORECASE,
)
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_SPACY_CACHE: dict[str, object] = {}


class ParseError(ValueError):
    """Raised when a resume file is invalid, unsupported, corrupt, or has no text."""


@dataclass(frozen=True)
class ParsedResume:
    """Extracted resume text, normalized lines, OCR flag, language, and non-PII entities."""

    filename: str
    file_type: str
    text: str
    lines: list[str]
    page_count: int = 1
    used_ocr: bool = False
    language: str = "en"
    entities: dict[str, list[str]] = field(default_factory=dict)


def normalize_lines(raw_text: str) -> list[str]:
    """Split extracted text into clean lines."""
    lines: list[str] = []
    for raw in raw_text.splitlines():
        cleaned = _WHITESPACE_RE.sub(" ", raw).strip()
        cleaned = _BULLET_PREFIX_RE.sub("", cleaned).strip()
        if cleaned:
            lines.append(cleaned)
    return lines


def detect_language(text: str) -> str:
    """Detect primary ISO language code (uses langdetect if installed, else lightweight check)."""
    sample = (text or "").strip()[:2000]
    if not sample:
        return "en"
    if len(_DEVANAGARI_RE.findall(sample)) >= 10:
        return "hi"
    try:
        from langdetect import DetectorFactory, detect  # type: ignore[import-not-found]

        DetectorFactory.seed = 0  # Deterministic
        return str(detect(sample))
    except Exception:
        return "en"


def extract_entities(text: str) -> dict[str, list[str]]:
    """Extract non-sensitive resume entities (ORG, GPE, DATE) using spaCy NER when available."""
    sample = (text or "").strip()[:6000]
    if not sample:
        return {"ORG": [], "GPE": [], "DATE": []}

    nlp = _SPACY_CACHE.get("en_core_web_sm")
    if "en_core_web_sm" not in _SPACY_CACHE:
        try:
            import spacy  # type: ignore[import-not-found]

            nlp = spacy.load("en_core_web_sm")
            _SPACY_CACHE["en_core_web_sm"] = nlp
        except Exception:
            nlp = None
            _SPACY_CACHE["en_core_web_sm"] = None

    if nlp is not None:
        doc = nlp(sample)
        grouped: dict[str, set[str]] = {"ORG": set(), "GPE": set(), "DATE": set()}
        for ent in doc.ents:
            if ent.label_ in grouped:
                val = re.sub(r"\s+", " ", ent.text).strip()
                if 2 <= len(val) <= 60:
                    grouped[ent.label_].add(val)
        return {k: sorted(v)[:12] for k, v in grouped.items()}

    # Instant regex fallback when spaCy model is not installed.
    dates = sorted({re.sub(r"\s+", " ", m.group(0)).strip() for m in _DATE_RANGE_RE.finditer(sample)})
    return {"ORG": [], "GPE": [], "DATE": dates[:12]}


def _ocr_pdf_page(page) -> str:
    """Render one PDF page to PNG bytes in memory and run Tesseract OCR (no Poppler required)."""
    try:
        import pytesseract  # type: ignore[import-not-found]
        from PIL import Image
    except ImportError:
        return ""

    try:
        pix = page.get_pixmap(dpi=200)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        return str(pytesseract.image_to_string(img) or "")
    except Exception:
        return ""


def _extract_pdf(file_bytes: bytes) -> tuple[str, int, bool]:
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise ParseError("PyMuPDF is not installed. Run: pip install PyMuPDF") from exc

    if not file_bytes.lstrip().startswith(b"%PDF"):
        raise ParseError("This file does not appear to be a valid PDF document.")

    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise ParseError(f"Could not open PDF file: {exc}") from exc

    used_ocr = False
    try:
        page_count = len(doc)
        if page_count == 0:
            raise ParseError("The uploaded PDF contains zero pages.")
        pages: list[str] = []
        for page in doc:
            native_text = (page.get_text("text") or "").strip()
            if len(native_text) >= 20:
                pages.append(native_text)
            else:
                ocr_text = _ocr_pdf_page(page).strip()
                if ocr_text:
                    used_ocr = True
                    pages.append(ocr_text)
        return "\n".join(pages), page_count, used_ocr
    finally:
        doc.close()


def _extract_docx(file_bytes: bytes) -> tuple[str, int]:
    try:
        from docx import Document
    except ImportError as exc:
        raise ParseError("python-docx is not installed. Run: pip install python-docx") from exc

    try:
        doc = Document(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ParseError(
            "Could not open DOCX file. Make sure it is a valid Word (.docx) document."
        ) from exc

    parts: list[str] = []
    for para in doc.paragraphs:
        if para.text and para.text.strip():
            parts.append(para.text.strip())

    seen_cells: set[str] = set()
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                cell_text = cell.text.strip()
                if cell_text and cell_text not in seen_cells:
                    seen_cells.add(cell_text)
                    parts.append(cell_text)

    return "\n".join(parts), 1


def parse_resume_bytes(file_bytes: bytes, filename: str) -> ParsedResume:
    """Parse PDF or DOCX bytes strictly in memory with optional OCR, language detection, and NER."""
    safe_name = Path(filename or "resume").name
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_RESUME_EXTENSIONS:
        raise ParseError("Only PDF (.pdf) and DOCX (.docx) resume files are accepted.")

    if not file_bytes:
        raise ParseError("Uploaded resume file is empty.")

    used_ocr = False
    if ext == ".pdf":
        raw_text, page_count, used_ocr = _extract_pdf(file_bytes)
    else:
        raw_text, page_count = _extract_docx(file_bytes)

    lines = normalize_lines(raw_text)
    full_text = "\n".join(lines).strip()

    if len(full_text) < 20:
        raise ParseError(
            "No readable text was found in this resume (even after attempting OCR). "
            "If this is a scanned PDF, install Tesseract OCR + pytesseract, or upload a text-based PDF/DOCX."
        )

    return ParsedResume(
        filename=safe_name,
        file_type=ext.lstrip("."),
        text=full_text,
        lines=lines,
        page_count=page_count,
        used_ocr=used_ocr,
        language=detect_language(full_text),
        entities=extract_entities(full_text),
    )
