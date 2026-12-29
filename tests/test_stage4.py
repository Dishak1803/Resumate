"""Stage 4 tests: OCR fallback, language detection, NER, voice cleanup, and branded PDF report."""

from __future__ import annotations

import os
import tempfile

import fitz
import pytest
from fastapi.testclient import TestClient

os.environ["DISABLE_WEB_SEARCH"] = "true"
os.environ["LLM_PROVIDER"] = "ollama"
os.environ["OLLAMA_BASE_URL"] = "http://127.0.0.1:1"
os.environ.setdefault("USE_SENTENCE_TRANSFORMERS", "false")

from core.parser import detect_language, extract_entities, parse_resume_bytes
from core.report import _safe, generate_pdf_report
from core.schemas import CompanyLensResponse, CompanySource, CompanyType, WorkType
from core.voice import VoiceError, transcribe


def _make_blank_pdf() -> bytes:
    doc = fitz.open()
    doc.new_page()
    data = doc.tobytes()
    doc.close()
    return data


def test_detect_language_english_and_hindi_script():
    assert detect_language("Experienced Python backend engineer building FastAPI microservices.") == "en"
    assert detect_language("मैंने पायथन और एसक्यूएल का उपयोग करके बैकएंड एपीआई बनाए।") == "hi"


def test_extract_entities_fallback_finds_dates():
    ents = extract_entities("Worked at Acme Corp from Jan 2022 - Present building Python APIs.")
    assert "DATE" in ents
    assert any("2022" in d for d in ents["DATE"])


def test_ocr_fallback_invoked_for_scanned_pdf(monkeypatch):
    monkeypatch.setattr(
        "core.parser._ocr_pdf_page",
        lambda page: "Scanned resume line: Built Python FastAPI APIs and PostgreSQL pipelines.",
    )
    parsed = parse_resume_bytes(_make_blank_pdf(), "scanned_resume.pdf")
    assert parsed.used_ocr is True
    assert "FastAPI" in parsed.text


def test_voice_transcribe_missing_file_raises_voice_error():
    with pytest.raises(VoiceError, match="missing or empty"):
        transcribe("C:/nonexistent/audio_clip.wav")


def test_transcribe_api_uses_transcribe_and_deletes_temp_file(monkeypatch):
    captured = {"path": None}

    def fake_transcribe(path: str) -> str:
        captured["path"] = path
        assert os.path.exists(path)
        return "I reduced API latency by 40 percent."

    import api.main as api_main

    monkeypatch.setattr(api_main, "transcribe", fake_transcribe)
    client = TestClient(api_main.app)
    res = client.post(
        "/transcribe",
        files={"audio": ("clip.wav", b"RIFF1234WAVE", "audio/wav")},
    )
    assert res.status_code == 200
    assert res.json()["text"] == "I reduced API latency by 40 percent."
    # Temp audio file MUST be deleted immediately after transcription!
    assert captured["path"] is not None
    assert not os.path.exists(captured["path"])


def test_unicode_sanitization_for_fpdf2():
    cleaned = _safe("“Before” — ₹500 • Accepted ✅")
    assert "INR 500" in cleaned
    assert "[ACCEPTED]" in cleaned
    cleaned.encode("latin-1")  # Must not raise


def test_generate_pdf_report_with_company_card():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = os.path.join(tmpdir, "stage4.db")
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker

        from db import database as db_mod
        from db.models import Claim, Rewrite, Scan

        eng = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False}, future=True)
        Session = sessionmaker(bind=eng, expire_on_commit=False)
        db_mod.Base.metadata.create_all(bind=eng)
        try:
            with Session() as s:
                scan = Scan(
                    company="Stripe",
                    role="Backend Engineer",
                    city="Bengaluru",
                    jd_text="Python FastAPI Docker",
                    resume_text="Built Python FastAPI services.",
                    language="en",
                    score=76.4,
                    skill_coverage=66.7,
                    semantic_similarity=91.0,
                    embedding_backend="offline-tfidf-fallback",
                    matched_json='["Python", "FastAPI"]',
                    missing_json='["Docker"]',
                )
                s.add(scan)
                s.flush()
                claim = Claim(scan_id=scan.id, text="Worked on APIs.", question="Which API?", status="accepted")
                s.add(claim)
                s.flush()
                s.add(Rewrite(claim_id=claim.id, original="Worked on APIs.", rewritten="Built FastAPI billing APIs — cut latency 30% ✅", accepted=True))
                s.commit()
                s.refresh(scan)

                card = CompanyLensResponse(
                    scan_id=scan.id,
                    company="Stripe",
                    role="Backend Engineer",
                    city="Bengaluru",
                    type=CompanyType.FINTECH,
                    work_type=WorkType.DEVELOPMENT,
                    tips=["Focus on reliability and idempotency."],
                    questions=["How do you handle payment retries?"],
                    sources=[CompanySource(title="Stripe", url="https://stripe.com")],
                    map_link="https://www.google.com/maps/search/?api=1&query=Stripe+Bengaluru",
                    country_tips=["[India] Keep resume 1-2 pages."],
                    reliable_source_found=True,
                )
                pdf_bytes = generate_pdf_report(scan, company_card=card)
                assert pdf_bytes.startswith(b"%PDF")
                assert len(pdf_bytes) > 300
        finally:
            eng.dispose()
