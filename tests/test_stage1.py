"""Stage 1 tests: parser, deterministic JD match scorer, weak-claim selector, and API persistence."""

from __future__ import annotations

import io
import os
import tempfile

import fitz
import pytest
from docx import Document
from fastapi.testclient import TestClient

os.environ.setdefault("USE_SENTENCE_TRANSFORMERS", "false")  # Fast deterministic tests

from core.parser import ParseError, parse_resume_bytes
from core.scorer import detect_weak_claims_fast, extract_skills, score_resume_against_jd


def _make_pdf_bytes(lines: list[str]) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    y = 72
    for line in lines:
        page.insert_text((72, y), line, fontsize=11)
        y += 18
    data = doc.tobytes()
    doc.close()
    return data


def _make_docx_bytes(lines: list[str], table_lines: list[str] | None = None) -> bytes:
    doc = Document()
    for line in lines:
        doc.add_paragraph(line)
    if table_lines:
        table = doc.add_table(rows=len(table_lines), cols=1)
        for idx, text in enumerate(table_lines):
            table.cell(idx, 0).text = text
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


SAMPLE_RESUME_LINES = [
    "Disha Demo",
    "Software Engineer with Python, FastAPI, SQL, PostgreSQL, and Git.",
    "Worked on backend REST APIs to improve system performance.",
    "Helped build dynamic dashboards using React and SQL for stakeholders.",
    "Built a Python ETL pipeline processing 50000 records daily and cut runtime by 40%.",
]

SAMPLE_JD = """
We are hiring a Backend Engineer.
Requirements:
- Strong experience in Python, FastAPI, PostgreSQL, and REST APIs.
- Containerization with Docker and deployment via Kubernetes (k8s).
- CI/CD pipelines using GitHub Actions.
- Automated testing with Pytest.
"""


# --- Parser tests ---


def test_parse_pdf_in_memory():
    pdf = _make_pdf_bytes(SAMPLE_RESUME_LINES)
    parsed = parse_resume_bytes(pdf, "resume.pdf")
    assert parsed.file_type == "pdf"
    assert parsed.page_count == 1
    assert any("FastAPI" in line for line in parsed.lines)


def test_parse_docx_including_tables():
    docx = _make_docx_bytes(SAMPLE_RESUME_LINES[:3], table_lines=["Docker and Kubernetes skills"])
    parsed = parse_resume_bytes(docx, "resume.docx")
    assert parsed.file_type == "docx"
    assert "Docker and Kubernetes skills" in parsed.text


def test_parse_rejects_wrong_extension():
    with pytest.raises(ParseError, match="Only PDF"):
        parse_resume_bytes(b"hello world", "notes.txt")


def test_parse_rejects_empty_file():
    with pytest.raises(ParseError, match="empty"):
        parse_resume_bytes(b"", "resume.pdf")


def test_parse_rejects_blank_scanned_pdf():
    blank_pdf = _make_pdf_bytes([])
    with pytest.raises(ParseError, match="No readable text"):
        parse_resume_bytes(blank_pdf, "scanned.pdf")


# --- Scorer tests ---


def test_extract_skills_synonyms_and_no_false_positives():
    text = (
        "Used JS, Postgres, k8s, C++, and CI/CD. "
        "I want to go to the rest of the meeting in Java."
    )
    skills = extract_skills(text)
    assert "JavaScript" in skills
    assert "PostgreSQL" in skills
    assert "Kubernetes" in skills
    assert "C++" in skills
    assert "CI/CD" in skills
    assert "Java" in skills
    # Common English words must NOT trigger false matches.
    assert "Go" not in skills
    assert "REST API" not in skills


def test_java_does_not_match_javascript_alone():
    skills = extract_skills("Built frontend apps with JavaScript and TypeScript.")
    assert "JavaScript" in skills
    assert "TypeScript" in skills
    assert "Java" not in skills


def test_score_formula_and_determinism():
    r1 = score_resume_against_jd(SAMPLE_RESUME_LINES, SAMPLE_JD)
    r2 = score_resume_against_jd(SAMPLE_RESUME_LINES, SAMPLE_JD)
    assert r1 == r2
    assert r1.score == round(0.6 * r1.skill_coverage + 0.4 * r1.semantic_similarity, 1)
    assert {"Python", "FastAPI", "PostgreSQL", "REST API"}.issubset(set(r1.matched))
    assert {"Docker", "Kubernetes", "CI/CD", "GitHub Actions", "Pytest"}.issubset(set(r1.missing))
    assert len(r1.requirement_matches) > 0


def test_detect_weak_claims_prioritizes_unquantified_vague_bullets():
    claims = detect_weak_claims_fast(SAMPLE_RESUME_LINES, ["Docker", "Kubernetes"], limit=3)
    assert len(claims) >= 2
    # "Helped build dynamic..." scores highest weakness: no number (+3) + vague verb (+2) + buzzword (+2).
    assert "Helped build dynamic dashboards" in claims[0].text
    assert "Docker" in claims[0].question
    assert "Worked on backend REST APIs" in claims[1].text


# --- API + SQLite integration tests ---


def test_api_scan_persists_and_reloads(monkeypatch):
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = os.path.join(tmpdir, "test_resumate.db")
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker

        import api.main as api_main
        from db import database as db_mod

        test_engine = create_engine(
            f"sqlite:///{db_file}", connect_args={"check_same_thread": False}, future=True
        )
        TestSession = sessionmaker(bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False)
        monkeypatch.setattr(db_mod, "engine", test_engine)
        monkeypatch.setattr(db_mod, "SessionLocal", TestSession)
        db_mod.init_db()

        def override_get_db():
            s = TestSession()
            try:
                yield s
            finally:
                s.close()

        api_main.app.dependency_overrides[db_mod.get_db] = override_get_db
        try:
            client = TestClient(api_main.app)

            pdf_bytes = _make_pdf_bytes(SAMPLE_RESUME_LINES)
            res = client.post(
                "/scans",
                files={"resume": ("candidate.pdf", pdf_bytes, "application/pdf")},
                data={
                    "jd": SAMPLE_JD,
                    "company": "Razorpay",
                    "role": "Backend Engineer",
                    "city": "Bengaluru",
                },
            )
            assert res.status_code == 200
            body = res.json()
            assert body["is_dummy"] is False
            assert body["company"] == "Razorpay"
            assert body["scan_id"] == 1
            assert 0 <= body["score"] <= 100
            assert "Python" in body["matched"]
            assert "Docker" in body["missing"]
            assert len(body["claims"]) >= 2

            # Reload persisted scan.
            get_res = client.get(f"/scans/{body['scan_id']}")
            assert get_res.status_code == 200
            assert get_res.json()["score"] == body["score"]

            # List scans for sidebar history.
            list_res = client.get("/scans")
            assert list_res.status_code == 200
            history = list_res.json()
            assert len(history) == 1
            assert history[0]["scan_id"] == body["scan_id"]
            assert history[0]["company"] == "Razorpay"

            # Company endpoint uses real company & city from DB.
            comp_res = client.get(f"/scans/{body['scan_id']}/company")
            assert comp_res.status_code == 200
            assert "Razorpay" in comp_res.json()["map_link"]
            assert "Bengaluru" in comp_res.json()["map_link"]

            # Wrong file type rejected cleanly.
            bad_res = client.post(
                "/scans",
                files={"resume": ("bad.txt", b"text", "text/plain")},
                data={
                    "jd": SAMPLE_JD,
                    "company": "Razorpay",
                    "role": "Backend Engineer",
                    "city": "Bengaluru",
                },
            )
            assert bad_res.status_code == 400
            assert "PDF" in bad_res.json()["detail"]

            # Report placeholder returns valid PDF.
            rep_res = client.get(f"/scans/{body['scan_id']}/report")
            assert rep_res.status_code == 200
            assert rep_res.headers["content-type"] == "application/pdf"
            assert rep_res.content.startswith(b"%PDF-1.4")
        finally:
            api_main.app.dependency_overrides.clear()
            test_engine.dispose()
