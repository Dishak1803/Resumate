"""Stage 3 tests: Company Lens classification, country tips, RAG retrieval, caching, and JD-only fallback."""

from __future__ import annotations

import os
import tempfile

import fitz
from fastapi.testclient import TestClient

os.environ["DISABLE_WEB_SEARCH"] = "true"  # Deterministic offline tests
os.environ["LLM_PROVIDER"] = "ollama"
os.environ["OLLAMA_BASE_URL"] = "http://127.0.0.1:1"
os.environ.setdefault("USE_SENTENCE_TRANSFORMERS", "false")

from core.company_lens import (
    _is_reliable_url,
    classify_company_and_work,
    rag_retrieve,
    resolve_country,
)
from core.schemas import CompanyType, WorkType


def test_classify_company_and_work_types():
    ct, wt = classify_company_and_work(
        "PayFlow Fintech",
        "ML Engineer",
        "Build LLM and RAG pipelines for payment fraud detection using PyTorch and NLP.",
    )
    assert ct == CompanyType.FINTECH
    assert wt == WorkType.AI

    ct2, wt2 = classify_company_and_work(
        "CloudCore SaaS",
        "DevOps SRE",
        "Manage AWS, Kubernetes, Terraform, and CI/CD infrastructure for our enterprise software platform.",
    )
    assert ct2 == CompanyType.PRODUCT
    assert wt2 == WorkType.CLOUD


def test_resolve_country_returns_tips_and_reliable_sources():
    country, tips, sources = resolve_country("Bengaluru")
    assert country == "India"
    assert len(tips) >= 2
    assert sources and sources[0].url.startswith("https://")

    c_us, tips_us, src_us = resolve_country("Seattle")
    assert c_us == "United States"
    assert tips_us and src_us

    c_global, tips_g, src_g = resolve_country("Mars Colony")
    assert c_global == "Global"
    assert tips_g and src_g


def test_is_reliable_url_filters_aggregators():
    assert _is_reliable_url("https://razorpay.com/about/", "Razorpay") is True
    assert _is_reliable_url("https://en.wikipedia.org/wiki/Razorpay", "Razorpay") is True
    assert _is_reliable_url("https://www.glassdoor.co.in/Reviews/Razorpay", "Razorpay") is False
    assert _is_reliable_url("https://www.indeed.com/cmp/Razorpay", "Razorpay") is False


def test_rag_retrieve_ranks_relevant_chunk_first():
    chunks = [
        "Our cafeteria serves lunch from 12 PM to 2 PM daily.",
        "Backend engineers own PostgreSQL query tuning, FastAPI microservices, and Redis caching.",
        "Annual company retreat happens every winter.",
    ]
    top = rag_retrieve("PostgreSQL FastAPI backend engineering", chunks, top_k=1)
    assert len(top) == 1
    assert "PostgreSQL" in top[0]


def _make_pdf(lines: list[str]) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    y = 72
    for line in lines:
        page.insert_text((72, y), line, fontsize=11)
        y += 18
    out = doc.tobytes()
    doc.close()
    return out


def test_company_lens_endpoint_caches_and_reports_no_reliable_source(monkeypatch):
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = os.path.join(tmpdir, "stage3.db")
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker

        import api.main as api_main
        from db import database as db_mod
        from db.models import CompanyCache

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
            pdf = _make_pdf([
                "Dev Candidate",
                "Built Python FastAPI services and PostgreSQL schemas.",
                "Worked on backend APIs to improve system reliability.",
            ])
            scan_res = client.post(
                "/scans",
                files={"resume": ("dev.pdf", pdf, "application/pdf")},
                data={
                    "jd": "Hiring a QA test engineer with Playwright, Selenium, and Python for our healthcare platform.",
                    "company": "MedCheck Systems",
                    "role": "SDET / Test Engineer",
                    "city": "Pune",
                },
            )
            assert scan_res.status_code == 200
            scan_id = scan_res.json()["scan_id"]

            r1 = client.get(f"/scans/{scan_id}/company")
            assert r1.status_code == 200
            body = r1.json()
            assert body["type"] == "healthcare"
            assert body["work_type"] == "testing"
            assert body["reliable_source_found"] is False
            assert ("No reliable official source" in body["notice"]) or ("ddgs" in body["notice"])
            assert len(body["hiring_rounds"]) >= 3
            assert body["hiring_rounds_source"] == "typical_pattern"
            assert len(body["company_requirements"]) >= 1
            assert body["map_link"].startswith("https://www.google.com/maps/")
            assert "Pune" in body["map_link"]
            assert any("[India]" in t for t in body["country_tips"])
            assert len(body["questions"]) >= 3
            assert len(body["sources"]) >= 1  # Country tip official source link

            # Second call serves from SQLite company_cache (still 1 row).
            r2 = client.get(f"/scans/{scan_id}/company")
            assert r2.status_code == 200
            assert r2.json()["type"] == "healthcare"
            with TestSession() as session:
                assert session.query(CompanyCache).count() == 1
        finally:
            api_main.app.dependency_overrides.clear()
            test_engine.dispose()
