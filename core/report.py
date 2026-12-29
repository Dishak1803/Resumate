"""Branded ResuMate PDF report generator using FPDF2.

Includes:
- ResuMate logo & brand styling
- JD match score breakdown (coverage vs semantic similarity)
- Matched & missing skills
- Company Lens summary (when cached/available)
- Before vs After bullet rewrites and decisions
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from core.schemas import CompanyLensResponse
from db.models import Scan

LOGO_PATH = Path(__file__).resolve().parent.parent / "ui" / "assets" / "logo.png"

_UNICODE_REPLACEMENTS = {
    "\u201c": '"',
    "\u201d": '"',
    "\u2018": "'",
    "\u2019": "'",
    "\u2013": "-",
    "\u2014": "-",
    "\u2022": "-",
    "\u00a0": " ",
    "\u2705": "[ACCEPTED]",
    "\u2713": "[OK]",
    "\u2715": "[REJECTED]",
    "\u20b9": "INR ",
    "\u20ac": "EUR ",
    "\u00a3": "GBP ",
}


def _safe(text: str) -> str:
    """Sanitize text for core Latin-1 Helvetica font inside FPDF2."""
    out = str(text or "")
    for src, dst in _UNICODE_REPLACEMENTS.items():
        out = out.replace(src, dst)
    return out.encode("latin-1", "replace").decode("latin-1")


def _build_minimal_pdf(text: str) -> bytes:
    """Zero-dependency fallback if fpdf2 is not installed yet."""
    safe_text = _safe(text).replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 50 750 Td ({safe_text}) Tj ET".encode("latin-1", "replace")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n"
        ),
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        f"5 0 obj << /Length {len(stream)} >> stream\n".encode("ascii")
        + stream
        + b"\nendstream endobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return bytes(out)


def generate_pdf_report(
    scan: Scan,
    company_card: Optional[CompanyLensResponse] = None,
) -> bytes:
    """Render a clean branded PDF report for a scan. Falls back cleanly if fpdf2 isn't installed."""
    try:
        from fpdf import FPDF  # type: ignore[import-not-found]
    except ImportError:
        return _build_minimal_pdf(
            f"ResuMate Report #{scan.id} | {scan.company} - {scan.role} | JD Match Score: {scan.score}/100"
        )

    matched: list[str] = json.loads(scan.matched_json or "[]")
    missing: list[str] = json.loads(scan.missing_json or "[]")

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header with ResuMate logo
    if LOGO_PATH.exists():
        try:
            pdf.image(str(LOGO_PATH), x=14, y=10, w=20)
            pdf.set_xy(38, 12)
        except Exception:
            pdf.set_xy(14, 12)
    else:
        pdf.set_xy(14, 12)

    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(201, 74, 63)  # Coral
    pdf.cell(0, 9, _safe("ResuMate Report"), new_x="LMARGIN", new_y="NEXT")

    pdf.set_x(38 if LOGO_PATH.exists() else 14)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(71, 85, 105)
    pdf.cell(
        0,
        6,
        _safe(
            f"Scan #{scan.id}  |  {scan.company} - {scan.role} ({scan.city})  |  Lang: {scan.language}"
        ),
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(8)

    # Divider line
    pdf.set_draw_color(226, 232, 240)
    pdf.line(14, pdf.get_y(), 196, pdf.get_y())
    pdf.ln(6)

    # Score Summary
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(30, 41, 59)
    pdf.cell(0, 8, _safe("JD Match Score (not ATS score)"), new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "B", 22)
    pdf.set_text_color(201, 74, 63)
    pdf.cell(0, 11, _safe(f"{scan.score:.1f} / 100"), new_x="LMARGIN", new_y="NEXT")

    def _mc(height: float, text: str) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, height, _safe(text))

    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(71, 85, 105)
    _mc(
        6,
        f"Formula: 0.6 x Skill Coverage ({scan.skill_coverage:.1f}%) + "
        f"0.4 x Semantic Similarity ({scan.semantic_similarity:.1f}%)  |  Engine: {scan.embedding_backend}",
    )
    pdf.ln(4)

    # Matched & Missing Skills
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(27, 94, 32)
    pdf.cell(0, 7, _safe(f"Matched Skills ({len(matched)})"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(51, 65, 85)
    _mc(6, ", ".join(matched) if matched else "None detected")
    pdf.ln(2)

    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(201, 74, 63)
    pdf.cell(0, 7, _safe(f"Missing Skills ({len(missing)})"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(51, 65, 85)
    _mc(6, ", ".join(missing) if missing else "All detected JD skills matched!")
    pdf.ln(5)

    # Bullet Rewrites & Decisions
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(30, 41, 59)
    pdf.cell(0, 8, _safe("Weak Claims & Fact-Guarded Rewrites"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)

    for idx, claim in enumerate(scan.claims, start=1):
        latest_rw = claim.rewrites[-1] if claim.rewrites else None
        status_label = claim.status.upper()
        pdf.set_font("Helvetica", "B", 10)
        pdf.set_text_color(74, 111, 165)
        _mc(6, f"Claim #{idx} [{status_label}]")

        pdf.set_font("Helvetica", "", 9.5)
        pdf.set_text_color(71, 85, 105)
        _mc(5.5, f"Before: {claim.text}")

        if latest_rw and latest_rw.rewritten:
            pdf.set_text_color(27, 94, 32)
            _mc(5.5, f"After: {latest_rw.rewritten}")
        elif latest_rw and latest_rw.error:
            pdf.set_text_color(185, 28, 28)
            _mc(5.5, f"Rewrite blocked: {latest_rw.error}")
        pdf.ln(3)

    # Company Lens Section
    if company_card is not None:
        pdf.ln(2)
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_text_color(30, 41, 59)
        pdf.cell(0, 8, _safe("Company Lens"), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(71, 85, 105)
        _mc(6, f"Company type: {company_card.type.value}  |  Work type: {company_card.work_type.value}")
        if company_card.notice:
            _mc(5.5, company_card.notice)
        pdf.ln(2)

        if company_card.hiring_rounds:
            label = "Hiring Rounds (web search):" if company_card.hiring_rounds_source == "web_search" else f"Typical {company_card.type.value} Hiring Rounds:"
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(30, 41, 59)
            pdf.cell(0, 6, _safe(label), new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 9.5)
            pdf.set_text_color(71, 85, 105)
            for rnd in company_card.hiring_rounds:
                _mc(5.5, f"- {rnd}")
            pdf.ln(2)

        if company_card.company_requirements:
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(30, 41, 59)
            pdf.cell(0, 6, _safe("Key Requirements:"), new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 9.5)
            pdf.set_text_color(71, 85, 105)
            for rq in company_card.company_requirements:
                _mc(5.5, f"- {rq}")
            pdf.ln(2)

        if company_card.tips:
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(30, 41, 59)
            pdf.cell(0, 6, _safe("Tips:"), new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 9.5)
            pdf.set_text_color(71, 85, 105)
            for tip in company_card.tips:
                _mc(5.5, f"- {tip}")
            pdf.ln(2)

        if company_card.questions:
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(30, 41, 59)
            pdf.cell(0, 6, _safe("Likely Interview Questions:"), new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 9.5)
            pdf.set_text_color(71, 85, 105)
            for q in company_card.questions:
                _mc(5.5, f"- {q}")
            pdf.ln(2)

        if company_card.country_tips:
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(30, 41, 59)
            pdf.cell(0, 6, _safe("Country Tips:"), new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 9.5)
            pdf.set_text_color(71, 85, 105)
            for ct in company_card.country_tips:
                _mc(5.5, f"- {ct}")
            pdf.ln(2)

        if company_card.map_link:
            pdf.set_font("Helvetica", "", 9)
            pdf.set_text_color(74, 111, 165)
            _mc(5, f"Map link: {company_card.map_link}")

        for src in company_card.sources[:4]:
            pdf.set_font("Helvetica", "", 9)
            pdf.set_text_color(74, 111, 165)
            _mc(5, f"Source: {src.title} - {src.url}")

    pdf.ln(6)
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.set_text_color(100, 116, 139)
    _mc(5, "Generated by ResuMate. Fact-guarded: zero invented numbers or skills.")

    return bytes(pdf.output())
