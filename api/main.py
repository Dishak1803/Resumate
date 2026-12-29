"""ResuMate FastAPI backend (Stage 2: interrogation, rating, fact-guarded rewrite, contextual chat).

Stages 3-4 add Company Lens RAG, voice transcription (faster-whisper), OCR/NER/language detection, and FPDF2 report.
Run with: uvicorn api.main:app --reload
"""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from core.company_lens import build_company_lens
from core.interrogator import chat_reply, pick_claims, rate_answer, rewrite
from core.interview_coach import analyze_audio_answer
from core.llm import active_backend_label
from core.parser import ALLOWED_RESUME_EXTENSIONS, ParseError, parse_resume_bytes
from core.report import generate_pdf_report
from core.schemas import (
    AnswerRequest,
    AnswerResponse,
    ChatRequest,
    ChatResponse,
    ClaimItem,
    CompanyLensResponse,
    DecisionRequest,
    DecisionResponse,
    HealthResponse,
    InterviewAnalyzeResponse,
    RequirementMatch,
    RewriteResponse,
    ScanResponse,
    ScanSummary,
    TTSRequest,
    TranscribeResponse,
)
from core.scorer import score_resume_against_jd
from core.voice import VoiceError, synthesize_speech, transcribe
from db.database import get_db, init_db
from db.models import Answer, Claim, CompanyCache, Rewrite, Scan

load_dotenv()

APP_MODE = os.getenv("APP_MODE", "live")
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".webm", ".flac"}


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="ResuMate API",
    description="Evidence-grounded resume vs JD matcher, recruiter interrogator, and fact-guarded rewriter.",
    version="0.3.0",
    lifespan=lifespan,
)

_cors_origins = [
    o.strip()
    for o in os.getenv("CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501").split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


def _validate_positive_id(resource_name: str, resource_id: int) -> None:
    if resource_id < 1:
        raise HTTPException(
            status_code=404,
            detail=f"{resource_name} with id={resource_id} was not found.",
        )


def _scan_to_response(scan: Scan, *, used_ocr: bool = False) -> ScanResponse:
    matched = json.loads(scan.matched_json or "[]")
    missing = json.loads(scan.missing_json or "[]")
    req_raw = json.loads(scan.requirement_matches_json or "[]")
    entities = json.loads(scan.entities_json or "{}")
    requirement_matches = [RequirementMatch(**item) for item in req_raw]
    claims = [ClaimItem(id=c.id, text=c.text, question=c.question) for c in scan.claims]
    return ScanResponse(
        scan_id=scan.id,
        score=scan.score,
        skill_coverage=scan.skill_coverage,
        semantic_similarity=scan.semantic_similarity,
        matched=matched,
        missing=missing,
        claims=claims,
        embedding_backend=scan.embedding_backend,
        language=scan.language or "en",
        used_ocr=used_ocr,
        entities=entities,
        company=scan.company,
        role=scan.role,
        city=scan.city,
        requirement_matches=requirement_matches,
        is_dummy=False,
    )


def _build_minimal_pdf(text: str) -> bytes:
    """Create a tiny valid PDF-1.4 document with zero extra libraries until Stage 4 FPDF2."""
    safe_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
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


@app.get("/", tags=["system"])
def root() -> dict[str, str]:
    """Friendly landing response pointing users to interactive docs and UI."""
    return {
        "app": "ResuMate API",
        "status": "ok",
        "stage": "4",
        "llm_configured": active_backend_label(),
        "docs": "/docs",
        "health": "/health",
        "ui_command": "streamlit run ui/app.py",
    }


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(status="ok", stage=4, mode=APP_MODE)


@app.post("/chat", response_model=ChatResponse, tags=["chat"])
def chat(payload: ChatRequest, db: Session = Depends(get_db)) -> ChatResponse:
    """Natural contextual chat grounded in the active scan (never invents resume facts)."""
    scan_ctx: dict | None = None
    if payload.scan_id is not None:
        scan = db.get(Scan, payload.scan_id)
        if scan is not None:
            scan_ctx = _scan_to_response(scan).model_dump()

    history_dicts = [turn.model_dump() for turn in payload.history]
    reply_text, backend = chat_reply(payload.message, scan_ctx, history_dicts)
    return ChatResponse(reply=reply_text, backend=backend)


@app.post("/scans", response_model=ScanResponse, tags=["scans"])
async def create_scan(
    resume: UploadFile = File(...),
    jd: str = Form(...),
    company: str = Form(...),
    role: str = Form(...),
    city: str = Form(...),
    db: Session = Depends(get_db),
) -> ScanResponse:
    """Parse PDF/DOCX in memory, compute deterministic JD match score, pick 3 weak claims, save to DB."""
    filename = resume.filename or ""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_RESUME_EXTENSIONS:
        await resume.close()
        raise HTTPException(
            status_code=400,
            detail="Only PDF (.pdf) and DOCX (.docx) resume files are accepted.",
        )

    if not jd.strip() or not company.strip() or not role.strip() or not city.strip():
        await resume.close()
        raise HTTPException(
            status_code=400,
            detail="Company, role, city, and job description are all required.",
        )

    file_bytes = await resume.read()
    await resume.close()

    try:
        parsed = parse_resume_bytes(file_bytes, filename)
    except ParseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        # Never persist raw uploaded bytes.
        del file_bytes

    result = score_resume_against_jd(parsed.lines, jd)
    weak_claims = pick_claims(parsed.lines, result.missing)

    scan = Scan(
        company=company.strip(),
        role=role.strip(),
        city=city.strip(),
        jd_text=jd.strip(),
        resume_text=parsed.text,
        language=parsed.language,
        entities_json=json.dumps(parsed.entities),
        score=result.score,
        skill_coverage=result.skill_coverage,
        semantic_similarity=result.semantic_similarity,
        embedding_backend=result.embedding_backend,
        matched_json=json.dumps(result.matched),
        missing_json=json.dumps(result.missing),
        requirement_matches_json=json.dumps(
            [m.model_dump() for m in result.requirement_matches]
        ),
    )
    db.add(scan)
    db.flush()

    for draft in weak_claims:
        db.add(Claim(scan_id=scan.id, text=draft.text, question=draft.question))

    db.commit()
    db.refresh(scan)
    return _scan_to_response(scan, used_ocr=parsed.used_ocr)


@app.get("/scans", response_model=list[ScanSummary], tags=["scans"])
def list_scans(limit: int = 25, db: Session = Depends(get_db)) -> list[ScanSummary]:
    """Return recent scans newest-first for the sidebar conversation history."""
    safe_limit = max(1, min(limit, 100))
    rows = db.query(Scan).order_by(Scan.created_at.desc(), Scan.id.desc()).limit(safe_limit).all()
    summaries: list[ScanSummary] = []
    for s in rows:
        matched = json.loads(s.matched_json or "[]")
        missing = json.loads(s.missing_json or "[]")
        summaries.append(
            ScanSummary(
                scan_id=s.id,
                company=s.company,
                role=s.role,
                city=s.city,
                score=s.score,
                matched_count=len(matched),
                missing_count=len(missing),
                created_at=s.created_at.strftime("%b %d, %H:%M") if s.created_at else "",
            )
        )
    return summaries


@app.get("/scans/{scan_id}", response_model=ScanResponse, tags=["scans"])
def get_scan(scan_id: int, db: Session = Depends(get_db)) -> ScanResponse:
    """Reload a saved scan (keeps UI resilient on page refresh)."""
    _validate_positive_id("Scan", scan_id)
    scan = db.get(Scan, scan_id)
    if scan is None:
        raise HTTPException(status_code=404, detail=f"Scan {scan_id} not found.")
    return _scan_to_response(scan)


@app.get("/scans/{scan_id}/company", response_model=CompanyLensResponse, tags=["company"])
def get_company_lens(
    scan_id: int,
    refresh: bool = False,
    db: Session = Depends(get_db),
) -> CompanyLensResponse:
    """Return Company Lens card (cached in SQLite; searches official pages + RAG + country tips)."""
    _validate_positive_id("Scan", scan_id)
    scan = db.get(Scan, scan_id)
    if scan is None:
        raise HTTPException(status_code=404, detail=f"Scan {scan_id} not found.")
    return build_company_lens(scan, db, refresh=refresh)


@app.post("/transcribe", response_model=TranscribeResponse, tags=["voice"])
async def transcribe_audio(audio: UploadFile = File(...)) -> TranscribeResponse:
    """Transcribe uploaded audio using faster-whisper and delete the temp file immediately."""
    filename = audio.filename or "recording.wav"
    ext = Path(filename).suffix.lower() or ".wav"
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        await audio.close()
        raise HTTPException(
            status_code=400,
            detail="Unsupported audio format. Please upload WAV, MP3, M4A, OGG, or WEBM.",
        )

    data = await audio.read()
    await audio.close()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        text = transcribe(tmp_path)
        return TranscribeResponse(text=text)
    except VoiceError as exc:
        msg = str(exc)
        print(f"[transcribe error] filename={filename!r} content_type={audio.content_type!r} bytes={len(data)} -> {msg}")
        status_code = 501 if "not installed" in msg.lower() else 400
        raise HTTPException(status_code=status_code, detail=msg) from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


@app.post("/tts", tags=["voice"])
def text_to_speech(payload: TTSRequest) -> Response:
    """Synthesize a spoken recruiter question (offline pyttsx3 or gTTS)."""
    try:
        audio_bytes, media_type = synthesize_speech(payload.text)
        return Response(content=audio_bytes, media_type=media_type)
    except VoiceError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc


@app.post("/interview/analyze", response_model=InterviewAnalyzeResponse, tags=["voice"])
async def analyze_interview_answer(
    audio: UploadFile = File(...),
    question: str = Form(""),
    response_time_sec: float | None = Form(None),
) -> InterviewAnalyzeResponse:
    """Analyze a voice mock-interview answer for pace, fillers, stutters, pauses, latency, and content."""
    filename = audio.filename or "answer.wav"
    ext = Path(filename).suffix.lower() or ".wav"
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        await audio.close()
        raise HTTPException(
            status_code=400,
            detail="Unsupported audio format. Please record or upload WAV, MP3, M4A, OGG, or WEBM.",
        )

    data = await audio.read()
    await audio.close()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        metrics = analyze_audio_answer(tmp_path, response_time_sec=response_time_sec)
        rating = rate_answer(question or "Interview question", [metrics.transcript])
        return InterviewAnalyzeResponse(**metrics.to_dict(), rating=rating)
    except VoiceError as exc:
        msg = str(exc)
        print(f"[interview/analyze error] filename={filename!r} bytes={len(data)} -> {msg}")
        status_code = 501 if "not installed" in msg.lower() else 400
        raise HTTPException(status_code=status_code, detail=msg) from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


@app.post("/claims/{claim_id}/answers", response_model=AnswerResponse, tags=["claims"])
def submit_answer(claim_id: int, payload: AnswerRequest, db: Session = Depends(get_db)) -> AnswerResponse:
    """Rate a candidate's answer (0-2 x 3), persist to SQLite, and allow at most ONE follow-up if vague."""
    _validate_positive_id("Claim", claim_id)
    claim = db.get(Claim, claim_id)
    if claim is None:
        raise HTTPException(status_code=404, detail=f"Claim {claim_id} not found.")

    if payload.skipped:
        db.add(Answer(claim_id=claim_id, text="", skipped=True))
        claim.status = "skipped"
        db.commit()
        return AnswerResponse(
            claim_id=claim_id,
            status="done",
            follow_up_question=None,
            rating=None,
            is_dummy=False,
        )

    cleaned = payload.text.strip()
    if not cleaned:
        raise HTTPException(
            status_code=400,
            detail="Answer cannot be empty unless you choose Skip.",
        )

    prior_answers = [a.text for a in claim.answers if not a.skipped and a.text.strip()]
    all_answers = [*prior_answers, cleaned]
    attempt_number = len(all_answers)

    rating = rate_answer(claim.text, all_answers)

    db.add(
        Answer(
            claim_id=claim_id,
            text=cleaned,
            skipped=False,
            specificity=rating.specificity,
            ownership=rating.ownership,
            result=rating.result,
            total=rating.total,
            is_vague=rating.is_vague,
        )
    )

    # At most ONE follow-up if the first answer is vague (total < 4).
    if rating.is_vague and attempt_number == 1:
        claim.status = "follow_up"
        db.commit()
        return AnswerResponse(
            claim_id=claim_id,
            status="follow_up",
            follow_up_question=rating.follow_up_question,
            rating=rating,
            is_dummy=False,
        )

    claim.status = "done"
    db.commit()
    return AnswerResponse(
        claim_id=claim_id,
        status="done",
        follow_up_question=None,
        rating=rating,
        is_dummy=False,
    )


@app.post("/claims/{claim_id}/rewrite", response_model=RewriteResponse, tags=["claims"])
def rewrite_claim(claim_id: int, db: Session = Depends(get_db)) -> RewriteResponse:
    """Rewrite a claim using ONLY facts from the original bullet + saved user answers, verified by fact_guard."""
    _validate_positive_id("Claim", claim_id)
    claim = db.get(Claim, claim_id)
    if claim is None:
        raise HTTPException(status_code=404, detail=f"Claim {claim_id} not found.")

    answer_texts = [a.text for a in claim.answers if not a.skipped and a.text.strip()]
    result = rewrite(claim.text, answer_texts)

    db.add(
        Rewrite(
            claim_id=claim_id,
            original=result.original,
            rewritten=result.rewritten,
            error=result.error,
        )
    )
    claim.status = "rewritten" if result.rewritten else "rewrite_failed"
    db.commit()

    return RewriteResponse(
        claim_id=claim_id,
        original=result.original,
        rewritten=result.rewritten,
        error=result.error,
        is_dummy=False,
    )


@app.post("/claims/{claim_id}/decision", response_model=DecisionResponse, tags=["claims"])
def save_decision(claim_id: int, payload: DecisionRequest, db: Session = Depends(get_db)) -> DecisionResponse:
    """Persist user accept/reject decision on the latest rewrite for this claim."""
    _validate_positive_id("Claim", claim_id)
    claim = db.get(Claim, claim_id)
    if claim is None:
        raise HTTPException(status_code=404, detail=f"Claim {claim_id} not found.")

    latest_rewrite = (
        db.query(Rewrite)
        .filter(Rewrite.claim_id == claim_id)
        .order_by(Rewrite.id.desc())
        .first()
    )
    if latest_rewrite is None:
        raise HTTPException(
            status_code=400,
            detail="No rewrite exists yet for this claim. Generate a rewrite first.",
        )

    latest_rewrite.accepted = payload.accepted
    claim.status = "accepted" if payload.accepted else "rejected"
    db.commit()
    return DecisionResponse(claim_id=claim_id, accepted=payload.accepted, saved=True)


@app.get("/scans/{scan_id}/report", tags=["report"])
def download_report(scan_id: int, db: Session = Depends(get_db)) -> Response:
    """Generate and download a branded ResuMate PDF report (FPDF2)."""
    _validate_positive_id("Scan", scan_id)
    scan = db.get(Scan, scan_id)
    if scan is None:
        raise HTTPException(status_code=404, detail=f"Scan {scan_id} not found.")

    cached = (
        db.query(CompanyCache)
        .filter_by(
            company_key=scan.company.strip().lower(),
            role_key=scan.role.strip().lower(),
            city_key=scan.city.strip().lower(),
        )
        .order_by(CompanyCache.id.desc())
        .first()
    )
    company_card = None
    if cached is not None:
        try:
            company_card = CompanyLensResponse(**json.loads(cached.payload_json))
        except Exception:
            company_card = None

    pdf_bytes = generate_pdf_report(scan, company_card=company_card)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="resumate-report-{scan.id}.pdf"'},
    )
