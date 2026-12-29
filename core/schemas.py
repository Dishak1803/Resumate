"""Shared Pydantic v2 data contracts agreed upon by Owners A, B, and C.

This module is the single source of truth for:
- API request/response bodies (FastAPI <-> Streamlit UI)
- Core function return types (parser, scorer, interrogator, fact_guard, voice)
- Enumerations for Company Lens classifications and chat workflow steps
"""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


class CompanyType(str, Enum):
    """Supported company categories for Company Lens."""

    PRODUCT = "product"
    SERVICE = "service"
    CONSULTING = "consulting"
    STARTUP = "startup"
    FINTECH = "fintech"
    HEALTHCARE = "healthcare"
    ECOMMERCE = "e-commerce"
    MANUFACTURING = "manufacturing"
    GOVERNMENT = "government"
    RESEARCH = "research"
    OTHER = "other"


class WorkType(str, Enum):
    """Supported work categories for Company Lens."""

    DEVELOPMENT = "development"
    DATA = "data"
    AI = "AI"
    TESTING = "testing"
    CLOUD = "cloud"
    SECURITY = "security"
    SUPPORT = "support"
    OTHER = "other"


class ChatStep(str, Enum):
    """Ordered UI workflow states persisted in Streamlit session state."""

    UPLOAD = "upload"
    SCORE = "score"
    QUESTION = "question"
    FOLLOW_UP = "follow_up"
    REWRITE = "rewrite"
    FINISHED = "finished"


# --- Claims & interrogation models ---


class ClaimDraft(BaseModel):
    """Output item from pick_claims(resume_lines, missing)."""

    text: str = Field(..., min_length=1, description="Exact weak bullet from the resume.")
    question: str = Field(..., min_length=1, description="Recruiter-style question probing this claim.")


class ClaimItem(ClaimDraft):
    """Persisted claim item returned by POST /scans."""

    id: int = Field(..., ge=1)


class AnswerRating(BaseModel):
    """Output of rate_answer(claim, answers). Total < 4 means vague."""

    specificity: int = Field(..., ge=0, le=2)
    ownership: int = Field(..., ge=0, le=2)
    result: int = Field(..., ge=0, le=2)
    total: int = Field(..., ge=0, le=6)
    is_vague: bool
    follow_up_question: Optional[str] = None


class RewriteResult(BaseModel):
    """Output of rewrite(claim, answers) after fact-guard validation."""

    original: str
    rewritten: Optional[str] = None
    error: Optional[str] = None
    passed_fact_guard: bool = False


# --- API response & request schemas ---


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    stage: int = 0
    mode: str = "dummy"


class RequirementMatch(BaseModel):
    """Evidence pairing one JD requirement with the closest line from the resume."""

    requirement: str
    best_resume_line: str
    similarity: float = Field(..., ge=0.0, le=100.0)


class ScanSummary(BaseModel):
    """Lightweight item for the sidebar chat history list."""

    scan_id: int = Field(..., ge=1)
    company: str
    role: str
    city: str
    score: float = Field(..., ge=0.0, le=100.0)
    matched_count: int = 0
    missing_count: int = 0
    created_at: str


class ScanResponse(BaseModel):
    """POST /scans response schema."""

    scan_id: int = Field(..., ge=1)
    score: float = Field(..., ge=0.0, le=100.0, description="JD match score (not ATS score).")
    matched: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    claims: list[ClaimItem] = Field(default_factory=list, max_length=3)
    skill_coverage: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    semantic_similarity: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    embedding_backend: Optional[str] = None
    language: str = "en"
    used_ocr: bool = False
    entities: dict[str, list[str]] = Field(default_factory=dict)
    company: Optional[str] = None
    role: Optional[str] = None
    city: Optional[str] = None
    requirement_matches: list[RequirementMatch] = Field(default_factory=list)
    is_dummy: bool = False


class CompanySource(BaseModel):
    """Cached official source link shown on the company card."""

    title: str
    url: str


class CompanyLensResponse(BaseModel):
    """GET /scans/{id}/company response schema."""

    scan_id: int = Field(..., ge=1)
    company: str
    role: str
    city: str
    type: CompanyType = CompanyType.OTHER
    work_type: WorkType = WorkType.OTHER
    tips: list[str] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list)
    company_requirements: list[str] = Field(default_factory=list)
    hiring_rounds: list[str] = Field(default_factory=list)
    hiring_rounds_source: str = "typical_pattern"  # "web_search" | "typical_pattern"
    sources: list[CompanySource] = Field(default_factory=list)
    map_link: str = ""
    country_tips: list[str] = Field(default_factory=list)
    reliable_source_found: bool = False
    notice: Optional[str] = None
    is_dummy: bool = False


class TranscribeResponse(BaseModel):
    """POST /transcribe response schema."""

    text: str


class TTSRequest(BaseModel):
    """POST /tts request body for spoken recruiter questions."""

    text: str = Field(..., min_length=1, max_length=600)


class InterviewAnalyzeResponse(BaseModel):
    """POST /interview/analyze response with measured voice delivery + content rating."""

    transcript: str
    duration_sec: float
    word_count: int
    wpm: float
    response_time_sec: Optional[float] = None
    filler_count: int
    fillers_found: list[str] = Field(default_factory=list)
    repetition_count: int
    repetitions_found: list[str] = Field(default_factory=list)
    long_pause_count: int
    confidence_score: float = Field(..., ge=0.0, le=100.0)
    coaching_tips: list[str] = Field(default_factory=list)
    rating: Optional[AnswerRating] = None


class AnswerRequest(BaseModel):
    """POST /claims/{id}/answers request body."""

    text: str = Field(..., description="User answer (or empty string if skipped).")
    skipped: bool = False


class AnswerResponse(BaseModel):
    """POST /claims/{id}/answers response schema."""

    claim_id: int = Field(..., ge=1)
    status: Literal["follow_up", "done"]
    follow_up_question: Optional[str] = None
    rating: Optional[AnswerRating] = None
    is_dummy: bool = False


class RewriteResponse(BaseModel):
    """POST /claims/{id}/rewrite response schema."""

    claim_id: int = Field(..., ge=1)
    original: str
    rewritten: Optional[str] = None
    error: Optional[str] = None
    is_dummy: bool = False


class DecisionRequest(BaseModel):
    """POST /claims/{id}/decision request body."""

    accepted: bool


class DecisionResponse(BaseModel):
    """POST /claims/{id}/decision response schema."""

    claim_id: int = Field(..., ge=1)
    accepted: bool
    saved: bool = True


class ChatTurn(BaseModel):
    """Minimal chat history turn passed to POST /chat."""

    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    """POST /chat request body for natural contextual conversation."""

    message: str = Field(..., min_length=1)
    scan_id: Optional[int] = Field(default=None, ge=1)
    history: list[ChatTurn] = Field(default_factory=list)


class ChatResponse(BaseModel):
    """POST /chat response body."""

    reply: str
    backend: str = "local-fallback"
