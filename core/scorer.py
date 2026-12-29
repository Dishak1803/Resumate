"""Deterministic JD match scorer for ResuMate.

Formula (exact, deterministic for identical input):
    score = 0.6 * skill_coverage + 0.4 * semantic_similarity
where:
    skill_coverage       = share (0-100) of JD canonical skills found in the resume
                           using data/skills.json with synonyms
    semantic_similarity  = average (0-100) best cosine similarity per JD requirement
                           across resume lines using all-MiniLM-L6-v2
                           (with automatic offline TF-IDF fallback if unavailable)
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np

from core.schemas import ClaimDraft, RequirementMatch

SKILLS_PATH = Path(__file__).resolve().parent.parent / "data" / "skills.json"

_SPLIT_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_BULLET_PREFIX_RE = re.compile(r"^[\s•●▪◦‣⁃\-–—\*]+")
_HAS_METRIC_RE = re.compile(
    r"(\b\d+(?:\.\d+)?\s*(?:%|x|ms|s|sec|mins?|hrs?|hours?|days?|weeks?|months?|years?|k|m|b|\+)?\b|[$₹€£]\s*\d)",
    re.IGNORECASE,
)
_EMAIL_OR_URL_RE = re.compile(r"(@|https?://|www\.|linkedin\.com|github\.com)", re.IGNORECASE)
_PHONE_RE = re.compile(r"\+?\d[\d\s\-()]{8,}\d")
_VAGUE_VERBS = (
    "worked on",
    "helped",
    "assisted",
    "involved in",
    "responsible for",
    "handled",
    "participated in",
    "contributed to",
    "supported",
    "utilized",
    "leveraged",
    "collaborated",
    "did ",
    "made ",
    "used ",
)
_BUZZWORDS = (
    "synergy",
    "dynamic",
    "innovative",
    "results-driven",
    "passionate",
    "cutting-edge",
    "best practices",
    "efficiently",
    "effectively",
    "seamlessly",
    "robust",
    "scalable",
    "end-to-end",
    "fast-paced",
    "team player",
    "hardworking",
)


@dataclass(frozen=True)
class ScoreResult:
    """Full deterministic JD match result with line-level evidence."""

    score: float
    skill_coverage: float
    semantic_similarity: float
    matched: list[str]
    missing: list[str]
    embedding_backend: str
    requirement_matches: list[RequirementMatch]


@lru_cache(maxsize=1)
def load_skills() -> dict[str, list[str]]:
    """Load canonical skill -> synonym list from data/skills.json."""
    with SKILLS_PATH.open("r", encoding="utf-8") as f:
        raw: dict[str, list[str]] = json.load(f)
    return raw


_AMBIGUOUS_CANONICALS = {"c", "go", "r"}


@lru_cache(maxsize=1)
def _compiled_skill_patterns() -> dict[str, list[re.Pattern[str]]]:
    patterns: dict[str, list[re.Pattern[str]]] = {}
    for canonical, aliases in load_skills().items():
        all_terms = {a.lower() for a in aliases}
        if canonical.lower() not in _AMBIGUOUS_CANONICALS:
            all_terms.add(canonical.lower())
        compiled = [
            re.compile(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", re.IGNORECASE)
            for term in sorted(all_terms, key=len, reverse=True)
            if term.strip()
        ]
        patterns[canonical] = compiled
    return patterns


def extract_skills(text: str) -> list[str]:
    """Return sorted list of canonical skills found in text."""
    if not text or not text.strip():
        return []
    found: list[str] = []
    for canonical, regexes in _compiled_skill_patterns().items():
        if any(rx.search(text) for rx in regexes):
            found.append(canonical)
    return sorted(found)


def split_requirements(jd_text: str) -> list[str]:
    """Split a JD into clean, deduplicated requirement lines for semantic matching."""
    seen: set[str] = set()
    reqs: list[str] = []
    for raw_line in jd_text.splitlines():
        line = _BULLET_PREFIX_RE.sub("", raw_line).strip()
        line = re.sub(r"\s+", " ", line)
        if not line:
            continue
        chunks = _SPLIT_SENTENCE_RE.split(line) if len(line) > 180 else [line]
        for chunk in chunks:
            cleaned = chunk.strip(" :;-–—")
            if len(cleaned) < 18:
                continue
            key = cleaned.lower()
            if key not in seen:
                seen.add(key)
                reqs.append(cleaned)
    if not reqs and jd_text.strip():
        reqs = [re.sub(r"\s+", " ", jd_text).strip()]
    return reqs


def _clean_resume_lines(resume_lines: list[str]) -> list[str]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in resume_lines:
        line = re.sub(r"\s+", " ", _BULLET_PREFIX_RE.sub("", raw)).strip()
        if len(line) < 15:
            continue
        key = line.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(line)
    return cleaned


_SENTENCE_MODEL_CACHE: dict[str, object] = {}


def _get_sentence_model() -> Optional[object]:
    """Lazily load local all-MiniLM-L6-v2 once; return None if disabled or missing."""
    use_st = os.getenv("USE_SENTENCE_TRANSFORMERS", "true").lower() in ("1", "true", "yes")
    if not use_st:
        return None
    model_name = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    if model_name in _SENTENCE_MODEL_CACHE:
        return _SENTENCE_MODEL_CACHE[model_name]
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name)
        _SENTENCE_MODEL_CACHE[model_name] = model
        return model
    except Exception:
        # Cache failure sentinel so subsequent scans stay instant instead of retrying network.
        _SENTENCE_MODEL_CACHE[model_name] = None
        return None


def compute_similarity_matrix(
    jd_reqs: list[str], resume_lines: list[str]
) -> tuple[np.ndarray, str]:
    """Return cosine similarity matrix of shape (len(jd_reqs), len(resume_lines)) and backend name."""
    model = _get_sentence_model()
    if model is not None:
        jd_emb = model.encode(jd_reqs, normalize_embeddings=True, show_progress_bar=False)
        res_emb = model.encode(resume_lines, normalize_embeddings=True, show_progress_bar=False)
        sim = np.matmul(np.asarray(jd_emb, dtype=np.float32), np.asarray(res_emb, dtype=np.float32).T)
        return np.clip(sim, 0.0, 1.0), os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    # Instant, deterministic, zero-network local fallback.
    # Blend word n-grams with char_wb n-grams so variants like "app"/"apps"/"application",
    # "deploy"/"deployment", and minor typos ("frontedn"/"frontend") still match fairly.
    from sklearn.feature_extraction.text import TfidfVectorizer

    corpus = jd_reqs + resume_lines
    n_jd = len(jd_reqs)

    try:
        word_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        word_mat = word_vec.fit_transform(corpus)
        word_sim = (word_mat[:n_jd] @ word_mat[n_jd:].T).toarray().astype(np.float32)
    except ValueError:
        word_sim = np.zeros((n_jd, len(resume_lines)), dtype=np.float32)

    try:
        char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        char_mat = char_vec.fit_transform(corpus)
        char_sim = (char_mat[:n_jd] @ char_mat[n_jd:].T).toarray().astype(np.float32)
    except ValueError:
        char_sim = np.zeros((n_jd, len(resume_lines)), dtype=np.float32)

    sim = 0.55 * word_sim + 0.45 * char_sim
    return np.clip(sim, 0.0, 1.0), "offline-tfidf-fallback"


def score_resume_against_jd(resume_lines: list[str], jd_text: str) -> ScoreResult:
    """Compute exact deterministic JD match score (0-100) and line-level evidence."""
    resume_text = "\n".join(resume_lines)
    jd_skills = extract_skills(jd_text)
    resume_skills_set = set(extract_skills(resume_text))

    matched = sorted(s for s in jd_skills if s in resume_skills_set)
    missing = sorted(s for s in jd_skills if s not in resume_skills_set)

    if jd_skills:
        skill_coverage = round(100.0 * len(matched) / len(jd_skills), 1)
    else:
        skill_coverage = 0.0

    jd_reqs = split_requirements(jd_text)
    res_lines = _clean_resume_lines(resume_lines)

    requirement_matches: list[RequirementMatch] = []
    if jd_reqs and res_lines:
        sim_matrix, backend = compute_similarity_matrix(jd_reqs, res_lines)
        best_indices = np.argmax(sim_matrix, axis=1)
        best_scores = sim_matrix[np.arange(len(jd_reqs)), best_indices]
        semantic_similarity = round(float(np.mean(best_scores)) * 100.0, 1)

        # Surface up to 6 concrete JD requirements paired with the closest resume line.
        for req, idx, sim in zip(jd_reqs[:6], best_indices[:6], best_scores[:6]):
            requirement_matches.append(
                RequirementMatch(
                    requirement=req,
                    best_resume_line=res_lines[int(idx)],
                    similarity=round(float(sim) * 100.0, 1),
                )
            )
    else:
        semantic_similarity = 0.0
        backend = "none"

    final_score = round(0.6 * skill_coverage + 0.4 * semantic_similarity, 1)

    return ScoreResult(
        score=final_score,
        skill_coverage=skill_coverage,
        semantic_similarity=semantic_similarity,
        matched=matched,
        missing=missing,
        embedding_backend=backend,
        requirement_matches=requirement_matches,
    )


def detect_weak_claims_fast(resume_lines: list[str], missing_skills: list[str], limit: int = 3) -> list[ClaimDraft]:
    """Deterministically pick the 3 weakest actual resume bullets with targeted questions.

    Used in Stage 1 so scans show real evidence from the user's resume immediately.
    Stage 2 layers LLM interrogation, rating, and fact-guarded rewriting on top.
    """
    candidates: list[tuple[int, int, str, list[str]]] = []
    for idx, raw in enumerate(resume_lines):
        line = re.sub(r"\s+", " ", _BULLET_PREFIX_RE.sub("", raw)).strip()
        if not (25 <= len(line) <= 260):
            continue
        if _EMAIL_OR_URL_RE.search(line) or _PHONE_RE.search(line):
            continue
        # Skip section headers or colon-ended skill lists.
        if line.endswith(":") or line.count(",") >= 4:
            continue
        # Skip short uppercase headings.
        if line.isupper() and len(line.split()) <= 5:
            continue

        lower = line.lower()
        reasons: list[str] = []
        weakness = 0

        if not _HAS_METRIC_RE.search(line):
            weakness += 3
            reasons.append("no number or measurable outcome")

        hit_verbs = [v.strip() for v in _VAGUE_VERBS if v in lower]
        if hit_verbs:
            weakness += 2
            reasons.append(f'vague phrase "{hit_verbs[0]}"')

        hit_buzz = [b for b in _BUZZWORDS if b in lower]
        if hit_buzz:
            weakness += 2
            reasons.append(f'buzzword "{hit_buzz[0]}"')

        if weakness > 0:
            candidates.append((weakness, -idx, line, reasons))

    # Deterministic: highest weakness score, then earlier bullets in resume order.
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    selected = candidates[:limit]

    # Fallback if a resume is super crisp (still real lines from the resume).
    if not selected:
        for idx, raw in enumerate(resume_lines):
            line = re.sub(r"\s+", " ", _BULLET_PREFIX_RE.sub("", raw)).strip()
            if 25 <= len(line) <= 260 and not _EMAIL_OR_URL_RE.search(line):
                selected.append((1, -idx, line, ["needs concrete scope or metric"]))
            if len(selected) >= limit:
                break

    claims: list[ClaimDraft] = []
    for i, (_, _, line, reasons) in enumerate(selected):
        reason_text = " and ".join(reasons[:2])
        hint_skill = missing_skills[i] if i < len(missing_skills) else None
        if hint_skill:
            question = (
                f'This line has {reason_text}. What did YOU personally build or change here, '
                f'what measurable result happened, and did you use {hint_skill} on it (say no if not)?'
            )
        else:
            question = (
                f'This line has {reason_text}. What specific tool or action did YOU personally own, '
                f'and what concrete result or number came out of it?'
            )
        claims.append(ClaimDraft(text=line, question=question))

    return claims
