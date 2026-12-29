# ResuMate — Architecture & Data Contracts

This document defines the API shapes, function signatures, database tables, and module layout for **ResuMate**.

All code-level data models live in [core/schemas.py](../core/schemas.py).

---

## 1. Module Layout

| Area | Paths | Responsibilities |
| --- | --- | --- |
| **UI & Voice** | `ui/`, `core/voice.py` | Streamlit chat screen, logo & branding, session state steps, company card, before/after view, voice input + editable transcript, spoken questions |
| **Backend & Data** | `api/`, `db/`, `core/parser.py`, `core/scorer.py`, `core/report.py` | FastAPI endpoints, SQLite/SQLAlchemy DB, PDF/DOCX parsing, OCR, spaCy NER, language detection, JD match scorer, web search cache, PDF report, tests, Docker, CI |
| **AI & Evaluation** | `core/llm.py`, `core/interrogator.py`, `core/fact_guard.py`, `eval/` | LLM setup (Ollama / hosted), JSON validation with 1 retry, weak-claim selection, answer rating, rewrite, fact guard, RAG over company pages + question bank, country tips, evaluation |
| **Shared** | `core/schemas.py`, `data/`, `docs/`, `tests/` | Shared Pydantic v2 contracts, `skills.json` synonyms, question bank, tests |

---

## 2. API Endpoints

| Method & Path | Input | Output (`core/schemas.py`) |
| --- | --- | --- |
| `GET /health` | — | `HealthResponse`: `{status, stage, mode}` |
| `POST /scans` | `multipart/form-data`: `resume` (PDF/DOCX), `jd`, `company`, `role`, `city` | `ScanResponse`: `{scan_id, score, matched, missing, claims[{id, text, question}], ...}` |
| `GET /scans/{id}/company` | path `id` | `CompanyLensResponse`: `{scan_id, company, role, city, type, work_type, tips, questions, sources, map_link, country_tips, reliable_source_found, notice}` |
| `POST /transcribe` | `multipart/form-data`: `audio` | `TranscribeResponse`: `{text}` |
| `POST /claims/{id}/answers` | JSON `AnswerRequest`: `{text, skipped}` | `AnswerResponse`: `{claim_id, status: "follow_up" \| "done", follow_up_question, rating}` |
| `POST /claims/{id}/rewrite` | path `id` | `RewriteResponse`: `{claim_id, original, rewritten, error}` |
| `POST /claims/{id}/decision` | JSON `DecisionRequest`: `{accepted: bool}` | `DecisionResponse`: `{claim_id, accepted, saved}` |
| `GET /scans/{id}/report` | path `id` | `application/pdf` binary download |

---

## 3. Core Function Signatures

- `core/voice.py` (A): `transcribe(audio_path: str) -> str`
- `core/interrogator.py` (C):
  - `pick_claims(resume_lines: list[str], missing: list[str]) -> list[ClaimDraft]` (returns 3 claims, each with `text` and `question`)
  - `rate_answer(claim: str, answers: list[str]) -> AnswerRating` (each axis 0–2, `total < 4` => `is_vague = True`, optional `follow_up_question`)
  - `rewrite(claim: str, answers: list[str]) -> RewriteResult` (returns `rewritten` if fact guard passes, otherwise `error`)

---

## 4. Database Tables (created in Stage 1)

1. `scans` — `id`, `company`, `role`, `city`, `jd_text`, `resume_text`, `language`, `entities_json`, `score`, `skill_coverage`, `semantic_similarity`, `matched_json`, `missing_json`, `created_at`
2. `claims` — `id`, `scan_id` (FK), `text`, `question`, `status`, `created_at`
3. `answers` — `id`, `claim_id` (FK), `text`, `skipped`, `specificity`, `ownership`, `result`, `total`, `is_vague`, `created_at`
4. `rewrites` — `id`, `claim_id` (FK), `original`, `rewritten`, `error`, `accepted`, `created_at`
5. `company_cache` — `id`, `company_key`, `role_key`, `city_key`, `payload_json`, `fetched_at`

---

## 5. Git Branch & PR Workflow

1. `main` is always runnable. Never push real resumes, audio files, or `.env`.
2. Create a feature branch per task:
   - Person A: `feat/a-ui-shell`, `feat/a-voice`, ...
   - Person B: `feat/b-parser`, `feat/b-scorer`, ...
   - Person C: `feat/c-interrogator`, `feat/c-fact-guard`, ...
3. Open a Pull Request into `main`; at least 1 teammate reviews before merging.
4. Keep `pytest` passing before merging.
