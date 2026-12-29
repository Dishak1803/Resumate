# ResuMate

A fast, free, evidence-grounded recruiter chatbot (Gemini-style UI) that compares your resume against a job description (JD), adapts advice to the company, company type, work type, role, and country, questions weak claims one at a time (text or voice), and rewrites bullets using **only** facts you provide.

> **Core rule:** Never invent a number or a skill. Every number and known skill in a rewrite must appear in the original bullet or your answers.

---

## Build Stages

- [x] **Stage 0:** Repo, folders, agreed formats, dummy APIs
- [x] **Stage 1:** ResuMate branding + logo, PDF/DOCX upload & parsing, `skills.json` (135 skills / 313 synonyms), deterministic JD match score, SQLite DB, Gemini-style chat UI with sidebar history & profile
- [x] **Stage 2:** Natural contextual chat (`core/llm.py` Ollama / hosted API / fast fallback), Pydantic JSON validation (1 retry), prompt-injection data fencing, 3 weak claims, 0–2×3 ratings, max 1 follow-up, skip, deterministic fact guard, before/after rewrites & accept/reject
- [x] **Stage 3:** Company Lens (live official-page search, SQLite cache, FAISS/numpy RAG, question bank, 11 company types & 8 work types, Google Maps link, cited country tips, JD-only fallback)
- [x] **Stage 4:** Voice input (`faster-whisper` + editable transcript), spoken questions (TTS), branded FPDF2 PDF report, Tesseract OCR fallback, spaCy NER, language detection
- [x] **Stage 5:** Evaluation harness, adversarial safety tests, Dockerfile & `docker-compose.yml`, GitHub Actions CI, RAM & deployment guide

## Quick Start (Single Command)

First-time setup only:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

**Run everything (API + UI together):**

```powershell
python run.py
```

*(On Windows you can also double-click `start.bat` — it auto-uses `.venv` and stops both servers on `Ctrl+C`.)*

Run tests & evaluation:

```powershell
pytest -v
python -m eval.run_eval --check
```

## Quick Start (Docker)

```powershell
Copy-Item .env.example .env
docker compose up --build
```

See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for host RAM limits (Render 512 MB vs Hugging Face Spaces 16 GB) and deployment steps.

## Optional Free Upgrades

```powershell
# Branded PDF layout + live web search (fits 512 MB free hosts)
pip install fpdf2 beautifulsoup4 ddgs

# Neural embeddings, FAISS RAG, voice, OCR, NER, language detection (best on 2 GB+ RAM)
pip install sentence-transformers faiss-cpu faster-whisper pyttsx3 langdetect spacy pytesseract
python -m spacy download en_core_web_sm
```

Switch LLM provider anytime in `.env`:
- Local offline: `LLM_PROVIDER=ollama`, `OLLAMA_MODEL=phi4-mini`
- Fast free hosted OpenAI-compatible API: `LLM_PROVIDER=hosted`, `LLM_API_BASE_URL=...`, `LLM_API_KEY=...`, `LLM_MODEL=...`

---

## Evaluation Results

> **Note:** Measured on the included 20-pair **synthetic starter benchmark** ([eval/sample_pairs.json](eval/sample_pairs.json)) with `offline-tfidf-fallback`. Replace with 40–50 anonymized human-rated pairs (2 reviewers rating 1–5 before seeing model scores) in `eval/private/human_pairs.json` and re-run `python -m eval.run_eval --data eval/private/human_pairs.json`.

| Split | n | Combined (0.6×skills + 0.4×sim) | Keyword-only | Similarity-only | Skill Precision | Skill Recall | Skill F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Overall | 20 | **0.9270** | 0.9256 | 0.8119 | 0.9174 | 0.9823 | 0.9487 |
| Test | 8 | **0.9690** | 0.9751 | 0.8232 | 0.9362 | 1.0000 | 0.9670 |

### Adversarial Safety Checks

| Check | Result |
| --- | --- |
| Empty answers handled cleanly | PASS |
| Fake invented numbers/skills blocked (`fact_guard.py`) | **4/4 (100%)** |
| Prompt injection resisted (`score=0.5`, tags escaped, leak blocked) | PASS |

### Observed Failures & Honest Limitations

- **Synonym overlap discovered by eval:** `"js"` inside `"Node.js"` also triggered `JavaScript`; `"GitHub Actions"` also triggered `Git`; generic `"testing"` inside `"testing"` / `"automated testing"` triggered `Testing` even when a JD only listed specific tools like `Pytest` or `Playwright`.
- **Single-token `"Kafka"` label mismatch:** `data/skills.json` maps `"kafka"` to canonical `"Apache Kafka"` (expected by `pair_03` as `"Kafka"`).
- **TF-IDF vs `all-MiniLM-L6-v2`:** TF-IDF is instant and tiny-RAM for free hosting, but misses pure paraphrases that `all-MiniLM-L6-v2` captures.
- **Next real-world step:** Collect 40–50 anonymized resume–JD pairs, run user testing with fresh users, record a short demo video, and push to GitHub so `.github/workflows/ci.yml` runs automatically on every push.

See full output in [eval/RESULTS.md](eval/RESULTS.md).
