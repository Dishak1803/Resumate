# ResuMate — Deployment & RAM Budget Guide

Always check your host's **RAM limit** before enabling heavy local ML models.

## 1. RAM Budget by Mode

| Mode | Packages Enabled | Estimated RAM | Fits Free 512 MB Host? |
| --- | --- | --- | --- |
| **Lean Instant Mode (default)** | FastAPI, Streamlit, SQLite, PyMuPDF, python-docx, TF-IDF scorer, `fpdf2`, `ddgs`, `beautifulsoup4` + hosted free LLM API (e.g. Groq) | **~160–240 MB** | **Yes** |
| **Neural Embeddings Mode** | Lean + `sentence-transformers` (`all-MiniLM-L6-v2` CPU) | **~700–950 MB** | No (needs >= 1–2 GB RAM) |
| **Full Local ML Mode** | Neural + `faster-whisper (tiny)` + `spacy (en_core_web_sm)` + `faiss-cpu` | **~1.2–1.8 GB** | No (best on 16 GB HF Spaces or local) |
| **Local Ollama (`phi4-mini`)** | Full + Ollama server running `phi4-mini` | **~3.5–5.5 GB** | Local / dedicated GPU/CPU only |

## 2. Recommended Free Hosting Options

| Host | Free RAM | Best ResuMate Mode |
| --- | --- | --- |
| **Hugging Face Spaces (Docker)** | **16 GB RAM** (2 vCPU) | Neural + `faster-whisper tiny` + `spacy` + `faiss-cpu` |
| **Render (Free Web Service)** | **512 MB RAM** | Lean Instant Mode (`USE_SENTENCE_TRANSFORMERS=false`, free hosted LLM key) |
| **Streamlit Community Cloud** (UI) + **Render** (API) | ~1 GB UI + 512 MB API | Lean Instant Mode with `API_BASE_URL` pointing to Render URL |

## 3. Running Locally with Docker

```powershell
Copy-Item .env.example .env
# Edit .env if adding a free hosted LLM key (LLM_PROVIDER=hosted)
docker compose up --build
```

- FastAPI docs: `http://localhost:8000/docs`
- ResuMate UI: `http://localhost:8501`

## 4. Pre-Deployment Security Checklist

1. Never commit `.env`, API keys, real resumes, or `*.db` files (already blocked in `.gitignore`).
2. Restrict CORS `allow_origins` in `api/main.py` to your deployed Streamlit domain.
3. Keep `DATABASE_URL` on a persistent volume so scan history and `company_cache` survive restarts.
4. Run `pytest -v` and `python -m eval.run_eval --check` before publishing.
5. Note: On free cloud tiers, uploads and audio are never persisted — temp audio is deleted in `finally:`.
