# Lean, fast Python 3.11 container for ResuMate (API or UI service via command override)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Optional lightweight additions that fit comfortably on small free hosts:
RUN pip install fpdf2 beautifulsoup4 ddgs

COPY api/ api/
COPY core/ core/
COPY db/ db/
COPY data/ data/
COPY ui/ ui/
COPY eval/ eval/
COPY .env.example .env

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
