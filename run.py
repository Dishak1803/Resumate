"""Single-command launcher for ResuMate (starts FastAPI backend + Streamlit UI together).

Usage:
    python run.py

Press Ctrl+C to stop both servers cleanly.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
API_URL = "http://127.0.0.1:8000/health"


def _pick_python() -> str:
    """Use the project's .venv Python automatically even if not activated."""
    if VENV_PYTHON.exists() and Path(sys.executable).resolve() != VENV_PYTHON.resolve():
        return str(VENV_PYTHON)
    return sys.executable


def _wait_for_api(timeout: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urlopen(API_URL, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.3)
    return False


def main() -> int:
    py = _pick_python()
    os.chdir(ROOT)

    print("Starting ResuMate API on http://127.0.0.1:8000 ...")
    api_proc = subprocess.Popen(
        [py, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=ROOT,
    )

    try:
        if _wait_for_api():
            print("API is ready! Launching ResuMate UI on http://localhost:8501 ...")
        else:
            print("Warning: API health check did not respond yet; launching UI anyway...")

        ui_proc = subprocess.Popen(
            [py, "-m", "streamlit", "run", "ui/app.py", "--server.port", "8501"],
            cwd=ROOT,
        )
        return ui_proc.wait()
    except KeyboardInterrupt:
        print("\nStopping ResuMate...")
        return 0
    finally:
        for proc in (api_proc,):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
