"""Voice helpers for ResuMate: faster-whisper STT and lightweight TTS.

Agreed core signature:
    transcribe(audio_path: str) -> str

Typing always works even if voice dependencies are not installed.
All temporary audio files are deleted immediately after use.
"""

from __future__ import annotations

import io
import os
import tempfile
from pathlib import Path
from typing import Optional

_WHISPER_CACHE: dict[str, object] = {}


class VoiceError(RuntimeError):
    """Raised when transcription or TTS fails due to missing dependency or bad audio."""


def _get_whisper_model():
    model_size = os.getenv("WHISPER_MODEL", "tiny").strip().lower()
    if model_size not in ("tiny", "base", "small"):
        model_size = "tiny"
    if model_size in _WHISPER_CACHE:
        return _WHISPER_CACHE[model_size]
    try:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]
    except ImportError as exc:
        raise VoiceError(
            "faster-whisper is not installed. Run: pip install faster-whisper (or type your answer instead)."
        ) from exc

    try:
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        _WHISPER_CACHE[model_size] = model
        return model
    except Exception as exc:
        raise VoiceError(f"Could not load Whisper model '{model_size}': {exc}") from exc


def transcribe(audio_path: str) -> str:
    """Transcribe an audio file at audio_path to plain text using faster-whisper (tiny/base)."""
    path = Path(audio_path)
    if not path.exists() or path.stat().st_size == 0:
        raise VoiceError("Audio file is missing or empty.")

    model = _get_whisper_model()
    try:
        segments, _info = model.transcribe(str(path), beam_size=1, vad_filter=True)
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        # Short or quiet laptop mic recordings are sometimes clipped by VAD — retry once without it.
        if not text:
            segments, _info = model.transcribe(str(path), beam_size=1, vad_filter=False)
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
    except Exception as exc:
        raise VoiceError(f"Could not transcribe audio: {exc}") from exc

    if not text:
        raise VoiceError("No clear speech was detected in the recording. Please try again or type your answer.")
    return text


def synthesize_speech(text: str) -> tuple[bytes, str]:
    """Convert a recruiter question to audio bytes (prefers offline pyttsx3, then gTTS).

    Returns (audio_bytes, media_type). Raises VoiceError if neither engine is available.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        raise VoiceError("No text provided for speech synthesis.")

    # 1. Offline local TTS via pyttsx3 (zero internet required)
    try:
        import pyttsx3  # type: ignore[import-not-found]

        tmp_path: Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name
            engine = pyttsx3.init()
            engine.setProperty("rate", 170)
            engine.save_to_file(cleaned, tmp_path)
            engine.runAndWait()
            data = Path(tmp_path).read_bytes()
            if data:
                return data, "audio/wav"
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
    except Exception:
        pass

    # 2. Fallback: gTTS (free, cleaner voice, requires internet)
    try:
        from gtts import gTTS  # type: ignore[import-not-found]

        buf = io.BytesIO()
        tts = gTTS(text=cleaned, lang="en")
        tts.write_to_fp(buf)
        data = buf.getvalue()
        if data:
            return data, "audio/mpeg"
    except Exception:
        pass

    raise VoiceError(
        "No TTS engine is installed. Run: pip install pyttsx3 (offline) or pip install gTTS."
    )
