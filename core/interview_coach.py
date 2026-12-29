"""Voice-based Live Mock Interview delivery & content analyzer.

Computes strictly measured, deterministic speech metrics from faster-whisper output:
- audio duration & speaking pace (words per minute)
- filler / hesitation word count (um, uh, like, basically, actually, you know, ...)
- stutter / consecutive word repetitions (e.g. "I I built", "the the API")
- long pauses (>= 1.5s) between spoken words/segments
- response latency (seconds from question shown to answer submitted)
- heuristic delivery confidence index (0-100) transparently derived from those metrics
"""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from core.voice import VoiceError, _get_whisper_model

_FILLER_PATTERNS = (
    r"\bum+\b",
    r"\buh+\b",
    r"\berm?\b",
    r"\bah+\b",
    r"\bhmm+\b",
    r"\byou know\b",
    r"\bi mean\b",
    r"\bkind of\b",
    r"\bsort of\b",
    r"\bbasically\b",
    r"\bactually\b",
    r"\bliterally\b",
    r"\blike\b",
)
_FILLER_RE = re.compile("|".join(_FILLER_PATTERNS), re.IGNORECASE)
_WORD_RE = re.compile(r"[a-zA-Z0-9']+")
_PAUSE_THRESHOLD_SEC = 1.5


@dataclass(frozen=True)
class DeliveryMetrics:
    transcript: str
    duration_sec: float
    word_count: int
    wpm: float
    response_time_sec: Optional[float]
    filler_count: int
    fillers_found: list[str]
    repetition_count: int
    repetitions_found: list[str]
    long_pause_count: int
    confidence_score: float
    coaching_tips: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def compute_delivery_metrics(
    transcript: str,
    duration_sec: float,
    *,
    word_timestamps: Optional[list[tuple[float, float, str]]] = None,
    response_time_sec: Optional[float] = None,
) -> DeliveryMetrics:
    """Compute exact, deterministic speech delivery metrics from transcript + timing."""
    clean_text = (transcript or "").strip()
    words = _WORD_RE.findall(clean_text)
    word_count = len(words)

    safe_dur = max(float(duration_sec or 0.0), 0.1)
    wpm = round((word_count / safe_dur) * 60.0, 1) if word_count > 0 else 0.0

    fillers_raw = [m.group(0).lower() for m in _FILLER_RE.finditer(clean_text)]
    filler_count = len(fillers_raw)

    repetitions: list[str] = []
    for i in range(1, len(words)):
        prev_w = words[i - 1].lower()
        curr_w = words[i].lower()
        if prev_w == curr_w and len(prev_w) >= 1:
            repetitions.append(f"{words[i - 1]} {words[i]}")
    repetition_count = len(repetitions)

    # Measure long pauses between consecutive Whisper words or segments.
    long_pause_count = 0
    if word_timestamps and len(word_timestamps) >= 2:
        for i in range(1, len(word_timestamps)):
            prev_end = float(word_timestamps[i - 1][1])
            curr_start = float(word_timestamps[i][0])
            if curr_start - prev_end >= _PAUSE_THRESHOLD_SEC:
                long_pause_count += 1

    # Transparent deterministic delivery confidence score (0-100).
    # Starts at 100 and deducts only for measurable hesitation/pacing signals.
    score = 100.0
    if word_count < 8:
        score -= 22.0
    # Ideal conversational interview pace: 115-165 WPM
    if 0 < wpm < 95:
        score -= min(18.0, (95 - wpm) * 0.4)
    elif wpm > 180:
        score -= min(18.0, (wpm - 180) * 0.35)

    # Filler penalty normalized slightly by length
    filler_penalty = min(28.0, filler_count * 4.5)
    score -= filler_penalty

    # Repetition / stutter penalty
    rep_penalty = min(24.0, repetition_count * 7.0)
    score -= rep_penalty

    # Long pause penalty
    pause_penalty = min(18.0, long_pause_count * 5.0)
    score -= pause_penalty

    # Slow response latency (> 8s before starting to answer)
    if response_time_sec is not None and response_time_sec > 8.0:
        score -= min(12.0, (response_time_sec - 8.0) * 0.8)

    confidence_score = round(max(0.0, min(100.0, score)), 1)

    tips: list[str] = []
    if repetition_count > 0:
        tips.append(
            f"Caught {repetition_count} repeated word(s) ({', '.join(repetitions[:3])}) — pause briefly and take one breath before starting each clause."
        )
    if filler_count >= 2:
        unique_fillers = sorted(set(fillers_raw))[:4]
        tips.append(
            f"You used {filler_count} filler word(s) ({', '.join(unique_fillers)}) — try a silent 1-second pause instead."
        )
    if long_pause_count >= 1:
        tips.append(
            f"Detected {long_pause_count} long pause(s) (≥1.5s) — outline your point as Situation → Action → Result before speaking."
        )
    if 0 < wpm < 100:
        tips.append(f"Pace was slow ({wpm} WPM; target ~120–160 WPM). Practice concise headline-first answers.")
    elif wpm > 175:
        tips.append(f"Pace was fast ({wpm} WPM; target ~120–160 WPM). Slow down slightly on key numbers and tools.")
    if response_time_sec is not None and response_time_sec > 10.0:
        tips.append(f"Response time was {response_time_sec:.1f}s — aim to begin your answer within 3–6 seconds.")
    if word_count < 10:
        tips.append("Answer was very short — aim for 25–60 words with one concrete action and result.")
    if not tips:
        tips.append("Strong, steady delivery — clear pace, minimal fillers, and good flow!")

    return DeliveryMetrics(
        transcript=clean_text,
        duration_sec=round(safe_dur, 2),
        word_count=word_count,
        wpm=wpm,
        response_time_sec=round(response_time_sec, 1) if response_time_sec is not None else None,
        filler_count=filler_count,
        fillers_found=fillers_raw[:10],
        repetition_count=repetition_count,
        repetitions_found=repetitions[:10],
        long_pause_count=long_pause_count,
        confidence_score=confidence_score,
        coaching_tips=tips[:3],
    )


def analyze_audio_answer(
    audio_path: str,
    *,
    response_time_sec: Optional[float] = None,
) -> DeliveryMetrics:
    """Transcribe audio with faster-whisper word timestamps and compute DeliveryMetrics."""
    path = Path(audio_path)
    if not path.exists() or path.stat().st_size == 0:
        raise VoiceError("Audio file is missing or empty.")

    model = _get_whisper_model()
    try:
        segments, info = model.transcribe(
            str(path),
            beam_size=1,
            vad_filter=True,
            word_timestamps=True,
        )
        seg_list = list(segments)
        if not seg_list or not " ".join(s.text.strip() for s in seg_list).strip():
            segments, info = model.transcribe(
                str(path),
                beam_size=1,
                vad_filter=False,
                word_timestamps=True,
            )
            seg_list = list(segments)
    except Exception as exc:
        raise VoiceError(f"Could not analyze voice answer: {exc}") from exc

    transcript = " ".join(s.text.strip() for s in seg_list if s.text.strip()).strip()
    if not transcript:
        raise VoiceError(
            "No clear speech was detected in your answer. Speak closer to the mic for 2–3 seconds and try again."
        )

    duration_sec = float(getattr(info, "duration", 0.0) or 0.0)
    if duration_sec <= 0 and seg_list:
        duration_sec = max(float(s.end) for s in seg_list)

    timestamps: list[tuple[float, float, str]] = []
    for seg in seg_list:
        words = getattr(seg, "words", None)
        if words:
            for w in words:
                timestamps.append((float(w.start), float(w.end), str(w.word)))
        else:
            timestamps.append((float(seg.start), float(seg.end), str(seg.text)))

    return compute_delivery_metrics(
        transcript,
        duration_sec,
        word_timestamps=timestamps,
        response_time_sec=response_time_sec,
    )
