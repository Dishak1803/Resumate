"""Tests for Live Mock Interview voice delivery analyzer and /interview/analyze endpoint."""

from __future__ import annotations

import os

from fastapi.testclient import TestClient

from core.interview_coach import DeliveryMetrics, compute_delivery_metrics


def test_delivery_metrics_detects_fillers_stutters_and_long_pauses():
    transcript = "Um I I built the the FastAPI backend and uh basically reduced latency by 30 percent."
    # Simulate a 2.4s pause between "and" and "uh"
    word_ts = [
        (0.0, 0.3, "Um"),
        (0.4, 0.6, "I"),
        (0.65, 0.85, "I"),
        (0.9, 1.3, "built"),
        (1.4, 1.6, "the"),
        (1.65, 1.85, "the"),
        (1.9, 2.4, "FastAPI"),
        (2.5, 3.0, "backend"),
        (3.1, 3.3, "and"),
        (5.7, 6.0, "uh"),  # 2.4s gap!
        (6.1, 6.6, "basically"),
        (6.7, 7.2, "reduced"),
        (7.3, 7.8, "latency"),
        (7.9, 8.1, "by"),
        (8.2, 8.5, "30"),
        (8.6, 9.0, "percent"),
    ]
    m = compute_delivery_metrics(
        transcript,
        duration_sec=9.0,
        word_timestamps=word_ts,
        response_time_sec=11.5,
    )
    assert m.filler_count >= 3  # um, uh, basically
    assert m.repetition_count == 2  # I I, the the
    assert m.long_pause_count == 1
    assert m.response_time_sec == 11.5
    assert m.confidence_score < 70.0
    assert len(m.coaching_tips) >= 2


def test_delivery_metrics_rewards_clean_steady_answer():
    transcript = (
        "I personally refactored the PostgreSQL query index on our billing endpoint "
        "and reduced average response time from 600 milliseconds to 180 milliseconds "
        "for over two thousand daily users."
    )
    word_ts = [(i * 0.4, i * 0.4 + 0.35, w) for i, w in enumerate(transcript.split())]
    m = compute_delivery_metrics(
        transcript,
        duration_sec=12.5,
        word_timestamps=word_ts,
        response_time_sec=3.2,
    )
    assert m.filler_count == 0
    assert m.repetition_count == 0
    assert m.long_pause_count == 0
    assert 115 <= m.wpm <= 165
    assert m.confidence_score >= 95.0


def test_interview_analyze_endpoint_cleans_up_temp_audio(monkeypatch):
    captured = {"path": None}

    def fake_analyze(path: str, response_time_sec=None) -> DeliveryMetrics:
        captured["path"] = path
        assert os.path.exists(path)
        return compute_delivery_metrics(
            "I built the FastAPI billing endpoint and cut latency by 35 percent.",
            duration_sec=5.5,
            response_time_sec=response_time_sec,
        )

    import api.main as api_main

    monkeypatch.setattr(api_main, "analyze_audio_answer", fake_analyze)
    client = TestClient(api_main.app)
    res = client.post(
        "/interview/analyze",
        files={"audio": ("answer.wav", b"RIFF1234WAVE", "audio/wav")},
        data={"question": "Tell me about an API you built.", "response_time_sec": "4.2"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["confidence_score"] > 70
    assert body["response_time_sec"] == 4.2
    assert body["rating"] is not None
    assert captured["path"] is not None
    assert not os.path.exists(captured["path"])
