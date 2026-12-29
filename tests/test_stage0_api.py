"""Smoke tests verifying API contract compatibility across stages."""

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["stage"] >= 1


def test_create_scan_rejects_wrong_file_type():
    res = client.post(
        "/scans",
        files={"resume": ("notes.txt", b"hello", "text/plain")},
        data={
            "jd": "Looking for Python developer.",
            "company": "Example Corp",
            "role": "Backend Engineer",
            "city": "Pune",
        },
    )
    assert res.status_code == 400
    assert "PDF" in res.json()["detail"]


def test_create_scan_rejects_empty_file():
    res = client.post(
        "/scans",
        files={
            "resume": (
                "empty.docx",
                b"",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
        data={
            "jd": "Looking for Python developer.",
            "company": "Example Corp",
            "role": "Backend Engineer",
            "city": "Pune",
        },
    )
    assert res.status_code == 400


def test_company_lens_invalid_id():
    res = client.get("/scans/0/company")
    assert res.status_code == 404


def test_transcribe_rejects_empty_audio():
    res = client.post(
        "/transcribe",
        files={"audio": ("clip.wav", b"", "audio/wav")},
    )
    assert res.status_code == 400
