"""Tests for the FastAPI service using TestClient. Uses a fake pipeline
result via monkeypatch to avoid triggering the real BLIP model download
in every test run.
"""
from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_analyze_rejects_bad_extension():
    resp = client.post(
        "/analyze",
        files={"image": ("test.txt", b"not an image", "text/plain")},
    )
    assert resp.status_code == 400


def test_analyze_rejects_empty_file():
    resp = client.post(
        "/analyze",
        files={"image": ("test.jpg", b"", "image/jpeg")},
    )
    assert resp.status_code == 400


def test_feedback_logs_entry(tmp_path, monkeypatch):
    log_path = tmp_path / "feedback.jsonl"
    monkeypatch.setattr("app.main.FEEDBACK_LOG_PATH", str(log_path))

    resp = client.post(
        "/feedback",
        json={"dish_name": "test dish", "rating": 4, "notes": "good enough"},
    )
    assert resp.status_code == 200
    assert log_path.exists()
