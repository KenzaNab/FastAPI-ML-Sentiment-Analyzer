import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.services.model_service import model_service

model_service.load_or_train()
client = TestClient(app)


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_analyze_positive():
    res = client.post("/api/sentiment/analyze", json={"text": "I love this amazing product!"})
    assert res.status_code == 200
    data = res.json()
    assert data["sentiment"] in ["positive", "negative", "neutral"]
    assert 0 <= data["confidence"] <= 1
    assert "scores" in data


def test_analyze_empty_text():
    res = client.post("/api/sentiment/analyze", json={"text": "  "})
    assert res.status_code == 400


def test_batch_analyze():
    res = client.post("/api/sentiment/batch", json={
        "texts": ["Great!", "Terrible!", "It's okay"]
    })
    assert res.status_code == 200
    data = res.json()
    assert data["total"] == 3
    assert len(data["results"]) == 3
    assert data["positive_count"] + data["negative_count"] + data["neutral_count"] == 3


def test_batch_too_many():
    res = client.post("/api/sentiment/batch", json={"texts": ["text"] * 101})
    assert res.status_code == 400


def test_model_info():
    res = client.get("/api/sentiment/model-info")
    assert res.status_code == 200
    data = res.json()
    assert "model_type" in data
    assert "labels" in data
