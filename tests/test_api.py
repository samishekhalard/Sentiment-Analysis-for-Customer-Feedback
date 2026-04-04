"""Tests for the FastAPI REST API."""

import pytest
from fastapi.testclient import TestClient

from api.main import app, _state


@pytest.fixture(autouse=True)
def setup_state():
    """Ensure model state is initialized for tests."""
    import time
    _state["start_time"] = time.time()
    # Try to load model; tests will skip if not available
    from api.main import _load_model
    _load_model()
    yield


@pytest.fixture
def client():
    return TestClient(app)


class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "version" in data
        assert "uptime_seconds" in data

    def test_health_has_model_status(self, client):
        resp = client.get("/health")
        data = resp.json()
        assert "model_loaded" in data


class TestAnalyzeEndpoint:
    def test_analyze_valid_text(self, client):
        if not _state["model"]:
            pytest.skip("Model not trained yet")
        resp = client.post("/api/v1/analyze", json={"text": "Amazing product, love it!"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["sentiment"] in ["positive", "negative", "neutral"]
        assert 0 <= data["confidence"] <= 1
        assert "scores" in data
        assert "processing_time_ms" in data

    def test_analyze_empty_text_returns_422(self, client):
        resp = client.post("/api/v1/analyze", json={"text": ""})
        assert resp.status_code == 422

    def test_analyze_with_category(self, client):
        if not _state["model"]:
            pytest.skip("Model not trained yet")
        resp = client.post(
            "/api/v1/analyze",
            json={"text": "Terrible quality", "category": "Electronics"},
        )
        assert resp.status_code == 200

    def test_analyze_returns_key_phrases(self, client):
        if not _state["model"]:
            pytest.skip("Model not trained yet")
        resp = client.post("/api/v1/analyze", json={"text": "Great product excellent quality fast delivery"})
        data = resp.json()
        assert "key_phrases" in data
        assert isinstance(data["key_phrases"], list)


class TestBatchEndpoint:
    def test_analyze_batch_valid(self, client):
        if not _state["model"]:
            pytest.skip("Model not trained yet")
        resp = client.post("/api/v1/analyze/batch", json={
            "reviews": [
                {"id": "1", "text": "Great product!"},
                {"id": "2", "text": "Terrible quality."},
            ]
        })
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["results"]) == 2
        assert data["summary"]["total"] == 2


class TestModelInfoEndpoint:
    def test_model_info(self, client):
        if not _state["model"]:
            pytest.skip("Model not trained yet")
        resp = client.get("/api/v1/model/info")
        assert resp.status_code == 200
        data = resp.json()
        assert "model_type" in data
        assert "version" in data


class TestInsightsEndpoint:
    def test_insights_returns_200(self, client):
        resp = client.get("/api/v1/insights")
        assert resp.status_code == 200
        data = resp.json()
        assert "top_negative_keywords" in data
        assert "sentiment_by_category" in data
        assert "average_sentiment_score" in data
