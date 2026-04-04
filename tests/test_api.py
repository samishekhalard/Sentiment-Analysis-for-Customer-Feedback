"""Tests for the FastAPI REST API."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import app, _state


@pytest.fixture(autouse=True)
def setup_state():
    """Ensure model state is initialized for tests."""
    import time
    _state["start_time"] = time.time()
    from api.main import _load_model
    _load_model()
    yield


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def sample_reviews():
    path = Path(__file__).parent / "fixtures" / "sample_reviews.json"
    with open(path) as f:
        return json.load(f)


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

    def test_positive_fixtures_majority_correct(self, client, sample_reviews):
        """Test that majority of clear positive reviews are classified as positive."""
        if not _state["model"]:
            pytest.skip("Model not trained yet")
        correct = 0
        for review in sample_reviews["positive"]:
            resp = client.post("/api/v1/analyze", json={"text": review})
            if resp.json()["sentiment"] == "positive":
                correct += 1
        assert correct >= 3, f"Only {correct}/5 positive reviews classified correctly"

    def test_negative_fixtures_majority_correct(self, client, sample_reviews):
        """Test that majority of clear negative reviews are classified as negative."""
        if not _state["model"]:
            pytest.skip("Model not trained yet")
        correct = 0
        for review in sample_reviews["negative"]:
            resp = client.post("/api/v1/analyze", json={"text": review})
            if resp.json()["sentiment"] == "negative":
                correct += 1
        assert correct >= 3, f"Only {correct}/5 negative reviews classified correctly"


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


class TestDriftEndpoint:
    def test_drift_returns_200(self, client):
        resp = client.get("/api/v1/monitor/drift")
        assert resp.status_code == 200
        data = resp.json()
        assert "drift_detected" in data
        assert "p_value" in data
        assert "js_divergence" in data
