"""Tests for model training and prediction."""

import os
import tempfile

import joblib
import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder

from src.models.train import get_models, train_model, evaluate_model


@pytest.fixture
def sample_data():
    """Create small sample dataset for testing."""
    texts = [
        "great product love it",
        "amazing quality best ever",
        "wonderful experience happy",
        "terrible awful waste money",
        "horrible broken disappointed",
        "bad quality poor service",
        "okay average nothing special",
        "decent fine acceptable",
        "good nice recommended",
        "excellent fantastic superb",
        "worst ever never again",
        "mediocre standard basic",
    ] * 10

    labels = (
        ["positive"] * 3 + ["negative"] * 3 + ["neutral"] * 2 + ["positive"] * 2
        + ["negative"] + ["neutral"]
    ) * 10

    vectorizer = TfidfVectorizer(max_features=100)
    X = vectorizer.fit_transform(texts)

    le = LabelEncoder()
    y = le.fit_transform(labels)

    return X, y, vectorizer, le


class TestGetModels:
    def test_returns_dict(self):
        models = get_models()
        assert isinstance(models, dict)
        assert len(models) >= 3

    def test_contains_expected_models(self):
        models = get_models()
        assert "LogisticRegression" in models
        assert "RandomForest" in models
        assert "XGBoost" in models


class TestTrainModel:
    def test_trains_successfully(self, sample_data):
        X, y, _, _ = sample_data
        models = get_models()
        model = models["LogisticRegression"]
        trained, train_time = train_model(model, X, y)
        assert trained is not None
        assert train_time > 0

    def test_model_accuracy_above_threshold(self, sample_data):
        X, y, _, _ = sample_data
        models = get_models()
        model = models["LogisticRegression"]
        trained, _ = train_model(model, X, y)
        metrics = evaluate_model(trained, X, y)
        assert metrics["accuracy"] > 0.80

    def test_model_saves_and_loads(self, sample_data):
        X, y, _, _ = sample_data
        models = get_models()
        model = models["LogisticRegression"]
        trained, _ = train_model(model, X, y)

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            joblib.dump(trained, f.name)
            loaded = joblib.load(f.name)
            preds = loaded.predict(X)
            assert len(preds) == X.shape[0]
            os.unlink(f.name)

    def test_prediction_returns_valid_labels(self, sample_data):
        X, y, _, le = sample_data
        models = get_models()
        model = models["LogisticRegression"]
        trained, _ = train_model(model, X, y)
        preds = trained.predict(X)
        valid_labels = set(range(len(le.classes_)))
        assert all(p in valid_labels for p in preds)

    def test_confidence_between_0_and_1(self, sample_data):
        X, y, _, _ = sample_data
        models = get_models()
        model = models["LogisticRegression"]
        trained, _ = train_model(model, X, y)
        proba = trained.predict_proba(X)
        assert np.all(proba >= 0) and np.all(proba <= 1)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)


class TestEvaluateModel:
    def test_returns_expected_metrics(self, sample_data):
        X, y, _, _ = sample_data
        models = get_models()
        model = models["LogisticRegression"]
        trained, _ = train_model(model, X, y)
        metrics = evaluate_model(trained, X, y)
        expected_keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"]
        for key in expected_keys:
            assert key in metrics
            assert 0 <= metrics[key] <= 1
