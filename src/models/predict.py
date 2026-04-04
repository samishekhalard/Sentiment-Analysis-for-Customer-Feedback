"""Prediction utilities for the sentiment analysis model."""

from __future__ import annotations

import time

import joblib
import numpy as np

from src.config.settings import MODEL_PATH, VECTORIZER_PATH, LABEL_ENCODER_PATH
from src.data.preprocessing import clean_text
from src.config.logging_config import setup_logging

logger = setup_logging("predictor")

_model = None
_vectorizer = None
_label_encoder = None


def load_artifacts():
    """Load model, vectorizer, and label encoder from disk."""
    global _model, _vectorizer, _label_encoder
    _model = joblib.load(MODEL_PATH)
    _vectorizer = joblib.load(VECTORIZER_PATH)
    _label_encoder = joblib.load(LABEL_ENCODER_PATH)
    logger.info("Model artifacts loaded successfully")


def predict_sentiment(text: str) -> dict:
    """Predict sentiment for a single text input.

    Returns dict with sentiment label, confidence, class scores,
    and processing time.
    """
    if _model is None:
        load_artifacts()

    start = time.time()

    cleaned = clean_text(text)
    vectorized = _vectorizer.transform([cleaned])

    proba = _model.predict_proba(vectorized)[0]
    pred_idx = np.argmax(proba)
    label = _label_encoder.inverse_transform([pred_idx])[0]

    scores = {
        _label_encoder.inverse_transform([i])[0]: round(float(p), 4)
        for i, p in enumerate(proba)
    }

    processing_ms = round((time.time() - start) * 1000, 1)

    return {
        "sentiment": label,
        "confidence": round(float(proba[pred_idx]), 4),
        "scores": scores,
        "processing_time_ms": processing_ms,
    }


def predict_batch(texts: list[str]) -> list[dict]:
    """Predict sentiment for a batch of texts."""
    return [predict_sentiment(t) for t in texts]
