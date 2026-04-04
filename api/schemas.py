"""Pydantic schemas for the Sentiment Analysis API."""

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, description="Review text to analyze")
    category: Optional[str] = Field(None, description="Product category (optional)")

    model_config = {"json_schema_extra": {"examples": [
        {"text": "Amazing product, exceeded all my expectations!", "category": "Electronics"}
    ]}}


class SentimentScores(BaseModel):
    positive: float
    negative: float
    neutral: float


class AnalyzeResponse(BaseModel):
    sentiment: str
    confidence: float
    scores: SentimentScores
    key_phrases: List[str]
    explanation: str
    processing_time_ms: float


class BatchReview(BaseModel):
    id: str
    text: str
    category: Optional[str] = None


class BatchRequest(BaseModel):
    reviews: List[BatchReview] = Field(..., min_length=1, max_length=1000)


class BatchSummary(BaseModel):
    total: int
    positive: int
    negative: int
    neutral: int


class BatchResponse(BaseModel):
    results: List[dict]
    summary: BatchSummary


class InsightsResponse(BaseModel):
    top_negative_keywords: List[str]
    sentiment_by_category: Dict[str, Dict[str, float]]
    trending_complaints: List[str]
    average_sentiment_score: float


class DriftReport(BaseModel):
    drift_detected: bool
    p_value: float
    js_divergence: float
    reference_distribution: Dict[str, float]
    current_distribution: Dict[str, float]


class ModelInfo(BaseModel):
    model_type: str
    accuracy: float
    f1_macro: float
    training_date: str
    version: str
    features: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    uptime_seconds: float
    version: str
