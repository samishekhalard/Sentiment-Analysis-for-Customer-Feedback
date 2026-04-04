"""Tests for text feature extraction."""

import pandas as pd
import pytest

from src.features.text_features import extract_text_features


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "review_text": [
            "Amazing product! I love it so much!!!",
            "Terrible quality. Waste of money.",
            "It's okay, nothing special.",
            "",
        ]
    })


class TestExtractTextFeatures:
    def test_returns_correct_columns(self, sample_df):
        features = extract_text_features(sample_df)
        expected = [
            "text_length", "word_count", "exclamation_count",
            "question_count", "uppercase_ratio", "polarity", "subjectivity",
        ]
        for col in expected:
            assert col in features.columns, f"Missing column: {col}"

    def test_correct_row_count(self, sample_df):
        features = extract_text_features(sample_df)
        assert len(features) == len(sample_df)

    def test_word_count_positive(self, sample_df):
        features = extract_text_features(sample_df)
        assert features["word_count"].iloc[0] > 0
        assert features["word_count"].iloc[1] > 0

    def test_sentiment_score_range(self, sample_df):
        features = extract_text_features(sample_df)
        assert all(features["polarity"].between(-1, 1))
        assert all(features["subjectivity"].between(0, 1))

    def test_exclamation_count(self, sample_df):
        features = extract_text_features(sample_df)
        assert features["exclamation_count"].iloc[0] == 4
        assert features["exclamation_count"].iloc[1] == 0

    def test_text_length_nonnegative(self, sample_df):
        features = extract_text_features(sample_df)
        assert all(features["text_length"] >= 0)
