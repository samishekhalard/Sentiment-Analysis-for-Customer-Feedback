"""Tests for drift detection monitoring."""

import pytest

from src.monitoring.drift_detector import DriftDetector


@pytest.fixture
def detector():
    return DriftDetector({"positive": 0.6, "negative": 0.2, "neutral": 0.2})


class TestDriftDetector:
    def test_same_distribution_no_drift(self, detector):
        report = detector.check_drift({"positive": 0.6, "negative": 0.2, "neutral": 0.2})
        assert report["drift_detected"] is False
        assert report["js_divergence"] < 0.01

    def test_different_distribution_detects_drift(self, detector):
        report = detector.check_drift({"positive": 0.1, "negative": 0.8, "neutral": 0.1})
        assert report["drift_detected"] is True
        assert report["js_divergence"] > 0.01

    def test_report_structure(self, detector):
        report = detector.check_drift({"positive": 0.5, "negative": 0.3, "neutral": 0.2})
        assert "timestamp" in report
        assert "drift_detected" in report
        assert "p_value" in report
        assert "chi2_statistic" in report
        assert "js_divergence" in report
        assert "reference_distribution" in report
        assert "current_distribution" in report
        assert "per_class_shift" in report

    def test_history_tracking(self, detector):
        detector.check_drift({"positive": 0.6, "negative": 0.2, "neutral": 0.2})
        detector.check_drift({"positive": 0.5, "negative": 0.3, "neutral": 0.2})
        assert len(detector.get_history()) == 2

    def test_per_class_shift_values(self, detector):
        report = detector.check_drift({"positive": 0.5, "negative": 0.3, "neutral": 0.2})
        shifts = report["per_class_shift"]
        assert "positive" in shifts
        assert "negative" in shifts
        assert "neutral" in shifts
        assert abs(shifts["positive"] - (-0.1)) < 0.01
        assert abs(shifts["negative"] - 0.1) < 0.01
