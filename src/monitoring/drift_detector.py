"""Data drift detection for monitoring model health in production."""

from __future__ import annotations

from datetime import datetime

import numpy as np
from scipy import stats


class DriftDetector:
    """Detect distribution drift between training and production data."""

    def __init__(self, reference_distribution: dict[str, float]):
        """Initialize with reference (training) sentiment distribution.

        Args:
            reference_distribution: e.g. {"positive": 0.6, "negative": 0.2, "neutral": 0.2}
        """
        self.reference = reference_distribution
        self.history: list[dict] = []

    def check_drift(
        self, current_distribution: dict[str, float], threshold: float = 0.1
    ) -> dict:
        """Compare current distribution against reference using chi-squared test.

        Returns drift report with p-value, drift detected flag, and details.
        """
        labels = sorted(self.reference.keys())
        ref_values = np.array([self.reference[label] for label in labels])
        cur_values = np.array([current_distribution.get(label, 0.0) for label in labels])

        # Normalize
        ref_values = ref_values / ref_values.sum()
        cur_values = cur_values / max(cur_values.sum(), 1e-10)

        # Chi-squared test
        chi2, p_value = stats.chisquare(cur_values, ref_values)

        # Jensen-Shannon divergence
        m = 0.5 * (ref_values + cur_values)
        js_divergence = float(
            0.5 * stats.entropy(ref_values, m) + 0.5 * stats.entropy(cur_values, m)
        )

        drift_detected = p_value < threshold or js_divergence > 0.05

        report = {
            "timestamp": datetime.utcnow().isoformat(),
            "drift_detected": drift_detected,
            "p_value": round(float(p_value), 6),
            "chi2_statistic": round(float(chi2), 6),
            "js_divergence": round(js_divergence, 6),
            "reference_distribution": self.reference,
            "current_distribution": current_distribution,
            "per_class_shift": {
                l: round(float(cur_values[i] - ref_values[i]), 4)
                for i, l in enumerate(labels)
            },
        }

        self.history.append(report)
        return report

    def get_history(self) -> list[dict]:
        """Return all drift check history."""
        return self.history
