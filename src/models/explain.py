"""Model explainability using SHAP and feature importance."""

from __future__ import annotations

import numpy as np
import shap

from src.config.logging_config import setup_logging

logger = setup_logging("explainer")


def get_feature_importance(model, feature_names: list[str], top_n: int = 20) -> dict:
    """Extract top feature importances from a trained model."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_).mean(axis=0)
    else:
        return {}

    if hasattr(importances, "toarray"):
        importances = importances.toarray().flatten()
    else:
        importances = np.asarray(importances).flatten()

    top_indices = np.argsort(importances)[-top_n:][::-1]
    return {
        feature_names[i]: round(float(importances[i]), 6)
        for i in top_indices
        if i < len(feature_names)
    }


def explain_prediction(model, vectorizer, text_vectorized, class_names: list[str]) -> dict:
    """Generate SHAP explanation for a single prediction."""
    try:
        explainer = shap.LinearExplainer(model, text_vectorized)
        shap_values = explainer.shap_values(text_vectorized)

        feature_names = vectorizer.get_feature_names_out()
        explanation = {}
        for i, cls in enumerate(class_names):
            values = shap_values[i] if isinstance(shap_values, list) else shap_values
            if hasattr(values, "toarray"):
                values = values.toarray()
            vals = np.asarray(values).flatten()
            top_idx = np.argsort(np.abs(vals))[-5:][::-1]
            explanation[cls] = [
                {"feature": feature_names[j], "impact": round(float(vals[j]), 4)}
                for j in top_idx
                if j < len(feature_names)
            ]
        return explanation
    except Exception as e:
        logger.warning(f"SHAP explanation failed: {e}")
        return {}
