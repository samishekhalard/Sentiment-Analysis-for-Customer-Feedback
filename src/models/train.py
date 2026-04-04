"""Model training utilities for sentiment classification."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from src.config.logging_config import setup_logging

logger = setup_logging("model_trainer")


def get_models() -> dict[str, Any]:
    """Return dictionary of models to train."""
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, C=1.0, solver="lbfgs", multi_class="multinomial",
            random_state=42,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=20, random_state=42, n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            random_state=42, eval_metric="mlogloss", verbosity=0,
        ),
        "SVM": SVC(
            kernel="rbf", C=1.0, probability=True, random_state=42,
        ),
    }


def train_model(model: Any, X_train: np.ndarray, y_train: np.ndarray) -> tuple[Any, float]:
    """Train a model and return it with training time."""
    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start
    return model, train_time


def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    num_classes: int = 3,
) -> dict[str, float]:
    """Evaluate model and return metrics dict."""
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted", zero_division=0),
    }

    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X_test)
            metrics["roc_auc_macro"] = roc_auc_score(
                y_test, y_proba, multi_class="ovr", average="macro",
            )
        except ValueError:
            metrics["roc_auc_macro"] = 0.0

    return metrics
