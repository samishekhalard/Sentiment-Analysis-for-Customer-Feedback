"""Model training pipeline step."""

import joblib
import mlflow
import mlflow.sklearn

from src.config.settings import (
    DATA_PROCESSED_DIR,
    MODELS_DIR,
    MODEL_PATH,
    MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT_NAME,
)
from src.models.train import get_models, train_model, evaluate_model
from src.config.logging_config import setup_logging

logger = setup_logging("train_pipeline")


def run() -> dict:
    """Execute the model training pipeline step.

    Trains all models, tracks with MLflow, saves the best.
    """
    logger.info("Loading preprocessed data splits...")
    X_train, X_test, y_train, y_test = joblib.load(
        DATA_PROCESSED_DIR / "splits.pkl"
    )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    models = get_models()
    results = {}
    best_model = None
    best_f1 = 0.0
    best_name = ""

    for name, model in models.items():
        logger.info(f"Training {name}...")
        with mlflow.start_run(run_name=name):
            trained_model, train_time = train_model(model, X_train, y_train)
            metrics = evaluate_model(trained_model, X_test, y_test)
            metrics["train_time_sec"] = round(train_time, 2)

            mlflow.log_params({"model_type": name})
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(trained_model, name)

            results[name] = metrics
            logger.info(
                f"{name}: accuracy={metrics['accuracy']:.4f}, "
                f"f1_macro={metrics['f1_macro']:.4f}, "
                f"time={train_time:.1f}s"
            )

            if metrics["f1_macro"] > best_f1:
                best_f1 = metrics["f1_macro"]
                best_model = trained_model
                best_name = name

    # Save best model
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    logger.info(f"Best model: {best_name} (F1={best_f1:.4f}) saved to {MODEL_PATH}")

    return {"results": results, "best_model": best_name, "best_f1": best_f1}
