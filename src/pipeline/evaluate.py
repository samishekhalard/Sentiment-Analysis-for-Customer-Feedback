"""Model evaluation pipeline step — generates plots and metrics."""

import matplotlib  # noqa: E402
matplotlib.use("Agg")

import joblib  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc  # noqa: E402
from sklearn.preprocessing import label_binarize  # noqa: E402
from wordcloud import WordCloud  # noqa: E402

from src.config.settings import (  # noqa: E402
    DATA_PROCESSED_DIR,
    MODEL_PATH,
    LABEL_ENCODER_PATH,
    FIGURES_DIR,
)
from src.config.logging_config import setup_logging

logger = setup_logging("evaluate_pipeline")


def run() -> dict:
    """Generate evaluation plots and metrics for the best model."""
    logger.info("Loading model and test data...")
    model = joblib.load(MODEL_PATH)
    le = joblib.load(LABEL_ENCODER_PATH)
    X_train, X_test, y_train, y_test = joblib.load(
        DATA_PROCESSED_DIR / "splits.pkl"
    )
    df = pd.read_csv(DATA_PROCESSED_DIR / "processed_reviews.csv")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    y_pred = model.predict(X_test)
    class_names = list(le.classes_)

    # Classification report
    report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)
    logger.info(f"Classification Report:\n{classification_report(y_test, y_pred, target_names=class_names)}")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # ROC curves
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)
        y_test_bin = label_binarize(y_test, classes=range(len(class_names)))

        fig, ax = plt.subplots(figsize=(8, 6))
        for i, cls in enumerate(class_names):
            fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_proba[:, i])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, label=f"{cls} (AUC={roc_auc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curves (One-vs-Rest)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "roc_curves.png", dpi=150)
        plt.close(fig)

    # Sentiment distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    df["sentiment"].value_counts().plot(kind="bar", color=["#2ecc71", "#95a5a6", "#e74c3c"], ax=ax)
    ax.set_title("Sentiment Distribution")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "sentiment_distribution.png", dpi=150)
    plt.close(fig)

    # Sentiment by category
    if "category" in df.columns:
        fig, ax = plt.subplots(figsize=(10, 6))
        ct = pd.crosstab(df["category"], df["sentiment"], normalize="index")
        ct.plot(kind="bar", stacked=True, color=["#e74c3c", "#95a5a6", "#2ecc71"], ax=ax)
        ax.set_title("Sentiment Distribution by Category")
        ax.set_ylabel("Proportion")
        ax.legend(title="Sentiment")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "sentiment_by_category.png", dpi=150)
        plt.close(fig)

    # Word clouds per sentiment
    for sentiment in class_names:
        subset = df[df["sentiment"] == sentiment]
        if "cleaned_text" in subset.columns and len(subset) > 0:
            text = " ".join(subset["cleaned_text"].dropna().astype(str))
            if text.strip():
                wc = WordCloud(
                    width=800, height=400, background_color="white",
                    colormap="viridis", max_words=100,
                ).generate(text)
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.imshow(wc, interpolation="bilinear")
                ax.axis("off")
                ax.set_title(f"Word Cloud — {sentiment.title()}")
                fig.tight_layout()
                fig.savefig(FIGURES_DIR / f"wordcloud_{sentiment}.png", dpi=150)
                plt.close(fig)

    logger.info(f"Evaluation plots saved to {FIGURES_DIR}")
    return {"classification_report": report}
