"""Data preprocessing pipeline step."""

import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

from src.config.settings import (
    RAW_DATA_FILE,
    DATA_PROCESSED_DIR,
    MODELS_DIR,
    VECTORIZER_PATH,
    LABEL_ENCODER_PATH,
    TFIDF_MAX_FEATURES,
    TFIDF_NGRAM_RANGE,
    TEST_SIZE,
    RANDOM_STATE,
)
from src.data.preprocessing import clean_text
from src.features.text_features import extract_text_features
from src.config.logging_config import setup_logging

logger = setup_logging("preprocess_pipeline")


def run(data_path: str = None) -> dict:
    """Execute the preprocessing pipeline step.

    Loads raw data, cleans text, extracts features, vectorizes,
    and saves train/test splits.
    """
    data_path = data_path or str(RAW_DATA_FILE)
    logger.info(f"Loading data from {data_path}")
    df = pd.read_csv(data_path)
    logger.info(f"Loaded {len(df)} reviews")

    # Clean text
    logger.info("Cleaning text...")
    df["cleaned_text"] = df["review_text"].apply(clean_text)

    # Extract features
    logger.info("Extracting text features...")
    features = extract_text_features(df, text_col="review_text")
    df = pd.concat([df, features], axis=1)

    # Encode labels
    le = LabelEncoder()
    df["sentiment_encoded"] = le.fit_transform(df["sentiment"])

    # TF-IDF vectorization
    logger.info("Vectorizing text with TF-IDF...")
    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        sublinear_tf=True,
    )
    X_tfidf = vectorizer.fit_transform(df["cleaned_text"])

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_tfidf,
        df["sentiment_encoded"].values,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["sentiment_encoded"].values,
    )

    # Save artifacts
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(DATA_PROCESSED_DIR / "processed_reviews.csv", index=False)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(le, LABEL_ENCODER_PATH)
    joblib.dump((X_train, X_test, y_train, y_test), DATA_PROCESSED_DIR / "splits.pkl")

    logger.info(
        f"Preprocessing complete: {X_train.shape[0]} train, "
        f"{X_test.shape[0]} test samples"
    )

    return {
        "total_samples": len(df),
        "train_samples": X_train.shape[0],
        "test_samples": X_test.shape[0],
        "features": X_train.shape[1],
        "classes": list(le.classes_),
    }
