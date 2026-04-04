"""Feature extraction from text data for sentiment analysis."""

import pandas as pd
from textblob import TextBlob


def extract_text_features(df: pd.DataFrame, text_col: str = "review_text") -> pd.DataFrame:
    """Extract numerical features from text data.

    Features: text_length, word_count, exclamation_count,
    question_count, uppercase_ratio, polarity, subjectivity.
    """
    features = pd.DataFrame(index=df.index)
    text = df[text_col].fillna("")

    features["text_length"] = text.str.len()
    features["word_count"] = text.str.split().str.len().fillna(0).astype(int)
    features["exclamation_count"] = text.str.count("!")
    features["question_count"] = text.str.count(r"\?")
    features["uppercase_ratio"] = text.apply(
        lambda t: sum(1 for c in t if c.isupper()) / max(len(t), 1)
    )

    sentiments = text.apply(lambda t: TextBlob(t).sentiment)
    features["polarity"] = sentiments.apply(lambda s: s.polarity)
    features["subjectivity"] = sentiments.apply(lambda s: s.subjectivity)

    return features
