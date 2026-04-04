"""Text preprocessing utilities for sentiment analysis."""

import re

import contractions
import nltk
import spacy
from nltk.corpus import stopwords

nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)

_nlp = None
_stopwords = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
    return _nlp


def _get_stopwords():
    global _stopwords
    if _stopwords is None:
        _stopwords = set(stopwords.words("english"))
    return _stopwords


def clean_text(text: str) -> str:
    """Clean and normalize text for NLP processing.

    Steps: expand contractions, lowercase, remove HTML/URLs/special chars,
    remove stopwords, lemmatize with spaCy.
    """
    if not text or not isinstance(text, str):
        return ""

    text = contractions.fix(text)
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    nlp = _get_nlp()
    stop_words = _get_stopwords()
    doc = nlp(text)
    tokens = [
        token.lemma_
        for token in doc
        if token.lemma_ not in stop_words
        and token.is_alpha
        and len(token.lemma_) > 2
    ]
    return " ".join(tokens)


def remove_html_tags(text: str) -> str:
    """Remove HTML tags from text."""
    if not text or not isinstance(text, str):
        return ""
    return re.sub(r"<[^>]+>", " ", text).strip()


def remove_urls(text: str) -> str:
    """Remove URLs from text."""
    if not text or not isinstance(text, str):
        return ""
    return re.sub(r"http\S+|www\.\S+", " ", text).strip()
