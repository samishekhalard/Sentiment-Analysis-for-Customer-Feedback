"""Setup configuration for Customer Sentiment Analysis Platform."""

from setuptools import setup, find_packages

setup(
    name="sentiment-analysis-platform",
    version="1.0.0",
    description="Enterprise-grade NLP system for customer feedback sentiment analysis",
    author="Sami Shekhalard",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "scikit-learn>=1.3.0",
        "xgboost>=2.0.0",
        "nltk>=3.8.0",
        "spacy>=3.6.0",
        "textblob>=0.17.1",
        "pandas>=2.1.0",
        "numpy>=1.24.0",
        "fastapi>=0.103.0",
        "uvicorn>=0.23.0",
        "mlflow>=2.7.0",
        "shap>=0.42.0",
    ],
)
