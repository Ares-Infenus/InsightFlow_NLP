"""Pre-download NLP models for offline use or Docker build."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loguru import logger

from src.config import settings


def main():
    """Download and cache all required models."""
    logger.info("=== Downloading NLP models ===")

    # Sentiment model (HuggingFace)
    logger.info(f"Downloading sentiment model: {settings.sentiment_model}")
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    AutoTokenizer.from_pretrained(settings.sentiment_model)
    AutoModelForSequenceClassification.from_pretrained(settings.sentiment_model)
    logger.info("Sentiment model downloaded.")

    # spaCy NER model
    logger.info(f"Downloading spaCy model: {settings.spacy_model}")
    import spacy

    try:
        spacy.load(settings.spacy_model)
        logger.info("spaCy model already available.")
    except OSError:
        logger.info("spaCy model not found. Install with: python -m spacy download {}")
        import subprocess

        subprocess.run(
            [sys.executable, "-m", "spacy", "download", settings.spacy_model],
            check=True,
        )
        logger.info("spaCy model downloaded.")

    # NLTK data for topic modeling
    logger.info("Downloading NLTK data...")
    import nltk

    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    nltk.download("stopwords", quiet=True)
    logger.info("NLTK data downloaded.")

    logger.info("=== All models downloaded ===")


if __name__ == "__main__":
    main()
