"""Text cleaning and normalization pipeline."""

import re
import unicodedata

import pandas as pd
from loguru import logger


def normalize_unicode(text: str) -> str:
    """Normalize Unicode characters to ASCII-compatible form."""
    text = unicodedata.normalize("NFKD", text)
    return text.encode("ascii", "ignore").decode("ascii")


def remove_html_tags(text: str) -> str:
    """Strip HTML tags from text."""
    return re.sub(r"<[^>]+>", " ", text)


def remove_urls(text: str) -> str:
    """Remove URLs from text."""
    return re.sub(r"https?://\S+|www\.\S+", " ", text)


def remove_extra_whitespace(text: str) -> str:
    """Collapse multiple whitespace into single spaces."""
    return re.sub(r"\s+", " ", text).strip()


def clean_text(text: str) -> str:
    """Apply full cleaning pipeline to a single text string."""
    if not isinstance(text, str) or not text.strip():
        return ""

    text = remove_html_tags(text)
    text = remove_urls(text)
    text = normalize_unicode(text)
    text = remove_extra_whitespace(text)

    return text


def add_sentiment_label(rating: float) -> str:
    """Map numerical rating to sentiment label.

    1-2 -> negative, 3 -> neutral, 4-5 -> positive
    """
    if rating <= 2:
        return "negative"
    elif rating == 3:
        return "neutral"
    else:
        return "positive"


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and enrich a reviews DataFrame.

    Args:
        df: Raw DataFrame with 'text' and optionally 'rating' columns.

    Returns:
        Cleaned DataFrame with 'clean_text' and 'sentiment_label' columns added.
    """
    logger.info(f"Preprocessing {len(df)} rows...")

    result = df.copy()

    # Clean text
    result["clean_text"] = result["text"].apply(clean_text)

    # Remove empty rows after cleaning
    result = result[result["clean_text"].str.len() > 0].reset_index(drop=True)

    # Add sentiment labels from ratings
    if "rating" in result.columns:
        result["sentiment_label"] = result["rating"].apply(add_sentiment_label)

    # Add text length feature
    result["text_length"] = result["clean_text"].str.len()
    result["word_count"] = result["clean_text"].str.split().str.len()

    logger.info(f"Preprocessing complete: {len(result)} rows retained")
    return result
