"""Download Amazon Reviews dataset from HuggingFace Hub."""

import hashlib
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from loguru import logger

from src.config import settings


def download_amazon_reviews(
    lang: str = "en",
    max_samples: int | None = None,
) -> pd.DataFrame:
    """Download Amazon Reviews dataset and return as DataFrame.

    Uses 'mteb/amazon_reviews_multi' (JSONL format) which contains
    multilingual product reviews with 0-4 labels (mapped to 1-5 star ratings).

    Args:
        lang: Language code (default 'en' for English).
        max_samples: Limit number of samples (None for all).

    Returns:
        DataFrame with columns: text, rating.
    """
    logger.info(f"Downloading Amazon Reviews Multi ({lang}) from HuggingFace...")

    jsonl_path = hf_hub_download(
        "mteb/amazon_reviews_multi",
        f"{lang}/train.jsonl",
        repo_type="dataset",
    )

    df = pd.read_json(jsonl_path, lines=True)

    # Map label 0-4 to rating 1-5 and extract title from text
    df["rating"] = df["label"] + 1

    # Shuffle before sampling to ensure all rating classes are represented
    if max_samples and max_samples < len(df):
        df = df.sample(n=max_samples, random_state=settings.random_seed).reset_index(drop=True)

    # Some reviews have "title\nbody" format — split them
    split_text = df["text"].str.split("\n", n=1, expand=True)
    df["title"] = split_text[0]
    df["text"] = split_text[1].fillna(split_text[0])

    # Keep only the columns we need
    df = df[["text", "rating", "title"]].copy()

    # Drop rows without text
    df = df.dropna(subset=["text"])
    df = df[df["text"].str.strip().astype(bool)]

    logger.info(f"Downloaded {len(df)} reviews")
    return df


def save_raw_data(df: pd.DataFrame, output_dir: Path | None = None) -> Path:
    """Save raw DataFrame to CSV and compute hash for versioning."""
    output_dir = output_dir or settings.raw_data_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "amazon_reviews.csv"
    df.to_csv(output_path, index=False)

    # Compute hash for data versioning
    file_hash = hashlib.md5(output_path.read_bytes()).hexdigest()
    hash_path = output_dir / "data_hash.txt"
    hash_path.write_text(f"{file_hash}\n")

    logger.info(f"Saved {len(df)} rows to {output_path} (hash: {file_hash[:8]})")
    return output_path
