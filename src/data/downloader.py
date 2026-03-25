"""Download Amazon Reviews dataset from HuggingFace Hub."""

import hashlib
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from loguru import logger

from src.config import settings


def download_amazon_reviews(
    subset: str = "Electronics",
    max_samples: int | None = None,
) -> pd.DataFrame:
    """Download Amazon Reviews dataset and return as DataFrame.

    Args:
        subset: Product category to download.
        max_samples: Limit number of samples (None for all).

    Returns:
        DataFrame with columns: text, rating, title.
    """
    logger.info(f"Downloading Amazon Reviews ({subset}) from HuggingFace...")

    dataset = load_dataset(
        "McAuley-Lab/Amazon-Reviews-2023",
        f"raw_review_{subset}",
        split="full",
        trust_remote_code=True,
    )

    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))

    df = dataset.to_pandas()

    # Standardize column names
    column_map = {
        "text": "text",
        "reviewText": "text",
        "rating": "rating",
        "overall": "rating",
        "title": "title",
        "summary": "title",
    }

    renamed = {}
    for old_name, new_name in column_map.items():
        if old_name in df.columns and new_name not in renamed.values():
            renamed[old_name] = new_name

    df = df.rename(columns=renamed)

    # Keep only the columns we need
    keep_cols = [c for c in ["text", "rating", "title"] if c in df.columns]
    df = df[keep_cols].copy()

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
