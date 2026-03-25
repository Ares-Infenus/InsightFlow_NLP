"""Script to download and preprocess the Amazon Reviews dataset."""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loguru import logger

from src.config import settings
from src.data.downloader import download_amazon_reviews, save_raw_data
from src.data.preprocessor import preprocess_dataframe
from src.data.splitter import save_splits, split_dataset


def main():
    """Download, preprocess, and split the dataset."""
    logger.info("=== Starting data pipeline ===")

    # Step 1: Download
    max_samples = 50000  # Limit for reasonable processing time
    df = download_amazon_reviews(subset="Electronics", max_samples=max_samples)
    save_raw_data(df)

    # Step 2: Preprocess
    df = preprocess_dataframe(df)

    # Step 3: Split
    train_df, val_df, test_df = split_dataset(df)
    save_splits(train_df, val_df, test_df)

    # Step 4: Create sample for tests/demos
    sample_size = min(100, len(df))
    sample_df = df.sample(n=sample_size, random_state=settings.random_seed)
    sample_dir = settings.sample_data_dir
    sample_dir.mkdir(parents=True, exist_ok=True)
    sample_df.to_csv(sample_dir / "sample_reviews.csv", index=False)
    logger.info(f"Saved {sample_size} sample rows to {sample_dir / 'sample_reviews.csv'}")

    logger.info("=== Data pipeline complete ===")


if __name__ == "__main__":
    main()
