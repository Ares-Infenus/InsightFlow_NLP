"""Train/validation/test split utilities."""

from pathlib import Path

import pandas as pd
from loguru import logger
from sklearn.model_selection import train_test_split

from src.config import settings


def split_dataset(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    stratify_col: str | None = "sentiment_label",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split DataFrame into train/val/test sets.

    Args:
        df: Input DataFrame.
        train_ratio: Fraction for training.
        val_ratio: Fraction for validation.
        test_ratio: Fraction for testing.
        stratify_col: Column to stratify on (None to disable).

    Returns:
        Tuple of (train_df, val_df, test_df).
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"

    stratify = df[stratify_col] if stratify_col and stratify_col in df.columns else None

    # First split: train vs (val + test)
    train_df, temp_df = train_test_split(
        df,
        test_size=(val_ratio + test_ratio),
        random_state=settings.random_seed,
        stratify=stratify,
    )

    # Second split: val vs test
    relative_test_ratio = test_ratio / (val_ratio + test_ratio)
    stratify_temp = (
        temp_df[stratify_col] if stratify_col and stratify_col in temp_df.columns else None
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        random_state=settings.random_seed,
        stratify=stratify_temp,
    )

    logger.info(
        f"Split sizes — train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}"
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def save_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path | None = None,
) -> dict[str, Path]:
    """Save train/val/test splits as CSV files."""
    output_dir = output_dir or settings.processed_data_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = {}
    for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        path = output_dir / f"{name}.csv"
        df.to_csv(path, index=False)
        paths[name] = path
        logger.info(f"Saved {name} split ({len(df)} rows) to {path}")

    return paths
