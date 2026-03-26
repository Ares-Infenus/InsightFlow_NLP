"""End-to-end pipeline integration test."""

import pandas as pd
import pytest

from src.data.preprocessor import preprocess_dataframe
from src.data.splitter import split_dataset


@pytest.fixture
def sample_dataframe():
    """Create a sample DataFrame for pipeline testing."""
    return pd.DataFrame(
        {
            "text": [
                "Excellent product, highly recommend!",
                "Terrible quality, do not buy.",
                "Average product, nothing special.",
                "Love this item, works perfectly!",
                "Worst purchase ever, broke immediately.",
                "It's fine, does what it's supposed to.",
                "Amazing quality and fast shipping!",
                "Not worth the money at all.",
                "Decent for the price, no complaints.",
                "Best thing I've ever bought!",
            ]
            * 10,
            "rating": [5, 1, 3, 5, 1, 3, 5, 1, 3, 5] * 10,
        }
    )


class TestDataPipeline:
    def test_preprocess_and_split(self, sample_dataframe):
        # Preprocess
        processed = preprocess_dataframe(sample_dataframe)

        assert "clean_text" in processed.columns
        assert "sentiment_label" in processed.columns
        assert len(processed) > 0

        # Split
        train, val, test = split_dataset(processed)

        total = len(train) + len(val) + len(test)
        assert total == len(processed)
        assert len(train) > len(val)
        assert len(train) > len(test)

    def test_sentiment_labels_distribution(self, sample_dataframe):
        processed = preprocess_dataframe(sample_dataframe)
        labels = processed["sentiment_label"].value_counts()

        assert "positive" in labels
        assert "negative" in labels
        assert "neutral" in labels
