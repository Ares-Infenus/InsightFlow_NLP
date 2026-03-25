"""Shared test fixtures."""

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def sample_texts():
    """Sample texts for testing."""
    return [
        "This product is absolutely amazing! Best purchase I've ever made.",
        "Terrible quality. Broke after one day. Complete waste of money.",
        "It's okay. Nothing special but gets the job done.",
        "Apple released a new iPhone in San Francisco last Tuesday.",
        "Dr. Smith from Harvard University published a paper on climate change.",
    ]


@pytest.fixture
def sample_positive_text():
    return "This is an excellent product! I love it and highly recommend it to everyone."


@pytest.fixture
def sample_negative_text():
    return "This is the worst product I've ever bought. Terrible quality and terrible service."


@pytest.fixture
def sample_neutral_text():
    return "The product arrived on time. It works as described in the listing."


@pytest.fixture
def sample_ner_text():
    return (
        "Elon Musk announced that Tesla will open a new factory in Berlin, Germany "
        "next year. The project is funded by the European Investment Bank with $2 billion."
    )


@pytest.fixture
def api_client():
    """Create a test client for the FastAPI app."""
    from src.api.main import app

    return TestClient(app)
