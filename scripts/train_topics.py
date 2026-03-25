"""Train LDA topic model on processed data."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from loguru import logger

from src.config import settings
from src.models.topics import TopicModeler


def main():
    """Train and save the LDA topic model."""
    logger.info("=== Training Topic Model ===")

    # Load processed training data
    train_path = settings.processed_data_dir / "train.csv"
    if not train_path.exists():
        logger.error(f"Training data not found at {train_path}. Run `make data` first.")
        sys.exit(1)

    df = pd.read_csv(train_path)
    texts = df["clean_text"].dropna().tolist()
    logger.info(f"Loaded {len(texts)} training texts")

    # Train model
    modeler = TopicModeler(num_topics=settings.lda_num_topics)
    coherence = modeler.train(texts, passes=15)

    # Display topics
    topics = modeler.get_topics(num_words=10)
    logger.info(f"\nDiscovered {len(topics)} topics (coherence: {coherence:.4f}):")
    for topic in topics:
        words = ", ".join(topic["words"][:7])
        logger.info(f"  Topic {topic['topic_id']}: {words}")

    # Save model
    modeler.save()

    logger.info("=== Topic model training complete ===")


if __name__ == "__main__":
    main()
