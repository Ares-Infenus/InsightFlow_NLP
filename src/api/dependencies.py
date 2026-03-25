"""Model loading as FastAPI dependencies."""

from functools import lru_cache

from loguru import logger

from src.models.ner import NERAnalyzer
from src.models.sentiment import SentimentAnalyzer
from src.models.topics import TopicModeler
from src.config import settings


@lru_cache
def get_sentiment_analyzer() -> SentimentAnalyzer:
    """Get or create the singleton sentiment analyzer."""
    analyzer = SentimentAnalyzer()
    analyzer.load()
    return analyzer


@lru_cache
def get_ner_analyzer() -> NERAnalyzer:
    """Get or create the singleton NER analyzer."""
    analyzer = NERAnalyzer()
    analyzer.load()
    return analyzer


@lru_cache
def get_topic_modeler() -> TopicModeler | None:
    """Get or create the singleton topic modeler (if trained model exists)."""
    modeler = TopicModeler()
    model_path = settings.topics_model_dir / "lda_model"
    if model_path.exists():
        modeler.load()
        return modeler
    logger.warning("Topic model not found. Train it with `make train-topics`.")
    return None
