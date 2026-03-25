"""Sentiment analysis wrapper using RoBERTa from Cardiff NLP."""

from loguru import logger
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

from src.config import settings

# Label mapping for the cardiffnlp model
LABEL_MAP = {
    "negative": "negative",
    "neutral": "neutral",
    "positive": "positive",
    "LABEL_0": "negative",
    "LABEL_1": "neutral",
    "LABEL_2": "positive",
}


class SentimentAnalyzer:
    """Wrapper around HuggingFace sentiment analysis pipeline."""

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.sentiment_model
        self._pipeline = None

    def load(self):
        """Load the model and tokenizer."""
        logger.info(f"Loading sentiment model: {self.model_name}")
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._pipeline = pipeline(
            "sentiment-analysis",
            model=model,
            tokenizer=tokenizer,
            truncation=True,
            max_length=512,
        )
        logger.info("Sentiment model loaded successfully")

    @property
    def pipe(self):
        if self._pipeline is None:
            self.load()
        return self._pipeline

    def analyze(self, text: str) -> dict:
        """Analyze sentiment of a single text.

        Returns:
            dict with keys: label, score, raw_label
        """
        result = self.pipe(text)[0]
        raw_label = result["label"].lower()
        return {
            "label": LABEL_MAP.get(raw_label, raw_label),
            "score": round(result["score"], 4),
            "raw_label": result["label"],
        }

    def analyze_batch(self, texts: list[str], batch_size: int = 32) -> list[dict]:
        """Analyze sentiment for a batch of texts."""
        results = self.pipe(texts, batch_size=batch_size)
        return [
            {
                "label": LABEL_MAP.get(r["label"].lower(), r["label"].lower()),
                "score": round(r["score"], 4),
                "raw_label": r["label"],
            }
            for r in results
        ]
