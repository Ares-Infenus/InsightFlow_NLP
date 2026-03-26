"""Named Entity Recognition wrapper using spaCy."""

import spacy
from loguru import logger

from src.config import settings


class NERAnalyzer:
    """Wrapper around spaCy NER pipeline."""

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.spacy_model
        self._nlp = None

    def load(self):
        """Load the spaCy model."""
        logger.info(f"Loading NER model: {self.model_name}")
        self._nlp = spacy.load(self.model_name)
        logger.info("NER model loaded successfully")

    @property
    def nlp(self):
        if self._nlp is None:
            self.load()
        return self._nlp

    def analyze(self, text: str) -> dict:
        """Extract named entities from a single text.

        Returns:
            dict with keys: entities (list of entity dicts), entity_counts (summary)
        """
        doc = self.nlp(text)

        entities = [
            {
                "text": ent.text,
                "label": ent.label_,
                "start": ent.start_char,
                "end": ent.end_char,
            }
            for ent in doc.ents
        ]

        # Count entities by type
        entity_counts = {}
        for ent in entities:
            label = ent["label"]
            entity_counts[label] = entity_counts.get(label, 0) + 1

        return {
            "entities": entities,
            "entity_counts": entity_counts,
            "total_entities": len(entities),
        }

    def analyze_batch(self, texts: list[str], batch_size: int = 50) -> list[dict]:
        """Extract entities from a batch of texts."""
        results = []
        for doc in self.nlp.pipe(texts, batch_size=batch_size):
            entities = [
                {
                    "text": ent.text,
                    "label": ent.label_,
                    "start": ent.start_char,
                    "end": ent.end_char,
                }
                for ent in doc.ents
            ]
            entity_counts = {}
            for ent in entities:
                label = ent["label"]
                entity_counts[label] = entity_counts.get(label, 0) + 1

            results.append(
                {
                    "entities": entities,
                    "entity_counts": entity_counts,
                    "total_entities": len(entities),
                }
            )
        return results
