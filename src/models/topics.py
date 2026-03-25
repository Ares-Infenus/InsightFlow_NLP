"""Topic modeling wrapper using Gensim LDA."""

import pickle
from pathlib import Path

from gensim import corpora, models
from gensim.models.coherencemodel import CoherenceModel
from loguru import logger
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from src.config import settings

# Ensure NLTK data is available
import nltk

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

STOP_WORDS = set(stopwords.words("english"))


def tokenize_for_lda(text: str) -> list[str]:
    """Tokenize and filter text for LDA processing."""
    tokens = word_tokenize(text.lower())
    return [
        t for t in tokens
        if t.isalpha() and len(t) > 2 and t not in STOP_WORDS
    ]


class TopicModeler:
    """Wrapper around Gensim LDA model."""

    def __init__(self, num_topics: int | None = None):
        self.num_topics = num_topics or settings.lda_num_topics
        self.lda_model: models.LdaMulticore | None = None
        self.dictionary: corpora.Dictionary | None = None

    def train(self, texts: list[str], passes: int = 15, chunksize: int = 100):
        """Train LDA model on a corpus of texts.

        Args:
            texts: List of raw text strings.
            passes: Number of training passes.
            chunksize: Number of documents per training chunk.
        """
        logger.info(f"Tokenizing {len(texts)} documents for LDA...")
        tokenized = [tokenize_for_lda(t) for t in texts]

        # Filter out empty documents
        tokenized = [t for t in tokenized if t]

        logger.info("Building dictionary and corpus...")
        self.dictionary = corpora.Dictionary(tokenized)
        self.dictionary.filter_extremes(no_below=5, no_above=0.5)

        corpus = [self.dictionary.doc2bow(t) for t in tokenized]

        logger.info(f"Training LDA with {self.num_topics} topics...")
        self.lda_model = models.LdaMulticore(
            corpus=corpus,
            id2word=self.dictionary,
            num_topics=self.num_topics,
            passes=passes,
            chunksize=chunksize,
            random_state=settings.random_seed,
            workers=2,
        )

        # Compute coherence
        coherence_model = CoherenceModel(
            model=self.lda_model,
            texts=tokenized,
            dictionary=self.dictionary,
            coherence="c_v",
        )
        coherence = coherence_model.get_coherence()
        logger.info(f"LDA training complete. Coherence (C_v): {coherence:.4f}")

        return coherence

    def get_topics(self, num_words: int = 10) -> list[dict]:
        """Get topic descriptions with top words.

        Returns:
            List of dicts with topic_id, words, and weights.
        """
        if not self.lda_model:
            raise ValueError("Model not trained. Call train() or load() first.")

        topics = []
        for topic_id in range(self.num_topics):
            word_weights = self.lda_model.show_topic(topic_id, topn=num_words)
            topics.append({
                "topic_id": topic_id,
                "words": [w for w, _ in word_weights],
                "weights": [round(float(p), 4) for _, p in word_weights],
            })
        return topics

    def analyze(self, text: str) -> dict:
        """Get topic distribution for a single text."""
        if not self.lda_model or not self.dictionary:
            raise ValueError("Model not trained. Call train() or load() first.")

        tokens = tokenize_for_lda(text)
        bow = self.dictionary.doc2bow(tokens)
        topic_dist = self.lda_model.get_document_topics(bow, minimum_probability=0.01)

        topics = [
            {"topic_id": int(tid), "probability": round(float(prob), 4)}
            for tid, prob in topic_dist
        ]

        dominant = max(topics, key=lambda x: x["probability"]) if topics else None

        return {
            "topics": topics,
            "dominant_topic": dominant,
        }

    def analyze_batch(self, texts: list[str]) -> list[dict]:
        """Get topic distributions for a batch of texts."""
        return [self.analyze(t) for t in texts]

    def save(self, output_dir: Path | None = None):
        """Save model and dictionary to disk."""
        output_dir = output_dir or settings.topics_model_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        self.lda_model.save(str(output_dir / "lda_model"))
        self.dictionary.save(str(output_dir / "dictionary"))
        logger.info(f"Topic model saved to {output_dir}")

    def load(self, model_dir: Path | None = None):
        """Load model and dictionary from disk."""
        model_dir = model_dir or settings.topics_model_dir

        self.lda_model = models.LdaMulticore.load(str(model_dir / "lda_model"))
        self.dictionary = corpora.Dictionary.load(str(model_dir / "dictionary"))
        self.num_topics = self.lda_model.num_topics
        logger.info(f"Topic model loaded from {model_dir}")
