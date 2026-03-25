"""Unit tests for the topic modeler."""

import pytest

from src.models.topics import TopicModeler, tokenize_for_lda


class TestTokenizeForLDA:
    def test_removes_stopwords(self):
        tokens = tokenize_for_lda("this is a test of the system")
        assert "this" not in tokens
        assert "test" in tokens

    def test_removes_short_words(self):
        tokens = tokenize_for_lda("I am ok no")
        assert all(len(t) > 2 for t in tokens)

    def test_lowercase(self):
        tokens = tokenize_for_lda("Hello World Testing")
        assert all(t.islower() for t in tokens)

    def test_removes_non_alpha(self):
        tokens = tokenize_for_lda("price is $100 and 50% off")
        assert all(t.isalpha() for t in tokens)


class TestTopicModeler:
    @pytest.fixture
    def trained_modeler(self):
        """Train a small topic model for testing."""
        texts = [
            "The camera quality is excellent and takes great photos",
            "Battery life is amazing lasts all day long",
            "The screen display is bright and colorful",
            "Camera photos are sharp and clear in all conditions",
            "Battery charging is fast and efficient",
            "Display resolution is very high and crisp",
            "Photo quality in low light is surprisingly good",
            "Long battery life makes this phone perfect for travel",
            "The OLED screen has vibrant colors and deep blacks",
            "Great camera for taking pictures of landscapes",
            "Battery drains quickly when using the camera",
            "Screen brightness adjusts automatically very well",
        ] * 5  # Repeat to have enough data

        modeler = TopicModeler(num_topics=3)
        modeler.train(texts, passes=5)
        return modeler

    def test_train_returns_coherence(self, trained_modeler):
        assert trained_modeler.lda_model is not None
        assert trained_modeler.dictionary is not None

    def test_get_topics(self, trained_modeler):
        topics = trained_modeler.get_topics(num_words=5)
        assert len(topics) == 3
        for topic in topics:
            assert "topic_id" in topic
            assert "words" in topic
            assert "weights" in topic
            assert len(topic["words"]) == 5

    def test_analyze_single_text(self, trained_modeler):
        result = trained_modeler.analyze("The camera takes excellent photos")
        assert "topics" in result
        assert "dominant_topic" in result

    def test_analyze_batch(self, trained_modeler):
        texts = ["Great camera quality", "Battery lasts long"]
        results = trained_modeler.analyze_batch(texts)
        assert len(results) == 2

    def test_untrained_model_raises(self):
        modeler = TopicModeler()
        with pytest.raises(ValueError, match="not trained"):
            modeler.analyze("some text")
