"""Unit tests for the sentiment analyzer."""

import pytest

from src.models.sentiment import LABEL_MAP, SentimentAnalyzer


@pytest.fixture(scope="module")
def analyzer():
    """Load sentiment analyzer once for all tests in module."""
    a = SentimentAnalyzer()
    a.load()
    return a


@pytest.mark.slow
class TestSentimentAnalyzer:
    def test_analyze_returns_expected_keys(self, analyzer):
        result = analyzer.analyze("This is great!")
        assert "label" in result
        assert "score" in result
        assert "raw_label" in result

    def test_positive_text(self, analyzer, sample_positive_text):
        result = analyzer.analyze(sample_positive_text)
        assert result["label"] == "positive"
        assert result["score"] > 0.5

    def test_negative_text(self, analyzer, sample_negative_text):
        result = analyzer.analyze(sample_negative_text)
        assert result["label"] == "negative"
        assert result["score"] > 0.5

    def test_score_range(self, analyzer):
        result = analyzer.analyze("Some text")
        assert 0 <= result["score"] <= 1

    def test_batch_analysis(self, analyzer):
        texts = ["Great!", "Terrible!", "Okay."]
        results = analyzer.analyze_batch(texts)
        assert len(results) == 3
        for r in results:
            assert "label" in r
            assert "score" in r


class TestLabelMap:
    def test_all_labels_mapped(self):
        for label in ["negative", "neutral", "positive"]:
            assert label in LABEL_MAP

    def test_fallback_labels(self):
        assert LABEL_MAP["LABEL_0"] == "negative"
        assert LABEL_MAP["LABEL_1"] == "neutral"
        assert LABEL_MAP["LABEL_2"] == "positive"
