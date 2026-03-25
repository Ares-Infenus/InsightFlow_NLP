"""Unit tests for the NER analyzer."""

import pytest

from src.models.ner import NERAnalyzer


@pytest.fixture(scope="module")
def analyzer():
    """Load NER analyzer once for all tests in module."""
    a = NERAnalyzer()
    a.load()
    return a


@pytest.mark.slow
class TestNERAnalyzer:
    def test_analyze_returns_expected_keys(self, analyzer):
        result = analyzer.analyze("Apple is based in Cupertino.")
        assert "entities" in result
        assert "entity_counts" in result
        assert "total_entities" in result

    def test_detects_organizations(self, analyzer):
        result = analyzer.analyze("Microsoft and Google are tech companies.")
        entity_texts = [e["text"] for e in result["entities"]]
        assert any("Microsoft" in t or "Google" in t for t in entity_texts)

    def test_detects_persons(self, analyzer, sample_ner_text):
        result = analyzer.analyze(sample_ner_text)
        entity_labels = [e["label"] for e in result["entities"]]
        assert "PERSON" in entity_labels

    def test_detects_locations(self, analyzer, sample_ner_text):
        result = analyzer.analyze(sample_ner_text)
        entity_texts = [e["text"].lower() for e in result["entities"]]
        assert any("berlin" in t or "germany" in t for t in entity_texts)

    def test_entity_has_position(self, analyzer):
        result = analyzer.analyze("Tesla is great.")
        if result["entities"]:
            entity = result["entities"][0]
            assert "start" in entity
            assert "end" in entity
            assert entity["start"] < entity["end"]

    def test_empty_text(self, analyzer):
        result = analyzer.analyze("hello world")
        assert result["total_entities"] >= 0

    def test_batch_analysis(self, analyzer):
        texts = ["Apple is in California.", "BMW is from Germany."]
        results = analyzer.analyze_batch(texts)
        assert len(results) == 2
