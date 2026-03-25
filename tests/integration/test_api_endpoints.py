"""Integration tests for API endpoints."""

import pytest


@pytest.mark.slow
class TestHealthEndpoint:
    def test_health_check(self, api_client):
        response = api_client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "models" in data

    def test_root_endpoint(self, api_client):
        response = api_client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "NLP Enterprise Analyzer"


@pytest.mark.slow
class TestSentimentEndpoint:
    def test_analyze_sentiment(self, api_client):
        response = api_client.post(
            "/analyze/sentiment",
            json={"text": "This product is absolutely wonderful!"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["sentiment"]["label"] in ["positive", "neutral", "negative"]
        assert 0 <= data["sentiment"]["score"] <= 1

    def test_empty_text_rejected(self, api_client):
        response = api_client.post("/analyze/sentiment", json={"text": ""})
        assert response.status_code == 422


@pytest.mark.slow
class TestNEREndpoint:
    def test_analyze_ner(self, api_client, sample_ner_text):
        response = api_client.post(
            "/analyze/ner",
            json={"text": sample_ner_text},
        )
        assert response.status_code == 200
        data = response.json()
        assert "ner" in data
        assert data["ner"]["total_entities"] > 0


@pytest.mark.slow
class TestFullAnalysisEndpoint:
    def test_full_analysis(self, api_client):
        response = api_client.post(
            "/analyze/full",
            json={"text": "Apple released a great new product in California."},
        )
        assert response.status_code == 200
        data = response.json()
        assert "sentiment" in data
        assert "ner" in data


@pytest.mark.slow
class TestBatchEndpoint:
    def test_batch_analysis(self, api_client):
        response = api_client.post(
            "/analyze/batch",
            json={"texts": ["Great product!", "Terrible service."]},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 2
        assert len(data["results"]) == 2
