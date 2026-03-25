"""Health check endpoint."""

from fastapi import APIRouter

from src.api.dependencies import get_ner_analyzer, get_sentiment_analyzer, get_topic_modeler
from src.api.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health_check():
    """Check service health and model availability."""
    return HealthResponse(
        status="healthy",
        models={
            "sentiment": get_sentiment_analyzer()._pipeline is not None,
            "ner": get_ner_analyzer()._nlp is not None,
            "topics": get_topic_modeler() is not None,
        },
    )
