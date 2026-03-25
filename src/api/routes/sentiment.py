"""Sentiment analysis endpoint."""

from fastapi import APIRouter, Depends

from src.api.dependencies import get_sentiment_analyzer
from src.api.schemas import SentimentResponse, SentimentResult, TextRequest
from src.models.sentiment import SentimentAnalyzer

router = APIRouter(prefix="/analyze", tags=["analysis"])


@router.post("/sentiment", response_model=SentimentResponse)
def analyze_sentiment(
    request: TextRequest,
    analyzer: SentimentAnalyzer = Depends(get_sentiment_analyzer),
):
    """Analyze sentiment of a single text."""
    result = analyzer.analyze(request.text)
    return SentimentResponse(
        text=request.text,
        sentiment=SentimentResult(**result),
    )
