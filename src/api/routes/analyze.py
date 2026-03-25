"""Full analysis endpoint (sentiment + NER + topics combined)."""

from fastapi import APIRouter, Depends

from src.api.dependencies import get_ner_analyzer, get_sentiment_analyzer, get_topic_modeler
from src.api.schemas import (
    FullAnalysisResponse,
    NERResult,
    SentimentResult,
    TextRequest,
    TopicResult,
)
from src.models.ner import NERAnalyzer
from src.models.sentiment import SentimentAnalyzer
from src.models.topics import TopicModeler

router = APIRouter(prefix="/analyze", tags=["analysis"])


@router.post("/full", response_model=FullAnalysisResponse)
def analyze_full(
    request: TextRequest,
    sentiment_analyzer: SentimentAnalyzer = Depends(get_sentiment_analyzer),
    ner_analyzer: NERAnalyzer = Depends(get_ner_analyzer),
    topic_modeler: TopicModeler | None = Depends(get_topic_modeler),
):
    """Run all three analyses on a single text."""
    sentiment_result = sentiment_analyzer.analyze(request.text)
    ner_result = ner_analyzer.analyze(request.text)

    topic_result = None
    if topic_modeler:
        topic_result = TopicResult(**topic_modeler.analyze(request.text))

    return FullAnalysisResponse(
        text=request.text,
        sentiment=SentimentResult(**sentiment_result),
        ner=NERResult(**ner_result),
        topics=topic_result,
    )
