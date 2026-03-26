"""Batch analysis endpoint (CSV upload or list of texts)."""

import io

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from src.api.dependencies import get_ner_analyzer, get_sentiment_analyzer, get_topic_modeler
from src.api.schemas import (
    BatchResponse,
    BatchResultItem,
    BatchTextRequest,
    NERResult,
    SentimentResult,
    TopicResult,
)
from src.models.ner import NERAnalyzer
from src.models.sentiment import SentimentAnalyzer
from src.models.topics import TopicModeler

router = APIRouter(prefix="/analyze", tags=["batch"])

MAX_BATCH_SIZE = 500


def _run_batch(
    texts: list[str],
    sentiment_analyzer: SentimentAnalyzer,
    ner_analyzer: NERAnalyzer,
    topic_modeler: TopicModeler | None,
) -> BatchResponse:
    """Run all analyses on a list of texts."""
    sentiment_results = sentiment_analyzer.analyze_batch(texts)
    ner_results = ner_analyzer.analyze_batch(texts)

    topic_results = None
    if topic_modeler:
        topic_results = topic_modeler.analyze_batch(texts)

    results = []
    for i, text in enumerate(texts):
        item = BatchResultItem(
            text=text,
            sentiment=SentimentResult(**sentiment_results[i]),
            ner=NERResult(**ner_results[i]),
            topics=TopicResult(**topic_results[i]) if topic_results else None,
        )
        results.append(item)

    return BatchResponse(total=len(results), results=results)


@router.post("/batch", response_model=BatchResponse)
def analyze_batch_texts(
    request: BatchTextRequest,
    sentiment_analyzer: SentimentAnalyzer = Depends(get_sentiment_analyzer),
    ner_analyzer: NERAnalyzer = Depends(get_ner_analyzer),
    topic_modeler: TopicModeler | None = Depends(get_topic_modeler),
):
    """Analyze a batch of texts."""
    if len(request.texts) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"Maximum batch size is {MAX_BATCH_SIZE} texts.",
        )
    return _run_batch(request.texts, sentiment_analyzer, ner_analyzer, topic_modeler)


@router.post("/batch/csv", response_model=BatchResponse)
async def analyze_batch_csv(
    file: UploadFile = File(...),
    sentiment_analyzer: SentimentAnalyzer = Depends(get_sentiment_analyzer),
    ner_analyzer: NERAnalyzer = Depends(get_ner_analyzer),
    topic_modeler: TopicModeler | None = Depends(get_topic_modeler),
):
    """Upload a CSV file and analyze the 'text' column."""
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")

    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {e}") from None

    if "text" not in df.columns:
        raise HTTPException(status_code=400, detail="CSV must contain a 'text' column.")

    texts = df["text"].dropna().astype(str).tolist()

    if len(texts) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"CSV has {len(texts)} rows. Maximum is {MAX_BATCH_SIZE}.",
        )

    if not texts:
        raise HTTPException(status_code=400, detail="No valid text rows found in CSV.")

    return _run_batch(texts, sentiment_analyzer, ner_analyzer, topic_modeler)
