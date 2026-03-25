"""Topic modeling endpoint."""

from fastapi import APIRouter, Depends, HTTPException

from src.api.dependencies import get_topic_modeler
from src.api.schemas import (
    TextRequest,
    TopicResponse,
    TopicResult,
    TopicsListResponse,
    TopicInfo,
)
from src.models.topics import TopicModeler

router = APIRouter(prefix="/analyze", tags=["analysis"])


def _require_topic_model(modeler: TopicModeler | None = Depends(get_topic_modeler)):
    if modeler is None:
        raise HTTPException(
            status_code=503,
            detail="Topic model not available. Train it with `make train-topics`.",
        )
    return modeler


@router.post("/topics", response_model=TopicResponse)
def analyze_topics(
    request: TextRequest,
    modeler: TopicModeler = Depends(_require_topic_model),
):
    """Get topic distribution for a single text."""
    result = modeler.analyze(request.text)
    return TopicResponse(
        text=request.text,
        topics=TopicResult(**result),
    )


@router.get("/topics/list", response_model=TopicsListResponse)
def list_topics(
    modeler: TopicModeler = Depends(_require_topic_model),
):
    """List all discovered topics with their top words."""
    topics = modeler.get_topics()
    return TopicsListResponse(
        num_topics=modeler.num_topics,
        topics=[TopicInfo(**t) for t in topics],
    )
