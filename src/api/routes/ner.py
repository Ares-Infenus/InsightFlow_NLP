"""Named Entity Recognition endpoint."""

from fastapi import APIRouter, Depends

from src.api.dependencies import get_ner_analyzer
from src.api.schemas import NERResponse, NERResult, TextRequest
from src.models.ner import NERAnalyzer

router = APIRouter(prefix="/analyze", tags=["analysis"])


@router.post("/ner", response_model=NERResponse)
def analyze_ner(
    request: TextRequest,
    analyzer: NERAnalyzer = Depends(get_ner_analyzer),
):
    """Extract named entities from a single text."""
    result = analyzer.analyze(request.text)
    return NERResponse(
        text=request.text,
        ner=NERResult(**result),
    )
