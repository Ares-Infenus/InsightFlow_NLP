"""Pydantic request/response models for the API."""

from pydantic import BaseModel, Field

# ── Requests ──────────────────────────────────────────


class TextRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000, description="Text to analyze")


class BatchTextRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=500, description="List of texts")


# ── Sentiment ─────────────────────────────────────────


class SentimentResult(BaseModel):
    label: str
    score: float
    raw_label: str


class SentimentResponse(BaseModel):
    text: str
    sentiment: SentimentResult


# ── NER ───────────────────────────────────────────────


class EntityItem(BaseModel):
    text: str
    label: str
    start: int
    end: int


class NERResult(BaseModel):
    entities: list[EntityItem]
    entity_counts: dict[str, int]
    total_entities: int


class NERResponse(BaseModel):
    text: str
    ner: NERResult


# ── Topics ────────────────────────────────────────────


class TopicItem(BaseModel):
    topic_id: int
    probability: float


class TopicResult(BaseModel):
    topics: list[TopicItem]
    dominant_topic: TopicItem | None


class TopicResponse(BaseModel):
    text: str
    topics: TopicResult


# ── Full Analysis ─────────────────────────────────────


class FullAnalysisResponse(BaseModel):
    text: str
    sentiment: SentimentResult
    ner: NERResult
    topics: TopicResult | None = None


# ── Batch ─────────────────────────────────────────────


class BatchResultItem(BaseModel):
    text: str
    sentiment: SentimentResult
    ner: NERResult
    topics: TopicResult | None = None


class BatchResponse(BaseModel):
    total: int
    results: list[BatchResultItem]


# ── Health ────────────────────────────────────────────


class HealthResponse(BaseModel):
    status: str
    models: dict[str, bool]


# ── Topics Info ───────────────────────────────────────


class TopicInfo(BaseModel):
    topic_id: int
    words: list[str]
    weights: list[float]


class TopicsListResponse(BaseModel):
    num_topics: int
    topics: list[TopicInfo]
