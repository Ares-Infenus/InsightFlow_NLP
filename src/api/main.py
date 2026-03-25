"""FastAPI application with lifespan management."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from loguru import logger

from src.api.dependencies import get_ner_analyzer, get_sentiment_analyzer, get_topic_modeler
from src.api.routes import analyze, batch, health, ner, sentiment, topics


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-load models on startup."""
    logger.info("Loading NLP models...")
    get_sentiment_analyzer()
    get_ner_analyzer()
    get_topic_modeler()
    logger.info("All models loaded. API is ready.")
    yield
    logger.info("Shutting down API...")


app = FastAPI(
    title="NLP Enterprise Analyzer",
    description="Sentiment Analysis, Named Entity Recognition, and Topic Modeling API",
    version="1.0.0",
    lifespan=lifespan,
)

# Register routes
app.include_router(health.router)
app.include_router(sentiment.router)
app.include_router(ner.router)
app.include_router(topics.router)
app.include_router(analyze.router)
app.include_router(batch.router)


@app.get("/")
def root():
    return {
        "name": "NLP Enterprise Analyzer",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }
