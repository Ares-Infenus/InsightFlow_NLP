# API Reference

Base URL: `http://localhost:8000`

## Health Check

### `GET /health`

Returns service status and model availability.

**Response:**
```json
{
  "status": "healthy",
  "models": {
    "sentiment": true,
    "ner": true,
    "topics": true
  }
}
```

## Sentiment Analysis

### `POST /analyze/sentiment`

**Request:**
```json
{
  "text": "This product is amazing!"
}
```

**Response:**
```json
{
  "text": "This product is amazing!",
  "sentiment": {
    "label": "positive",
    "score": 0.9876,
    "raw_label": "positive"
  }
}
```

## Named Entity Recognition

### `POST /analyze/ner`

**Request:**
```json
{
  "text": "Elon Musk founded Tesla in California."
}
```

**Response:**
```json
{
  "text": "Elon Musk founded Tesla in California.",
  "ner": {
    "entities": [
      {"text": "Elon Musk", "label": "PERSON", "start": 0, "end": 9},
      {"text": "Tesla", "label": "ORG", "start": 18, "end": 23},
      {"text": "California", "label": "GPE", "start": 27, "end": 37}
    ],
    "entity_counts": {"PERSON": 1, "ORG": 1, "GPE": 1},
    "total_entities": 3
  }
}
```

## Topic Modeling

### `POST /analyze/topics`

**Request:**
```json
{
  "text": "The battery life on this phone is excellent."
}
```

**Response:**
```json
{
  "text": "The battery life on this phone is excellent.",
  "topics": {
    "topics": [
      {"topic_id": 3, "probability": 0.45},
      {"topic_id": 7, "probability": 0.25}
    ],
    "dominant_topic": {"topic_id": 3, "probability": 0.45}
  }
}
```

### `GET /analyze/topics/list`

Returns all discovered topics with their top words.

## Full Analysis

### `POST /analyze/full`

Runs sentiment + NER + topics on a single text.

## Batch Analysis

### `POST /analyze/batch`

**Request:**
```json
{
  "texts": ["Great product!", "Terrible service."]
}
```

### `POST /analyze/batch/csv`

Upload a CSV file with a `text` column. Max 500 rows.

```bash
curl -X POST http://localhost:8000/analyze/batch/csv \
  -F "file=@reviews.csv"
```
