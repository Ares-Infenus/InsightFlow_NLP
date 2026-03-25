# NLP Enterprise Analyzer

Enterprise-grade NLP system for **sentiment analysis**, **named entity recognition (NER)**, and **topic modeling** on product reviews, powered by transformer models and served through a REST API and interactive dashboard.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-green)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red)
![Docker](https://img.shields.io/badge/Docker-Compose-blue)
![CI](https://img.shields.io/badge/CI-GitHub_Actions-black)

---

## Features

- **Sentiment Analysis** — RoBERTa-based classifier (cardiffnlp/twitter-roberta-base-sentiment-latest) with fine-tuning support
- **Named Entity Recognition** — spaCy transformer pipeline (en_core_web_trf) detecting 18+ entity types
- **Topic Modeling** — Gensim LDA with automated coherence scoring
- **REST API** — FastAPI with real-time and batch endpoints, Swagger/ReDoc docs
- **Interactive Dashboard** — Streamlit with Plotly charts and word clouds
- **Docker Ready** — Multi-container deployment with Docker Compose
- **CI/CD** — GitHub Actions pipeline (lint → test → build)
- **Fine-Tuning Pipeline** — HuggingFace Trainer for domain adaptation

## Architecture

```
User Input → FastAPI API → [Sentiment | NER | Topics] → JSON Response
                                                      → Streamlit Dashboard
```

| Component | Technology |
|-----------|-----------|
| Sentiment | `cardiffnlp/twitter-roberta-base-sentiment-latest` (RoBERTa) |
| NER | spaCy `en_core_web_trf` (transformer-based) |
| Topics | Gensim LDA |
| API | FastAPI + Uvicorn |
| Dashboard | Streamlit + Plotly |
| Dataset | Amazon Product Reviews (HuggingFace Hub) |

## Quick Start

### Prerequisites

- Python 3.11+
- Docker & Docker Compose (optional)

### Local Setup

```bash
# Clone
git clone https://github.com/your-username/nlp-enterprise-analyzer.git
cd nlp-enterprise-analyzer

# Install dependencies
make install-dev

# Setup environment
cp .env.example .env

# Download data and models
make data
python scripts/download_models.py

# Train topic model
make train-topics

# Start API
make api

# Start Dashboard (in another terminal)
make dashboard
```

### Docker

```bash
docker compose up --build -d
```

- API: http://localhost:8000 (Swagger: http://localhost:8000/docs)
- Dashboard: http://localhost:8501

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Service health check |
| `POST` | `/analyze/sentiment` | Sentiment analysis (single text) |
| `POST` | `/analyze/ner` | Named entity recognition (single text) |
| `POST` | `/analyze/topics` | Topic distribution (single text) |
| `GET` | `/analyze/topics/list` | List all discovered topics |
| `POST` | `/analyze/full` | All three analyses combined |
| `POST` | `/analyze/batch` | Batch analysis (JSON list) |
| `POST` | `/analyze/batch/csv` | Batch analysis (CSV upload) |

### Example Request

```bash
curl -X POST http://localhost:8000/analyze/full \
  -H "Content-Type: application/json" \
  -d '{"text": "Apple released an amazing new iPhone in San Francisco!"}'
```

## Project Structure

```
├── src/
│   ├── config.py              # Pydantic settings
│   ├── data/                  # Data ingestion & processing
│   ├── models/                # NLP model wrappers
│   ├── api/                   # FastAPI application
│   └── dashboard/             # Streamlit application
├── tests/                     # Unit & integration tests
├── scripts/                   # Utility scripts
├── notebooks/                 # Jupyter experiments
├── data/sample/               # Sample data for demos
├── docker-compose.yml         # Multi-container setup
└── Makefile                   # Convenience commands
```

## Development

```bash
# Run tests
make test

# Run with coverage
make test-cov

# Lint & format
make lint
make format

# Evaluate model performance
make evaluate
```

## Performance Targets

| Metric | Target |
|--------|--------|
| Sentiment Accuracy | ≥ 85% |
| Sentiment F1 (macro) | ≥ 0.83 |
| NER F1 | ≥ 0.80 per entity type |
| Topic Coherence (C_v) | ≥ 0.45 |
| API Latency | < 500ms/request |
| Batch Throughput | ≥ 100 texts/min |

## License

MIT License — see [LICENSE](LICENSE) for details.
