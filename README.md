<h1 align="center">InsightFlow NLP</h1>

<p align="center">
  <strong>Enterprise-grade Natural Language Processing system for automated text analysis</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/FastAPI-0.110+-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Streamlit-1.35+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker">
  <img src="https://img.shields.io/badge/CI/CD-GitHub_Actions-2088FF?style=for-the-badge&logo=github-actions&logoColor=white" alt="CI/CD">
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License">
</p>

<p align="center">
  <a href="#-quick-start">Quick Start</a> &bull;
  <a href="#-architecture">Architecture</a> &bull;
  <a href="#-api-reference">API Reference</a> &bull;
  <a href="#-installation">Installation</a> &bull;
  <a href="#-performance">Performance</a> &bull;
  <a href="#-contributing">Contributing</a>
</p>

---

## Overview

**InsightFlow NLP** is an end-to-end Natural Language Processing system that automates text analysis through three core capabilities: **sentiment classification**, **named entity recognition (NER)**, and **topic modeling**. The system processes both real-time and batch inputs via a REST API, and visualizes results through an interactive dashboard.

Built for engineering teams that need to extract structured insights from unstructured text at scale — product reviews, customer feedback, support tickets, or social media mentions.

### Business Problem

Organizations generate and receive large volumes of unstructured text daily. Manually extracting actionable insights is infeasible at scale. InsightFlow NLP automates this process to answer:

- **What do customers feel** about products or services? *(Sentiment Analysis)*
- **Which entities** (people, companies, locations) are mentioned most? *(NER)*
- **What themes** dominate the feedback? *(Topic Modeling)*

---

## Key Features

| Feature | Description |
|---------|-------------|
| **Sentiment Analysis** | RoBERTa-based classifier (`cardiffnlp/twitter-roberta-base-sentiment-latest`) pre-trained on 124M+ tweets. Classifies text as positive, neutral, or negative with confidence scores. |
| **Named Entity Recognition** | spaCy transformer pipeline (`en_core_web_trf`) detecting 18+ entity types: persons, organizations, locations, dates, monetary values, products, and more. |
| **Topic Modeling** | Gensim LDA with automated coherence scoring (C_v metric) for theme discovery across document collections. |
| **REST API** | FastAPI with 8 endpoints, automatic Swagger/ReDoc documentation, async processing, and input validation via Pydantic. |
| **Interactive Dashboard** | Streamlit application with Plotly charts, word clouds, and real-time analysis capabilities. |
| **Batch Processing** | Process up to 500 texts per request via JSON or CSV file upload. |
| **Fine-Tuning Pipeline** | HuggingFace Trainer integration for domain-specific model adaptation with mixed precision (fp16) support. |
| **Docker Deployment** | Multi-container setup with Docker Compose — one command to deploy the full system. |
| **CI/CD Pipeline** | GitHub Actions workflow: lint (Ruff) &rarr; test (pytest) &rarr; build (Docker). |

---

## Architecture

<p align="center">
  <img src="docs/screenshots/architecture.png" alt="System Architecture" width="850">
</p>

### Technology Stack

| Layer | Component | Technology | Justification |
|-------|-----------|-----------|---------------|
| **Models** | Sentiment | `cardiffnlp/twitter-roberta-base-sentiment-latest` | Pre-trained on 124M tweets, high F1 on informal text, fine-tunable |
| **Models** | NER | spaCy `en_core_web_trf` | Transformer-based, state-of-the-art English NER, 18+ entity types |
| **Models** | Topics | Gensim LDA | Efficient LDA implementation, coherence metrics, no GPU required |
| **Service** | API | FastAPI + Uvicorn | Async-native, Pydantic validation, auto-generated docs |
| **Service** | Dashboard | Streamlit + Plotly | Rapid interactive prototyping, no frontend JS needed |
| **Data** | Dataset | Amazon Reviews Multi (HuggingFace) | Real reviews with 1-5 star ratings, rich in entities and topics |
| **Infra** | Containers | Docker Compose | Reproducible multi-service deployment |
| **Infra** | CI/CD | GitHub Actions | Automated lint &rarr; test &rarr; build pipeline |

### Data Flow

```
1. INGESTION    Amazon Reviews (HuggingFace Hub) or User Input (text/CSV)
                              |
2. PREPROCESSING   Unicode normalization -> HTML removal -> URL removal -> whitespace cleanup
                              |
3. ANALYSIS        Sentiment (RoBERTa) | NER (spaCy) | Topics (LDA) — processed in parallel
                              |
4. OUTPUT          JSON response via API  +  Interactive visualizations via Dashboard
```

---

## API Reference

<p align="center">
  <img src="docs/screenshots/api_endpoints.png" alt="API Endpoints" width="850">
</p>

### Endpoints

| Method | Endpoint | Description | Latency |
|--------|----------|-------------|---------|
| `GET` | `/health` | Service health check with model availability status | < 10ms |
| `POST` | `/analyze/sentiment` | Single text sentiment classification | ~170ms |
| `POST` | `/analyze/ner` | Named entity extraction from text | ~150ms |
| `POST` | `/analyze/topics` | Topic distribution for a single document | ~50ms |
| `GET` | `/analyze/topics/list` | List all discovered topics with top words | < 10ms |
| `POST` | `/analyze/full` | Combined analysis (sentiment + NER + topics) | ~370ms |
| `POST` | `/analyze/batch` | Batch analysis via JSON (max 500 texts) | varies |
| `POST` | `/analyze/batch/csv` | Batch analysis via CSV file upload | varies |

### Example: Full Analysis

**Request:**
```bash
curl -X POST http://localhost:8000/analyze/full \
  -H "Content-Type: application/json" \
  -d '{"text": "Apple released an amazing new iPhone in San Francisco last week."}'
```

**Response:**
```json
{
  "text": "Apple released an amazing new iPhone in San Francisco last week.",
  "sentiment": {
    "label": "positive",
    "score": 0.9234,
    "raw_label": "positive"
  },
  "ner": {
    "entities": [
      {"text": "Apple", "label": "ORG", "start": 0, "end": 5},
      {"text": "iPhone", "label": "PRODUCT", "start": 35, "end": 41},
      {"text": "San Francisco", "label": "GPE", "start": 45, "end": 58},
      {"text": "last week", "label": "DATE", "start": 59, "end": 68}
    ],
    "entity_counts": {"ORG": 1, "PRODUCT": 1, "GPE": 1, "DATE": 1},
    "total_entities": 4
  },
  "topics": {
    "topics": [
      {"topic_id": 7, "probability": 0.45},
      {"topic_id": 2, "probability": 0.30}
    ],
    "dominant_topic": 7
  }
}
```

### Example: Batch Processing

```bash
curl -X POST http://localhost:8000/analyze/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["Great product!", "Terrible quality.", "Average item."]}'
```

### Example: CSV Upload

```bash
curl -X POST http://localhost:8000/analyze/batch/csv \
  -F "file=@reviews.csv"
```

> The CSV must contain a `text` column. Maximum 500 rows per request.

### Interactive Documentation

Once the API is running, access the auto-generated documentation:

- **Swagger UI:** http://localhost:8000/docs
- **ReDoc:** http://localhost:8000/redoc

---

## Installation

### Prerequisites

| Requirement | Version | Notes |
|-------------|---------|-------|
| Python | 3.11+ | Required for all local setups |
| pip | 21.0+ | Package installer |
| Git | 2.30+ | Version control |
| Docker | 20.10+ | Only for containerized deployment |
| Docker Compose | 2.0+ | Only for containerized deployment |
| Disk Space | ~5 GB | Models + dependencies |
| RAM | 4 GB minimum | 8 GB recommended for batch processing |

### Option A: Docker Deployment (Recommended)

The fastest way to run the full system. No Python setup required.

<details>
<summary><strong>Windows</strong></summary>

1. Install [Docker Desktop for Windows](https://docs.docker.com/desktop/install/windows-install/)
2. Ensure WSL 2 backend is enabled (Docker Desktop Settings &rarr; General &rarr; Use WSL 2)
3. Open **PowerShell** and run:

```powershell
git clone https://github.com/your-username/insightflow-nlp.git
cd insightflow-nlp

copy .env.example .env

docker compose up --build -d
```

4. Wait for the health check to pass (~2-3 minutes on first build):
```powershell
docker compose ps
```

5. Access the services:
   - API: http://localhost:8000/docs
   - Dashboard: http://localhost:8501

</details>

<details>
<summary><strong>Linux (Ubuntu/Debian)</strong></summary>

1. Install Docker Engine and Compose plugin:
```bash
sudo apt-get update
sudo apt-get install -y docker.io docker-compose-plugin
sudo usermod -aG docker $USER
newgrp docker
```

2. Clone and start:
```bash
git clone https://github.com/your-username/insightflow-nlp.git
cd insightflow-nlp

cp .env.example .env

docker compose up --build -d
```

3. Verify:
```bash
docker compose ps
curl http://localhost:8000/health
```

</details>

<details>
<summary><strong>macOS</strong></summary>

1. Install [Docker Desktop for Mac](https://docs.docker.com/desktop/install/mac-install/)
2. Open **Terminal** and run:

```bash
git clone https://github.com/your-username/insightflow-nlp.git
cd insightflow-nlp

cp .env.example .env

docker compose up --build -d
```

3. Verify:
```bash
docker compose ps
curl http://localhost:8000/health
```

</details>

### Option B: Local Development Setup

For contributors and developers who want to run the project without Docker.

<details>
<summary><strong>Windows</strong></summary>

1. Install [Python 3.11+](https://www.python.org/downloads/) (check "Add Python to PATH" during installation)

2. Open **PowerShell** and clone the repository:
```powershell
git clone https://github.com/your-username/insightflow-nlp.git
cd insightflow-nlp
```

3. Create and activate a virtual environment:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

> If you get an execution policy error, run: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

4. Install dependencies:
```powershell
pip install -r requirements-dev.txt
python -m spacy download en_core_web_trf
```

5. Configure environment:
```powershell
copy .env.example .env
```

6. Download data, train topic model, and start services:
```powershell
python scripts/download_data.py
python scripts/train_topics.py

# Terminal 1 - Start API
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2 - Start Dashboard
streamlit run src/dashboard/app.py --server.port 8501
```

</details>

<details>
<summary><strong>Linux (Ubuntu/Debian)</strong></summary>

1. Install system dependencies:
```bash
sudo apt-get update
sudo apt-get install -y python3.11 python3.11-venv python3-pip git
```

2. Clone and set up:
```bash
git clone https://github.com/your-username/insightflow-nlp.git
cd insightflow-nlp

python3.11 -m venv .venv
source .venv/bin/activate

pip install -r requirements-dev.txt
python -m spacy download en_core_web_trf

cp .env.example .env
```

3. Download data and train:
```bash
make data
make train-topics
```

4. Start services:
```bash
# Terminal 1
make api

# Terminal 2
make dashboard
```

</details>

<details>
<summary><strong>macOS</strong></summary>

1. Install Python via Homebrew:
```bash
brew install python@3.11 git
```

2. Clone and set up:
```bash
git clone https://github.com/your-username/insightflow-nlp.git
cd insightflow-nlp

python3.11 -m venv .venv
source .venv/bin/activate

pip install -r requirements-dev.txt
python -m spacy download en_core_web_trf

cp .env.example .env
```

3. Download data and train:
```bash
make data
make train-topics
```

4. Start services:
```bash
# Terminal 1
make api

# Terminal 2
make dashboard
```

</details>

---

## Usage

### Real-Time Analysis via Dashboard

1. Open http://localhost:8501
2. Select the analysis type from the sidebar (Sentiment, Entities, Topics, or Batch)
3. Enter or paste text in the input area
4. View results with interactive charts

### Programmatic Access via API

```python
import httpx

API_URL = "http://localhost:8000"

# Single text analysis
response = httpx.post(f"{API_URL}/analyze/full", json={
    "text": "The battery life on this Samsung phone is incredible, lasts two full days."
})
result = response.json()

print(f"Sentiment: {result['sentiment']['label']} ({result['sentiment']['score']:.2f})")
print(f"Entities:  {[(e['text'], e['label']) for e in result['ner']['entities']]}")
print(f"Topic:     {result['topics']['dominant_topic']}")
```

```
Sentiment: positive (0.95)
Entities:  [('Samsung', 'ORG'), ('two full days', 'DATE')]
Topic:     1
```

### Batch Processing

```python
import httpx

texts = [
    "Excellent build quality, worth every penny!",
    "Stopped working after one week. Very disappointed.",
    "It's okay, nothing special for the price.",
]

response = httpx.post(f"{API_URL}/analyze/batch", json={"texts": texts})
results = response.json()

for item in results["results"]:
    print(f"{item['sentiment']['label']:>8} | {item['text'][:50]}")
```

```
positive | Excellent build quality, worth every penny!
negative | Stopped working after one week. Very disappointed.
 neutral | It's okay, nothing special for the price.
```

---

## Configuration

All settings are managed through environment variables (`.env` file) with sensible defaults:

```bash
# Model Configuration
SENTIMENT_MODEL=cardiffnlp/twitter-roberta-base-sentiment-latest
SPACY_MODEL=en_core_web_trf
LDA_NUM_TOPICS=10
RANDOM_SEED=42

# API Configuration
API_HOST=0.0.0.0
API_PORT=8000
API_WORKERS=1

# Paths
DATA_DIR=./data
MODELS_DIR=./models

# Dashboard
API_BASE_URL=http://localhost:8000
STREAMLIT_PORT=8501

# Optional
HF_TOKEN=                    # Only needed for gated HuggingFace models
```

See [.env.example](.env.example) for the complete template.

---

## Performance

### System Metrics

<p align="center">
  <img src="docs/screenshots/metrics_dashboard.png" alt="Performance Metrics" width="850">
</p>

### Sentiment Analysis Results

<p align="center">
  <img src="docs/screenshots/sentiment_performance.png" alt="Sentiment Performance" width="850">
</p>

### Evaluation Summary

Evaluated on 5,000 balanced test samples (Amazon product reviews) using the pre-trained model without fine-tuning:

| Metric | Result | Target | Status |
|--------|--------|--------|--------|
| **Accuracy** | 69.7% | >= 85% | Below target (pre fine-tuning) |
| **F1 Macro** | 0.615 | >= 0.83 | Below target (pre fine-tuning) |
| **F1 Weighted** | 0.683 | — | — |
| **Topic Coherence (C_v)** | 0.527 | >= 0.45 | **Exceeded** |
| **API Latency** | 171ms/req | < 500ms | **Exceeded** |
| **Throughput** | 350 samples/min | >= 100/min | **Exceeded** |

#### Per-Class Breakdown

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Negative | 0.72 | 0.81 | 0.76 | 1,989 |
| Neutral | 0.33 | 0.24 | 0.28 | 996 |
| Positive | 0.80 | 0.82 | 0.81 | 2,015 |

> **Note:** The pre-trained model was designed for Twitter/social media text. Sentiment accuracy on product reviews is expected to improve significantly after domain-specific fine-tuning using the included pipeline (`make fine-tune`). The neutral class is inherently ambiguous and consistently the hardest to classify across NLP benchmarks.

### Operational Metrics

| Metric | Value |
|--------|-------|
| API cold start (model loading) | ~15s |
| API warm request (sentiment) | ~170ms |
| API warm request (NER) | ~150ms |
| API warm request (topics) | ~50ms |
| API full analysis (all 3) | ~370ms |
| Docker image size (API) | ~4.5 GB |
| Docker image size (Dashboard) | ~1.2 GB |

---

## Project Structure

```
insightflow-nlp/
├── src/
│   ├── config.py                     # Centralized settings (Pydantic BaseSettings)
│   ├── data/
│   │   ├── downloader.py             # HuggingFace dataset ingestion
│   │   ├── preprocessor.py           # Text cleaning and normalization
│   │   └── splitter.py               # Stratified train/val/test split
│   ├── models/
│   │   ├── sentiment.py              # RoBERTa sentiment wrapper
│   │   ├── ner.py                    # spaCy NER wrapper
│   │   ├── topics.py                 # Gensim LDA wrapper
│   │   └── fine_tune.py              # HuggingFace Trainer fine-tuning
│   ├── api/
│   │   ├── main.py                   # FastAPI app + lifespan events
│   │   ├── schemas.py                # Pydantic request/response models
│   │   ├── dependencies.py           # Model loading as dependencies
│   │   └── routes/
│   │       ├── sentiment.py          # POST /analyze/sentiment
│   │       ├── ner.py                # POST /analyze/ner
│   │       ├── topics.py             # POST /analyze/topics
│   │       ├── analyze.py            # POST /analyze/full
│   │       ├── batch.py              # POST /analyze/batch + CSV upload
│   │       └── health.py             # GET /health
│   └── dashboard/
│       ├── app.py                    # Streamlit main application
│       ├── pages/                    # Dashboard pages
│       └── components/               # Reusable chart components
├── tests/
│   ├── unit/                         # Model and preprocessor tests
│   └── integration/                  # API endpoint and pipeline tests
├── scripts/
│   ├── download_data.py              # Data pipeline script
│   ├── download_models.py            # Model pre-download for Docker
│   ├── train_topics.py               # LDA training script
│   └── evaluate.py                   # Performance evaluation
├── notebooks/                        # Jupyter experiments (EDA, analysis, fine-tuning)
├── data/sample/                      # Sample dataset for demos and tests
├── docker-compose.yml                # Multi-container orchestration
├── Dockerfile.api                    # API container image
├── Dockerfile.dashboard              # Dashboard container image
├── Makefile                          # Development commands
├── pyproject.toml                    # Project configuration
├── requirements.txt                  # Production dependencies
└── requirements-dev.txt              # Development dependencies
```

---

## Development

### Available Make Commands

| Command | Description |
|---------|-------------|
| `make install` | Install production dependencies |
| `make install-dev` | Install development dependencies |
| `make setup` | Full setup (dependencies + data + models) |
| `make data` | Download and preprocess dataset |
| `make train-topics` | Train LDA topic model |
| `make fine-tune` | Fine-tune sentiment model (GPU recommended) |
| `make evaluate` | Generate performance evaluation report |
| `make api` | Start FastAPI server (development mode with reload) |
| `make dashboard` | Start Streamlit dashboard |
| `make test` | Run all tests |
| `make test-unit` | Run unit tests only |
| `make test-integration` | Run integration tests only |
| `make test-cov` | Run tests with HTML coverage report |
| `make lint` | Run linters (Ruff + mypy) |
| `make format` | Auto-format code (Ruff) |
| `make docker-up` | Build and start Docker containers |
| `make docker-down` | Stop and remove containers |
| `make clean` | Remove all generated files |

### Running Tests

```bash
# All tests
make test

# Only fast tests (no model loading)
pytest tests/ -m "not slow" -v

# With coverage
make test-cov
```

### Code Quality

```bash
# Check linting
make lint

# Auto-fix formatting
make format
```

---

## Notebooks

The `notebooks/` directory contains Jupyter experiments for interactive exploration:

| Notebook | Purpose |
|----------|---------|
| `01_data_exploration.ipynb` | EDA: distributions, text statistics, word frequencies |
| `02_sentiment_analysis.ipynb` | Sentiment model testing and confidence analysis |
| `03_ner_analysis.ipynb` | Entity extraction experiments and type distributions |
| `04_topic_modeling.ipynb` | LDA training, coherence sweep, topic visualization |
| `05_fine_tuning.ipynb` | Full fine-tuning pipeline with evaluation |

---

## Platform-Specific Notes

### Windows

- **Makefile:** Requires `make` installed via [Chocolatey](https://chocolatey.org/) (`choco install make`) or [Git Bash](https://gitforwindows.org/). Alternatively, run the underlying commands directly in PowerShell.
- **Docker symlinks:** If you see symlink warnings from HuggingFace Hub, enable Developer Mode in Windows Settings &rarr; Privacy & Security &rarr; For developers.
- **PowerShell encoding:** If you see encoding issues, run: `$env:PYTHONIOENCODING = "utf-8"`
- **Long paths:** Enable long path support if you encounter path length errors: `git config --system core.longpaths true`

### Linux

- **GPU support:** For fine-tuning with CUDA, install [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) and add `deploy.resources.reservations.devices` to `docker-compose.yml`.
- **Memory:** LDA training on 40K+ documents requires ~2 GB RAM. Ensure swap is configured if running on low-memory instances.

### macOS

- **Apple Silicon (M1/M2/M3):** PyTorch with MPS backend is supported. The Docker images use x86 emulation via Rosetta 2, which may be slower. For best performance, use the local development setup.
- **Docker memory:** Increase Docker Desktop memory allocation to at least 4 GB (Settings &rarr; Resources &rarr; Memory).

---

## Contributing

Contributions are welcome. Please follow these guidelines:

1. **Fork** the repository
2. **Create a branch** for your feature: `git checkout -b feature/my-feature`
3. **Write tests** for new functionality
4. **Ensure all tests pass:** `make test`
5. **Check code quality:** `make lint`
6. **Commit** with clear messages following [Conventional Commits](https://www.conventionalcommits.org/)
7. **Open a Pull Request** with a description of changes

### Development Requirements

- Python 3.11+
- All dependencies in `requirements-dev.txt`
- Pre-commit hooks: Ruff linting and formatting

---

## License

This project is licensed under the **MIT License**. See [LICENSE](LICENSE) for details.

### Third-Party Licenses

| Component | License | Commercial Use |
|-----------|---------|----------------|
| RoBERTa (cardiffnlp) | Apache 2.0 | Permitted |
| spaCy | MIT | Permitted |
| Gensim | LGPL 2.1 | Compatible |
| FastAPI | MIT | Permitted |
| Streamlit | Apache 2.0 | Permitted |
| Amazon Reviews Dataset | HuggingFace Terms | Research/Portfolio |

---

<p align="center">
  Built with <a href="https://huggingface.co/transformers/">Transformers</a> &bull;
  <a href="https://spacy.io/">spaCy</a> &bull;
  <a href="https://fastapi.tiangolo.com/">FastAPI</a> &bull;
  <a href="https://streamlit.io/">Streamlit</a>
</p>
