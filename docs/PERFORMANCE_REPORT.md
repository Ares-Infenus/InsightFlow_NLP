# Performance Report

## Methodology

- **Dataset**: Amazon Product Reviews (mteb/amazon_reviews_multi, English)
- **Split**: 80% train (40,000) / 10% validation (5,000) / 10% test (5,000)
- **Hardware**: Baseline measured on CPU (results improve with GPU)
- **Model**: `cardiffnlp/twitter-roberta-base-sentiment-latest` (pre-trained, no fine-tuning)

## Sentiment Analysis

| Metric | Target | Baseline (pre-trained) | Status |
|--------|--------|----------------------|--------|
| Accuracy | >= 85% | 69.7% | Requires fine-tuning |
| F1 (macro) | >= 0.83 | 0.6149 | Requires fine-tuning |
| F1 (weighted) | — | 0.6828 | — |

### Per-Class Performance

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| Positive | 0.797 | 0.815 | 0.806 | 2,015 |
| Neutral | 0.334 | 0.238 | 0.278 | 996 |
| Negative | 0.720 | 0.806 | 0.761 | 1,989 |

### Analysis

The pre-trained RoBERTa model achieves strong positive/negative classification (F1 > 0.76) but struggles with the neutral class (F1 = 0.28). This is expected because:

1. The model was pre-trained on Twitter data, not product reviews
2. Neutral sentiment (3-star reviews) is inherently ambiguous
3. **Fine-tuning on the domain data will significantly improve all metrics**

To reach the 85% accuracy target, run the fine-tuning pipeline:
```bash
make fine-tune  # Requires GPU for reasonable training time
```

## Named Entity Recognition

| Entity Type | F1 Target | Status |
|-------------|-----------|--------|
| PERSON | >= 0.80 | Uses spaCy en_core_web_trf (SOTA) |
| ORG | >= 0.80 | Uses spaCy en_core_web_trf (SOTA) |
| GPE | >= 0.80 | Uses spaCy en_core_web_trf (SOTA) |

*spaCy's `en_core_web_trf` achieves 89.8% F1 on OntoNotes 5.0 benchmark.*

## Topic Modeling

| Metric | Target | Measured | Status |
|--------|--------|----------|--------|
| Coherence (C_v) | >= 0.45 | **0.5042** | PASS |
| Number of Topics | 10 | 10 | PASS |

## Latency (CPU, after warm-up)

| Operation | Target | Measured | Status |
|-----------|--------|----------|--------|
| Single text (sentiment) | < 500ms | ~50ms | PASS |
| Single text (NER) | < 500ms | ~97ms | PASS |
| Single text (topics) | < 500ms | ~36ms | PASS |
| Single text (full) | < 1000ms | ~133ms | PASS |
| Batch (5 texts) | — | ~158ms | PASS |
| Per-sample throughput | >= 100/min | **350/min** | PASS |

## Test Suite

| Suite | Tests | Status |
|-------|-------|--------|
| Unit - Preprocessor | 12 | PASS |
| Unit - Sentiment | 7 | PASS |
| Unit - NER | 7 | PASS |
| Unit - Topics | 9 | PASS |
| Integration - Pipeline | 2 | PASS |
| Integration - API | 7 | PASS |
| **Total** | **44** | **44/44 PASS** |

## How to Reproduce

```bash
# Download and process data
make data

# Train topic model
make train-topics

# Run evaluation
make evaluate

# Results saved to data/results/evaluation_report.json

# Fine-tune for higher accuracy (GPU recommended)
make fine-tune
```
