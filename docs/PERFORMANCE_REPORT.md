# Performance Report

## Methodology

- **Dataset**: Amazon Product Reviews (Electronics category)
- **Split**: 80% train / 10% validation / 10% test
- **Hardware**: Results vary by hardware. Baseline measured on CPU.

## Sentiment Analysis

| Metric | Target | Baseline (pre-trained) |
|--------|--------|----------------------|
| Accuracy | ≥ 85% | TBD (run `make evaluate`) |
| F1 (macro) | ≥ 0.83 | TBD |
| F1 (weighted) | — | TBD |

### Per-Class Performance

| Class | Precision | Recall | F1 |
|-------|-----------|--------|-----|
| Positive | TBD | TBD | TBD |
| Neutral | TBD | TBD | TBD |
| Negative | TBD | TBD | TBD |

## Named Entity Recognition

| Entity Type | F1 Target |
|-------------|-----------|
| PERSON | ≥ 0.80 |
| ORG | ≥ 0.80 |
| GPE | ≥ 0.80 |

*Note: NER uses spaCy's pre-trained `en_core_web_trf` model. See spaCy docs for benchmark results.*

## Topic Modeling

| Metric | Target |
|--------|--------|
| Coherence (C_v) | ≥ 0.45 |
| Number of Topics | 10 (configurable) |

## Latency

| Operation | Target | Measured |
|-----------|--------|----------|
| Single text (sentiment) | < 500ms | TBD |
| Single text (NER) | < 500ms | TBD |
| Single text (full) | < 1000ms | TBD |
| Batch (100 texts) | < 60s | TBD |

## How to Reproduce

```bash
# Download and process data
make data

# Run evaluation
make evaluate

# Results saved to data/results/evaluation_report.json
```
