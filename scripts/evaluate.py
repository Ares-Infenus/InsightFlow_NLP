"""Generate performance evaluation report."""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from loguru import logger
from sklearn.metrics import accuracy_score, classification_report, f1_score

from src.config import settings
from src.models.sentiment import SentimentAnalyzer


def evaluate_sentiment(test_df: pd.DataFrame) -> dict:
    """Evaluate sentiment model on test set."""
    logger.info("Evaluating sentiment model...")
    analyzer = SentimentAnalyzer()
    analyzer.load()

    texts = test_df["clean_text"].tolist()
    true_labels = test_df["sentiment_label"].tolist()

    # Measure latency
    start = time.time()
    predictions = analyzer.analyze_batch(texts, batch_size=32)
    elapsed = time.time() - start

    pred_labels = [p["label"] for p in predictions]

    # Metrics
    accuracy = accuracy_score(true_labels, pred_labels)
    f1_macro = f1_score(true_labels, pred_labels, average="macro")
    f1_weighted = f1_score(true_labels, pred_labels, average="weighted")

    report = classification_report(true_labels, pred_labels, output_dict=True)

    metrics = {
        "accuracy": round(accuracy, 4),
        "f1_macro": round(f1_macro, 4),
        "f1_weighted": round(f1_weighted, 4),
        "total_samples": len(texts),
        "latency_total_seconds": round(elapsed, 2),
        "latency_per_sample_ms": round(elapsed / len(texts) * 1000, 2),
        "throughput_samples_per_minute": round(len(texts) / elapsed * 60, 1),
        "classification_report": report,
    }

    logger.info(f"Accuracy: {accuracy:.4f}, F1 (macro): {f1_macro:.4f}")
    logger.info(f"Latency: {metrics['latency_per_sample_ms']}ms/sample")
    logger.info(f"Throughput: {metrics['throughput_samples_per_minute']} samples/min")

    return metrics


def main():
    """Run full evaluation and save report."""
    logger.info("=== Starting Evaluation ===")

    test_path = settings.processed_data_dir / "test.csv"
    if not test_path.exists():
        logger.error(f"Test data not found at {test_path}. Run `make data` first.")
        sys.exit(1)

    test_df = pd.read_csv(test_path)

    # Evaluate sentiment
    sentiment_metrics = evaluate_sentiment(test_df)

    # Save results
    results_dir = settings.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "sentiment": sentiment_metrics,
    }

    report_path = results_dir / "evaluation_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    logger.info(f"Evaluation report saved to {report_path}")
    logger.info("=== Evaluation complete ===")


if __name__ == "__main__":
    main()
