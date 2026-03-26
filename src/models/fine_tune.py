"""Fine-tuning pipeline for sentiment model using HuggingFace Trainer."""

from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Dataset
from loguru import logger
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from src.config import settings

LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


def compute_metrics(eval_pred):
    """Compute accuracy and F1 for evaluation."""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1_macro": f1_score(labels, predictions, average="macro"),
        "f1_weighted": f1_score(labels, predictions, average="weighted"),
    }


def prepare_dataset(df: pd.DataFrame, tokenizer, max_length: int = 512) -> Dataset:
    """Convert DataFrame to tokenized HuggingFace Dataset."""
    dataset = Dataset.from_pandas(
        df[["clean_text", "sentiment_label"]].rename(
            columns={"clean_text": "text", "sentiment_label": "label"}
        )
    )

    dataset = dataset.map(
        lambda x: {"label": LABEL2ID[x["label"]]},
    )

    dataset = dataset.map(
        lambda x: tokenizer(
            x["text"], truncation=True, padding="max_length", max_length=max_length
        ),
        batched=True,
    )

    return dataset


def fine_tune(
    train_csv: Path | None = None,
    val_csv: Path | None = None,
    output_dir: Path | None = None,
    epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
):
    """Fine-tune sentiment model on custom data.

    Args:
        train_csv: Path to training CSV.
        val_csv: Path to validation CSV.
        output_dir: Where to save fine-tuned model.
        epochs: Number of training epochs.
        batch_size: Training batch size.
        learning_rate: Learning rate.
    """
    train_csv = train_csv or settings.processed_data_dir / "train.csv"
    val_csv = val_csv or settings.processed_data_dir / "val.csv"
    output_dir = output_dir or settings.sentiment_model_dir

    logger.info("Loading data for fine-tuning...")
    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)

    logger.info(f"Train size: {len(train_df)}, Val size: {len(val_df)}")

    # Load tokenizer and model
    model_name = settings.sentiment_model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )

    # Prepare datasets
    train_dataset = prepare_dataset(train_df, tokenizer)
    val_dataset = prepare_dataset(val_df, tokenizer)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        learning_rate=learning_rate,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_steps=50,
        seed=settings.random_seed,
        fp16=False,  # Set True if GPU available
        report_to="none",
    )

    # Train
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )

    logger.info("Starting fine-tuning...")
    trainer.train()

    # Save best model
    trainer.save_model(str(output_dir / "best"))
    tokenizer.save_pretrained(str(output_dir / "best"))

    # Evaluate
    metrics = trainer.evaluate()
    logger.info(f"Final evaluation metrics: {metrics}")

    return metrics


if __name__ == "__main__":
    fine_tune()
