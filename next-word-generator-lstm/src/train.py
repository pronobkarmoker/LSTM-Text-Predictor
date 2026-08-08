"""Command-line training entry point for the next-word LSTM model."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tensorflow import keras

try:
    from .model import LSTMLanguageModel
    from .preprocess import TextPreprocessor
    from .utils import (
        DEFAULT_DATA_PATH,
        DEFAULT_METADATA_PATH,
        DEFAULT_MODEL_PATH,
        DEFAULT_TOKENIZER_PATH,
        describe_compute_devices,
        ensure_parent_directory,
        save_json,
        set_random_seed,
    )
except ImportError:
    from model import LSTMLanguageModel
    from preprocess import TextPreprocessor
    from utils import (
        DEFAULT_DATA_PATH,
        DEFAULT_METADATA_PATH,
        DEFAULT_MODEL_PATH,
        DEFAULT_TOKENIZER_PATH,
        describe_compute_devices,
        ensure_parent_directory,
        save_json,
        set_random_seed,
    )


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration values used by a training run."""

    data_path: Path
    model_path: Path
    tokenizer_path: Path
    metadata_path: Path
    epochs: int
    batch_size: int
    embedding_dim: int
    lstm_units: int
    dropout_rate: float
    learning_rate: float
    patience: int
    validation_split: float
    seed: int


class Trainer:
    """Coordinate preprocessing, model construction, training, and saving."""

    def __init__(self, config: TrainingConfig) -> None:
        """Initialize the trainer with an immutable configuration."""
        self.config = config

    def train(self) -> keras.callbacks.History:
        """Train the model, persist artifacts, and return the Keras history."""
        set_random_seed(self.config.seed)
        print(describe_compute_devices())
        print(f"Loading dataset: {self.config.data_path}")

        prepared = TextPreprocessor().prepare(self.config.data_path)
        print(
            f"Prepared {len(prepared.features):,} sequences | "
            f"vocabulary: {prepared.vocabulary_size:,} words | "
            f"maximum sequence length: {prepared.max_sequence_length}"
        )

        model = LSTMLanguageModel(
            vocabulary_size=prepared.vocabulary_size,
            input_length=prepared.max_sequence_length - 1,
            embedding_dim=self.config.embedding_dim,
            lstm_units=self.config.lstm_units,
            dropout_rate=self.config.dropout_rate,
            learning_rate=self.config.learning_rate,
        ).build()
        model.summary()

        ensure_parent_directory(self.config.model_path)
        callbacks: list[keras.callbacks.Callback] = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=self.config.patience,
                restore_best_weights=True,
                verbose=1,
            ),
            keras.callbacks.ModelCheckpoint(
                filepath=self.config.model_path,
                monitor="val_loss",
                save_best_only=True,
                verbose=1,
            ),
        ]
        # Keras reserves the final samples for validation before shuffling. Apply a
        # seeded permutation first so validation represents the complete corpus.
        permutation = np.random.default_rng(self.config.seed).permutation(
            len(prepared.features)
        )
        features = prepared.features[permutation]
        labels = prepared.labels[permutation]
        history = model.fit(
            features,
            labels,
            epochs=self.config.epochs,
            batch_size=self.config.batch_size,
            validation_split=self.config.validation_split,
            callbacks=callbacks,
            verbose=1,
            shuffle=True,
        )

        # EarlyStopping restores the best weights; this also handles runs too short
        # for ModelCheckpoint to improve beyond its first saved epoch.
        model.save(self.config.model_path)
        tokenizer_data = json.loads(prepared.tokenizer.to_json())
        save_json(tokenizer_data, self.config.tokenizer_path)
        save_json(
            {
                "max_sequence_length": prepared.max_sequence_length,
                "vocabulary_size": prepared.vocabulary_size,
                "seed": self.config.seed,
            },
            self.config.metadata_path,
        )
        final_loss = history.history["loss"][-1]
        final_accuracy = history.history["accuracy"][-1]
        print(
            f"Training complete | loss: {final_loss:.4f} | "
            f"accuracy: {final_accuracy:.4f}"
        )
        print(f"Model saved to: {self.config.model_path}")
        print(f"Tokenizer saved to: {self.config.tokenizer_path}")
        return history


def build_parser() -> argparse.ArgumentParser:
    """Create the training command-line argument parser."""
    parser = argparse.ArgumentParser(description="Train an LSTM next-word predictor.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--tokenizer-path", type=Path, default=DEFAULT_TOKENIZER_PATH)
    parser.add_argument("--metadata-path", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--embedding-dim", type=int, default=100)
    parser.add_argument("--lstm-units", type=int, choices=range(128, 151), default=150)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--validation-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def validate_args(args: argparse.Namespace) -> None:
    """Reject invalid numeric CLI arguments with actionable messages."""
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 0:
        raise ValueError(
            "Epochs and batch size must be positive; patience cannot be negative."
        )
    if args.embedding_dim < 1 or args.learning_rate <= 0:
        raise ValueError("Embedding dimension and learning rate must be positive.")
    if not 0 <= args.dropout < 1 or not 0 < args.validation_split < 1:
        raise ValueError("Dropout must be [0, 1), and validation split must be (0, 1).")


def main() -> int:
    """Parse command-line options and execute a training run."""
    try:
        args = build_parser().parse_args()
        validate_args(args)
        config = TrainingConfig(
            data_path=args.data,
            model_path=args.model_path,
            tokenizer_path=args.tokenizer_path,
            metadata_path=args.metadata_path,
            epochs=args.epochs,
            batch_size=args.batch_size,
            embedding_dim=args.embedding_dim,
            lstm_units=args.lstm_units,
            dropout_rate=args.dropout,
            learning_rate=args.learning_rate,
            patience=args.patience,
            validation_split=args.validation_split,
            seed=args.seed,
        )
        Trainer(config).train()
        return 0
    except (FileNotFoundError, ValueError, OSError) as error:
        print(f"Training error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
