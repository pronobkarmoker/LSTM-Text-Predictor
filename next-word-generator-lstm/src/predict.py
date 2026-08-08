"""Load trained artifacts and provide next-word prediction utilities."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from tensorflow import keras
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer, tokenizer_from_json

try:
    from .preprocess import TextPreprocessor
    from .utils import (
        DEFAULT_METADATA_PATH,
        DEFAULT_MODEL_PATH,
        DEFAULT_TOKENIZER_PATH,
        load_json,
    )
except ImportError:
    from preprocess import TextPreprocessor
    from utils import (
        DEFAULT_METADATA_PATH,
        DEFAULT_MODEL_PATH,
        DEFAULT_TOKENIZER_PATH,
        load_json,
    )


class NextWordPredictor:
    """High-level inference API backed by saved Keras artifacts."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
        metadata_path: Path = DEFAULT_METADATA_PATH,
    ) -> None:
        """Load the model, tokenizer, and training metadata automatically."""
        artifact_paths = (model_path, tokenizer_path, metadata_path)
        missing = [path for path in artifact_paths if not path.is_file()]
        if missing:
            files = ", ".join(str(path) for path in missing)
            raise FileNotFoundError(
                f"Missing trained artifact(s): {files}. "
                "Run python src/train.py first."
            )
        self.model = keras.models.load_model(model_path)
        tokenizer_data = load_json(tokenizer_path)
        self.tokenizer: Tokenizer = tokenizer_from_json(json.dumps(tokenizer_data))
        metadata = load_json(metadata_path)
        self.max_sequence_length = int(metadata["max_sequence_length"])
        self.index_word = {
            index: word for word, index in self.tokenizer.word_index.items()
        }

    def _probabilities(self, sentence: str) -> np.ndarray:
        """Convert an input sentence into a probability vector over the vocabulary."""
        cleaned = TextPreprocessor.clean_text(sentence)
        if not cleaned:
            raise ValueError("Enter a sentence containing at least one word.")
        sequence = self.tokenizer.texts_to_sequences([cleaned])[0]
        padded = pad_sequences(
            [sequence],
            maxlen=self.max_sequence_length - 1,
            padding="pre",
            truncating="pre",
        )
        return self.model.predict(padded, verbose=0)[0]

    def predict_top_k(self, sentence: str, k: int = 5) -> list[tuple[str, float]]:
        """Return the k most probable next words and their probabilities."""
        if k < 1:
            raise ValueError("k must be at least 1.")
        probabilities = self._probabilities(sentence)
        candidates = [
            index
            for index in np.argsort(probabilities)[::-1]
            if index in self.index_word
        ]
        return [
            (self.index_word[index], float(probabilities[index]))
            for index in candidates[: min(k, len(candidates))]
        ]

    def predict_next_word(self, sentence: str) -> str:
        """Return the single most probable next word for a sentence."""
        predictions = self.predict_top_k(sentence, k=1)
        if not predictions:
            raise RuntimeError("The model did not return a valid vocabulary word.")
        return predictions[0][0]

    def generate_text(self, seed_text: str, num_words: int) -> str:
        """Append likely words while avoiding short repetitive decoding loops."""
        if num_words < 0:
            raise ValueError("num_words cannot be negative.")
        generated = seed_text.strip()
        if not generated:
            raise ValueError("Seed text cannot be empty.")
        for _ in range(num_words):
            recent_words = TextPreprocessor.clean_text(generated).split()[-3:]
            candidates = self.predict_top_k(generated, k=10)
            next_word = next(
                (
                    word
                    for word, _ in candidates
                    if word not in recent_words and word != "<OOV>"
                ),
                candidates[0][0],
            )
            generated = f"{generated} {next_word}"
        return generated


_DEFAULT_PREDICTOR: NextWordPredictor | None = None


def _get_default_predictor() -> NextWordPredictor:
    """Create and cache the default predictor on first use."""
    global _DEFAULT_PREDICTOR
    if _DEFAULT_PREDICTOR is None:
        _DEFAULT_PREDICTOR = NextWordPredictor()
    return _DEFAULT_PREDICTOR


def predict_next_word(sentence: str) -> str:
    """Predict one next word using artifacts in the default models directory."""
    return _get_default_predictor().predict_next_word(sentence)


def predict_top_k(sentence: str, k: int = 5) -> list[tuple[str, float]]:
    """Predict top-k next words using artifacts in the default models directory."""
    return _get_default_predictor().predict_top_k(sentence, k)


def generate_text(seed_text: str, num_words: int) -> str:
    """Generate text using artifacts in the default models directory."""
    return _get_default_predictor().generate_text(seed_text, num_words)


def build_parser() -> argparse.ArgumentParser:
    """Create the prediction command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Interact with a trained next-word model."
    )
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--tokenizer-path", type=Path, default=DEFAULT_TOKENIZER_PATH)
    parser.add_argument("--metadata-path", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--generate-words", type=int, default=10)
    return parser


def interactive_session(predictor: NextWordPredictor, k: int, num_words: int) -> None:
    """Run a terminal loop displaying next-word and generated-text results."""
    print("Next-word predictor ready. Enter a sentence, or type 'quit' to exit.")
    while True:
        try:
            sentence = input("\nSentence: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return
        if sentence.lower() in {"quit", "exit"}:
            print("Goodbye!")
            return
        if not sentence:
            print("Please enter at least one word.")
            continue
        try:
            results = predictor.predict_top_k(sentence, k)
            print(f"Predicted next word: {results[0][0]}")
            print(f"Top {len(results)} predictions:")
            for rank, (word, probability) in enumerate(results, start=1):
                print(f"  {rank}. {word:<20} {probability:.2%}")
            print(f"Generated sentence: {predictor.generate_text(sentence, num_words)}")
        except (ValueError, RuntimeError) as error:
            print(f"Prediction error: {error}")


def main() -> int:
    """Load custom artifact paths and launch interactive prediction."""
    args = build_parser().parse_args()
    try:
        if args.top_k < 1 or args.generate_words < 0:
            raise ValueError(
                "--top-k must be positive and --generate-words cannot be negative."
            )
        predictor = NextWordPredictor(
            args.model_path, args.tokenizer_path, args.metadata_path
        )
        interactive_session(predictor, args.top_k, args.generate_words)
        return 0
    except (FileNotFoundError, ValueError, OSError) as error:
        print(f"Prediction error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
