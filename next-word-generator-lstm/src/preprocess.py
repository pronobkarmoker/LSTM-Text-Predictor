"""Text cleaning, tokenization, and n-gram dataset preparation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.utils import to_categorical


@dataclass(frozen=True)
class PreparedData:
    """Container holding model-ready arrays and fitted preprocessing state."""

    features: np.ndarray
    labels: np.ndarray
    tokenizer: Tokenizer
    max_sequence_length: int
    vocabulary_size: int


class TextPreprocessor:
    """Prepare a text corpus for next-word language-model training."""

    def __init__(self, oov_token: str = "<OOV>") -> None:
        """Initialize a tokenizer that safely handles unseen inference words."""
        self.tokenizer = Tokenizer(oov_token=oov_token)

    @staticmethod
    def read_text(path: Path) -> str:
        """Read a UTF-8 corpus and raise a clear error for missing or empty data."""
        if not path.is_file():
            raise FileNotFoundError(
                f"Dataset not found at {path}. Add training text or pass --data."
            )
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError(f"Dataset is empty: {path}")
        return text

    @staticmethod
    def clean_text(text: str) -> str:
        """Lowercase text and remove punctuation while preserving word characters."""
        text = text.lower().replace("’", "'")
        text = re.sub(r"[^\w\s']", " ", text, flags=re.UNICODE)
        text = re.sub(r"(?<!\w)'|'(?!\w)", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def generate_sequences(self, text: str) -> list[list[int]]:
        """Fit the tokenizer and create n-grams within sentence boundaries."""
        raw_sentences = re.split(r"[.!?;:\n]+", text)
        sentences = [self.clean_text(sentence) for sentence in raw_sentences]
        sentences = [sentence for sentence in sentences if sentence]
        cleaned_corpus = " ".join(sentences)
        if len(cleaned_corpus.split()) < 2:
            raise ValueError("Dataset must contain at least two words.")
        self.tokenizer.fit_on_texts(sentences)
        sequences: list[list[int]] = []
        for token_list in self.tokenizer.texts_to_sequences(sentences):
            sequences.extend(
                token_list[:index] for index in range(2, len(token_list) + 1)
            )
        if not sequences:
            raise ValueError("Could not generate n-gram sequences from the dataset.")
        return sequences

    def prepare(self, path: Path) -> PreparedData:
        """Read a corpus and return padded features and one-hot target labels."""
        sequences = self.generate_sequences(self.read_text(path))
        max_length = max(len(sequence) for sequence in sequences)
        padded = pad_sequences(sequences, maxlen=max_length, padding="pre")
        features = padded[:, :-1]
        targets = padded[:, -1]
        vocabulary_size = len(self.tokenizer.word_index) + 1
        labels = to_categorical(targets, num_classes=vocabulary_size)
        return PreparedData(
            features=features,
            labels=labels,
            tokenizer=self.tokenizer,
            max_sequence_length=max_length,
            vocabulary_size=vocabulary_size,
        )
