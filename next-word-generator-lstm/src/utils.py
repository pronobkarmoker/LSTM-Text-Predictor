"""Shared utilities for reproducibility, paths, and artifact persistence."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "dataset.txt"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "next_word_lstm.keras"
DEFAULT_TOKENIZER_PATH = PROJECT_ROOT / "models" / "tokenizer.json"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "metadata.json"


def set_random_seed(seed: int) -> None:
    """Seed Python, NumPy, and TensorFlow for reproducible experiments."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)
        try:
            tf.config.experimental.enable_op_determinism()
        except (AttributeError, RuntimeError):
            pass
    except ImportError:
        pass


def ensure_parent_directory(path: Path) -> None:
    """Create the parent directory for a file path when it does not exist."""
    path.parent.mkdir(parents=True, exist_ok=True)


def save_json(data: dict[str, Any], path: Path) -> None:
    """Serialize a dictionary to a UTF-8 JSON file."""
    ensure_parent_directory(path)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    """Load and return a dictionary from a JSON file."""
    if not path.is_file():
        raise FileNotFoundError(f"Required file was not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def describe_compute_devices() -> str:
    """Return a human-readable description of TensorFlow compute devices."""
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError:
                pass
        return f"GPU acceleration enabled ({len(gpus)} device(s) detected)."
    return "No CUDA GPU detected; training will use the CPU."

