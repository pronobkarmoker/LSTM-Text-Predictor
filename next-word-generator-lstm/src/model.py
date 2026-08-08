"""Keras LSTM language-model construction."""

from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers


class LSTMLanguageModel:
    """Factory for the next-word LSTM neural network."""

    def __init__(
        self,
        vocabulary_size: int,
        input_length: int,
        embedding_dim: int = 100,
        lstm_units: int = 150,
        dropout_rate: float = 0.2,
        learning_rate: float = 0.001,
    ) -> None:
        """Store and validate neural-network hyperparameters."""
        if vocabulary_size < 2 or input_length < 1:
            raise ValueError("Vocabulary size and input length must be positive.")
        if not 128 <= lstm_units <= 150:
            raise ValueError("LSTM units must be between 128 and 150.")
        if not 0.0 <= dropout_rate < 1.0:
            raise ValueError("Dropout rate must be in the range [0, 1).")
        self.vocabulary_size = vocabulary_size
        self.input_length = input_length
        self.embedding_dim = embedding_dim
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate

    def build(self) -> keras.Model:
        """Build and compile the Embedding-LSTM-Dropout-Softmax model."""
        model = keras.Sequential(
            [
                layers.Input(shape=(self.input_length,), name="token_sequence"),
                layers.Embedding(
                    input_dim=self.vocabulary_size,
                    output_dim=self.embedding_dim,
                    name="embedding",
                ),
                layers.LSTM(self.lstm_units, name="lstm"),
                layers.Dropout(self.dropout_rate, name="dropout"),
                layers.Dense(
                    self.vocabulary_size, activation="softmax", name="next_word"
                ),
            ],
            name="next_word_lstm",
        )
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model

