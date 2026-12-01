import os

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import LSTM, BatchNormalization, Dense, Dropout
from tensorflow.keras.models import Sequential

from ...config import LSTM_MODEL_PATH, MODELS_DIR, X_LSTM_PATH, Y_LSTM_PATH

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


def build_lstm_model(input_shape: tuple) -> Sequential:
    """
    Constructs a 2-layer stacked LSTM network for multi-channel seismic sequence classification.
    """
    model = Sequential(
        [
            LSTM(128, return_sequences=True, input_shape=input_shape),
            Dropout(0.4),
            BatchNormalization(),
            LSTM(64, return_sequences=False),
            Dropout(0.4),
            Dense(32, activation="relu"),
            Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.Precision(name="precision"),
        ],
    )
    return model


def train_lstm_model(epochs: int = 60, batch_size: int = 32):
    """
    Trains the regional 1D LSTM model on X_lstm.npy and y_lstm.npy,
    applying class weighting to penalize false negatives on earthquake days.
    """
    print("Starting Regional LSTM Model Training...")

    if not X_LSTM_PATH.exists() or not Y_LSTM_PATH.exists():
        raise FileNotFoundError(
            f"Training arrays not found. Please run preprocess_lstm first: {X_LSTM_PATH}"
        )

    X = np.load(X_LSTM_PATH)
    y = np.load(Y_LSTM_PATH)
    print(f"Dataset Loaded: X={X.shape}, y={y.shape}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training Samples: {len(X_train)} | Test Samples: {len(X_test)}")

    # Class weighting for imbalance (doubling earthquake penalty)
    weights = class_weight.compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weights = {0: float(weights[0]), 1: float(weights[1] * 2.0)}
    print(f"Applied Class Weights: {class_weights}")

    model = build_lstm_model((X_train.shape[1], X_train.shape[2]))
    model.summary()

    early_stop = EarlyStopping(
        monitor="val_recall", mode="max", patience=15, restore_best_weights=True
    )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = ModelCheckpoint(
        str(LSTM_MODEL_PATH), monitor="val_recall", mode="max", save_best_only=True
    )

    history = model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_test, y_test),
        class_weight=class_weights,
        callbacks=[early_stop, checkpoint],
        verbose=1,
    )

    eval_results = model.evaluate(X_test, y_test, verbose=0)
    eval_results[0]
    acc = eval_results[1]
    rec = eval_results[2]
    prec = eval_results[3] if len(eval_results) > 3 else 0.0

    print("\n" + "=" * 45)
    print(f"TRAINING COMPLETE: {LSTM_MODEL_PATH}")
    print(f"Test Accuracy  : {acc * 100:.2f}%")
    print(f"Test Recall    : {rec * 100:.2f}% (Seismic Event Detection)")
    print(f"Test Precision : {prec * 100:.2f}% (Alarm Fidelity)")
    print("=" * 45)

    return model, history


if __name__ == "__main__":
    train_lstm_model()
