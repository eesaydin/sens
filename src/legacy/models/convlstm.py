import os

import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score, precision_score, recall_score
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import BatchNormalization, Conv2D, ConvLSTM2D, Dropout
from tensorflow.keras.models import Sequential

from ...config import CONVLSTM_MODEL_PATH, MODELS_DIR, X_GRID_PATH, Y_GRID_PATH

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


def focal_loss(gamma=2.0, alpha=0.75):
    """
    Focal Loss designed for severe spatial class imbalance in earthquake grids.
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """

    def loss_fn(y_true, y_pred):
        epsilon = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)
        p_t = tf.where(tf.equal(y_true, 1), y_pred, 1.0 - y_pred)
        alpha_t = tf.where(tf.equal(y_true, 1), alpha, 1.0 - alpha)
        focal = -alpha_t * tf.math.pow((1.0 - p_t), gamma) * tf.math.log(p_t)
        return tf.reduce_mean(focal)

    return loss_fn


def tversky_loss(alpha=0.3, beta=0.7):
    """
    Tversky Loss: Optimizes for high Recall by assigning higher penalty (beta=0.7)
    to False Negatives (missed quakes) than False Positives (alpha=0.3).
    """

    def loss_fn(y_true, y_pred):
        y_true_f = tf.reshape(tf.cast(y_true, tf.float32), [-1])
        y_pred_f = tf.reshape(tf.cast(y_pred, tf.float32), [-1])
        tp = tf.reduce_sum(y_true_f * y_pred_f)
        fp = tf.reduce_sum((1.0 - y_true_f) * y_pred_f)
        fn = tf.reduce_sum(y_true_f * (1.0 - y_pred_f))
        epsilon = 1e-7
        tversky_index = (tp + epsilon) / (tp + alpha * fp + beta * fn + epsilon)
        return 1.0 - tversky_index

    return loss_fn


def build_convlstm_model(input_shape: tuple, loss_type: str = "focal") -> Sequential:
    """
    Builds a deep spatio-temporal ConvLSTM network with spatial 2D convolutions.
    """
    model = Sequential(
        [
            ConvLSTM2D(
                filters=32,
                kernel_size=(3, 3),
                padding="same",
                return_sequences=True,
                dropout=0.3,
                recurrent_dropout=0.3,
                input_shape=input_shape,
            ),
            BatchNormalization(),
            ConvLSTM2D(
                filters=16,
                kernel_size=(3, 3),
                padding="same",
                return_sequences=False,
                dropout=0.3,
                recurrent_dropout=0.3,
            ),
            BatchNormalization(),
            Dropout(0.3),
            Conv2D(filters=1, kernel_size=(1, 1), activation="sigmoid", padding="same"),
        ]
    )

    selected_loss = tversky_loss() if loss_type == "tversky" else focal_loss()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss=selected_loss,
        metrics=[
            "accuracy",
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.Precision(name="precision"),
        ],
    )
    return model


def train_convlstm_model(epochs: int = 30, batch_size: int = 32, loss_type: str = "focal"):
    """
    Trains the ConvLSTM network chronologically (no future data leakage)
    and evaluates threshold performance across candidate cutoffs.
    """
    print(f"ConvLSTM Model Training Started (Loss: {loss_type.upper()})...")

    if not X_GRID_PATH.exists() or not Y_GRID_PATH.exists():
        raise FileNotFoundError(f"Spatial arrays missing. Run preprocess_grid first: {X_GRID_PATH}")

    X = np.load(X_GRID_PATH)
    y = np.load(Y_GRID_PATH)
    print(f"Dataset Loaded: X={X.shape}, y={y.shape}")

    # Chronological Split (prevents time-leakage)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    print(f"Chronological Partition: Train {X_train.shape} | Test {X_test.shape}")

    pos_pixels = float(np.sum(y_train))
    total_pixels = float(y_train.size)
    print(f"Positive Pixel Ratio: {pos_pixels / total_pixels * 100:.4f}%")

    model = build_convlstm_model(
        (X_train.shape[1], X_train.shape[2], X_train.shape[3], X_train.shape[4]),
        loss_type=loss_type,
    )
    model.summary()

    early_stop = EarlyStopping(
        monitor="val_loss", mode="min", patience=10, restore_best_weights=True
    )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = ModelCheckpoint(
        str(CONVLSTM_MODEL_PATH), monitor="val_loss", mode="min", save_best_only=True
    )

    history = model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_test, y_test),
        callbacks=[early_stop, checkpoint],
        verbose=1,
    )

    print(f"\nModel saved to: {CONVLSTM_MODEL_PATH}")

    # Threshold Tuning Analysis
    print("\nEVALUATING DECISION THRESHOLDS:")
    y_pred_prob = model.predict(X_test, verbose=0)
    y_true_flat = y_test.flatten()
    y_pred_flat = y_pred_prob.flatten()

    thresholds = [0.4, 0.5, 0.6, 0.7, 0.8, 0.85]
    print("=" * 55)
    print(f"{'Threshold':<10} | {'Recall (%)':<12} | {'Precision (%)':<15} | {'F1-Score':<10}")
    print("=" * 55)

    for thr in thresholds:
        y_pred_bin = (y_pred_flat >= thr).astype(int)
        rec = recall_score(y_true_flat, y_pred_bin, zero_division=0)
        prec = precision_score(y_true_flat, y_pred_bin, zero_division=0)
        f1 = f1_score(y_true_flat, y_pred_bin, zero_division=0)
        print(f"{thr:<10} | {rec * 100:<12.2f} | {prec * 100:<15.2f} | {f1:.4f}")
    print("=" * 55)

    return model, history


if __name__ == "__main__":
    train_convlstm_model()
