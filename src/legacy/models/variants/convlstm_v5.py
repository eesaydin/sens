"""Legacy ConvLSTM V5 training script (focal loss, per-feature min-max scaling).

This is the script that produced ``models/convlstm_v5.keras``. It is kept unchanged in
behaviour so the 2026-09-06 audit can be reproduced. Known issues from that audit:
features are scaled on the full dataset before the train/test split, and the test set
is also used for early stopping.

Run from a directory containing ``X_grid.npy`` and ``y_grid.npy``:

    python -m src.legacy.models.variants.convlstm_v5
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import auc, f1_score, precision_recall_curve, precision_score, recall_score
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import BatchNormalization, Conv2D, ConvLSTM2D, Dropout
from tensorflow.keras.models import Sequential

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]


def focal_loss(alpha=0.75, gamma=2.0):
    """Binary focal loss, FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)."""

    def loss_fn(y_true, y_pred):
        epsilon = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)
        cross_entropy = -y_true * tf.math.log(y_pred) - (1 - y_true) * tf.math.log(1 - y_pred)
        p_t = y_true * y_pred + (1 - y_true) * (1 - y_pred)
        alpha_t = y_true * alpha + (1 - y_true) * (1 - alpha)
        return tf.reduce_mean(alpha_t * tf.pow(1 - p_t, gamma) * cross_entropy)

    return loss_fn


def normalize_features(X):
    """Scale each channel to [0, 1] using its global min and max."""
    X_normalized = np.zeros_like(X, dtype=np.float32)
    for f in range(X.shape[-1]):
        channel = X[..., f]
        low, high = channel.min(), channel.max()
        if high > low:
            X_normalized[..., f] = (channel - low) / (high - low)
        print(f"  channel {f}: [{low:.2f}, {high:.2f}] -> [0, 1]")
    return X_normalized


def build_model(input_shape):
    model = Sequential(
        [
            ConvLSTM2D(
                filters=64,
                kernel_size=(3, 3),
                padding="same",
                return_sequences=True,
                dropout=0.2,
                recurrent_dropout=0.2,
                input_shape=input_shape,
            ),
            BatchNormalization(),
            ConvLSTM2D(
                filters=32,
                kernel_size=(3, 3),
                padding="same",
                return_sequences=False,
                dropout=0.2,
                recurrent_dropout=0.2,
            ),
            BatchNormalization(),
            Dropout(0.3),
            Conv2D(filters=1, kernel_size=(1, 1), activation="sigmoid", padding="same"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss=focal_loss(alpha=0.75, gamma=2.0),
        metrics=[
            "accuracy",
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.Precision(name="precision"),
        ],
    )
    return model


def train_model():
    try:
        X = np.load("X_grid.npy")
        y = np.load("y_grid.npy")
    except FileNotFoundError:
        sys.exit("X_grid.npy / y_grid.npy not found; run `python main.py preprocess-grid` first.")
    print(f"Loaded X={X.shape}, y={y.shape}")

    print("Scaling channels:")
    X = normalize_features(X)

    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    print(f"Train {X_train.shape}, test {X_test.shape}")

    positives = np.sum(y_train)
    ratio = (y_train.size - positives) / positives if positives > 0 else 1.0
    print(f"Negative/positive cell ratio: {ratio:.2f}")

    model = build_model(X_train.shape[1:])
    model.summary()
    history = model.fit(
        X_train,
        y_train,
        epochs=50,
        batch_size=32,
        validation_data=(X_test, y_test),
        callbacks=[
            EarlyStopping(
                monitor="val_loss", mode="min", patience=10, restore_best_weights=True, verbose=1
            ),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6, verbose=1),
        ],
        verbose=1,
    )
    model.save("marmara_convlstm_v5.keras")
    print("Saved marmara_convlstm_v5.keras")

    y_true = y_test.flatten()
    y_prob = model.predict(X_test, verbose=0).flatten()

    print(f"\n{'threshold':<10} {'recall %':>10} {'precision %':>12} {'F1':>8}")
    results = []
    for threshold in THRESHOLDS:
        y_pred = (y_prob >= threshold).astype(int)
        row = {
            "threshold": threshold,
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
        }
        results.append(row)
        print(
            f"{threshold:<10} {row['recall'] * 100:>10.2f} "
            f"{row['precision'] * 100:>12.2f} {row['f1']:>8.4f}"
        )
    best = max(results, key=lambda r: r["f1"])

    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(recall_curve, precision_curve)
    print(f"Best F1 {best['f1']:.4f} at threshold {best['threshold']}; PR-AUC {pr_auc:.4f}")

    plot_summary(
        history, results, best, precision_curve, recall_curve, pr_auc, model, X_test, y_test
    )


def plot_summary(
    history, results, best, precision_curve, recall_curve, pr_auc, model, X_test, y_test
):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    for ax, metric in [(axes[0, 0], "loss"), (axes[0, 1], "recall")]:
        ax.plot(history.history[metric], label=f"train {metric}")
        ax.plot(history.history[f"val_{metric}"], label=f"val {metric}")
        ax.set_title(f"{metric} history")
        ax.set_xlabel("epoch")
        ax.legend()

    axes[0, 2].plot(recall_curve, precision_curve, label=f"PR curve (AUC={pr_auc:.3f})")
    axes[0, 2].set_xlabel("recall")
    axes[0, 2].set_ylabel("precision")
    axes[0, 2].legend()

    thresholds = [r["threshold"] for r in results]
    for key, style in [("recall", "b-o"), ("precision", "g-o"), ("f1", "r-o")]:
        axes[1, 0].plot(thresholds, [r[key] for r in results], style, label=key)
    axes[1, 0].axvline(x=best["threshold"], color="red", linestyle="--", alpha=0.5)
    axes[1, 0].set_xlabel("threshold")
    axes[1, 0].legend()

    idx = np.random.randint(0, len(X_test))
    predicted = model.predict(X_test[idx : idx + 1], verbose=0)[0]
    image = axes[1, 1].imshow(y_test[idx][:, :, 0], cmap="Reds", origin="lower", vmin=0, vmax=1)
    axes[1, 1].set_title("observed")
    plt.colorbar(image, ax=axes[1, 1])
    alarm = (predicted[:, :, 0] >= best["threshold"]).astype(float)
    image = axes[1, 2].imshow(alarm, cmap="Reds", origin="lower", vmin=0, vmax=1)
    axes[1, 2].set_title(f"predicted (threshold={best['threshold']})")
    plt.colorbar(image, ax=axes[1, 2])

    fig.suptitle(f"ConvLSTM V5 | best F1={best['f1']:.4f} | PR-AUC={pr_auc:.4f}", fontweight="bold")
    fig.tight_layout()
    fig.savefig("convlstm_v5_analysis.png", dpi=150)
    print("Saved convlstm_v5_analysis.png")


if __name__ == "__main__":
    train_model()
