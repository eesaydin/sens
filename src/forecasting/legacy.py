"""Frozen legacy checkpoints, adapted to correct dates and comparable spatial cells.

They were trained/selected using dates through 2025; these scores are NOT an
independent holdout for the old checkpoints. No weights or scalers are changed.
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import joblib
import numpy as np
import pandas as pd

from ..config import CONVLSTM_V5_MODEL_PATH, LSTM_MODEL_PATH, LSTM_SCALER_PATH
from .data import GRID


def predict_legacy(daily, indices, task, snapshot_dir=None):
    import tensorflow as tf

    try:
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    except RuntimeError:
        pass
    if task == "regional":
        model = tf.keras.models.load_model(
            snapshot_dir / LSTM_MODEL_PATH.name if snapshot_dir else LSTM_MODEL_PATH, compile=False
        )
        scaler = joblib.load(
            snapshot_dir / LSTM_SCALER_PATH.name if snapshot_dir else LSTM_SCALER_PATH
        )
        x = np.stack([daily["regional"][i - 30 : i, :7] for i in indices])
        x = scaler.transform(x.reshape(-1, 7)).reshape(x.shape)
        return model.predict(x, batch_size=64, verbose=0).ravel()
    model = tf.keras.models.load_model(
        snapshot_dir / CONVLSTM_V5_MODEL_PATH.name if snapshot_dir else CONVLSTM_V5_MODEL_PATH,
        compile=False,
    )
    # Original training's right-closed bins, including its extra row and column.
    a = np.arange(39.0, 42.0 + 0.2, 0.2)
    b = np.arange(26.0, 32.0 + 0.2, 0.2)
    frame = daily["frame"]
    d = (frame.date - daily["dates"][0]).dt.days.to_numpy()
    la = pd.cut(frame.latitude, a, labels=False, include_lowest=True).to_numpy()
    lo = pd.cut(frame.longitude, b, labels=False, include_lowest=True).to_numpy()
    keep = np.isfinite(la) & np.isfinite(lo)
    grid = np.zeros((len(daily["dates"]), len(a) - 1, len(b) - 1, 3), np.float32)
    ix = (d[keep], la[keep].astype(int), lo[keep].astype(int))
    np.add.at(grid[..., 0], ix, 1)
    np.maximum.at(grid[..., 1], ix, frame.magnitude.to_numpy()[keep])
    np.add.at(grid[..., 2], ix, np.power(10.0, 4.8 + 1.5 * frame.magnitude.to_numpy()[keep]))
    scale = np.array([432.0, 6.1, 126345866641408.0], np.float32)
    h, w = GRID.shape
    predictions = []
    for start in range(0, len(indices), 16):
        x = np.stack([grid[i - 30 : i] for i in indices[start : start + 16]])
        p = model(np.clip(x / scale, 0, 1), training=False).numpy()[:, :h, :w, 0]
        predictions.append(p)
        if start % 160 == 0:
            print(f"  Legacy ConvLSTM {start}/{len(indices)}", flush=True)
    return np.concatenate(predictions)
