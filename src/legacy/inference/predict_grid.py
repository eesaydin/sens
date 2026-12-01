import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import load_model

from ...config import (
    CONVLSTM_MODEL_PATH,
    CONVLSTM_V5_MODEL_PATH,
    FOCUS_GRID_STEP,
    FOCUS_MAX_LAT,
    FOCUS_MAX_LON,
    FOCUS_MIN_LAT,
    FOCUS_MIN_LON,
)
from ..api.kandilli import fetch_date_range_quakes

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


def focal_loss(alpha=0.75, gamma=2.0):
    def loss_fn(y_true, y_pred):
        epsilon = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)
        cross_entropy = -y_true * tf.math.log(y_pred) - (1.0 - y_true) * tf.math.log(1.0 - y_pred)
        p_t = y_true * y_pred + (1.0 - y_true) * (1.0 - y_pred)
        focal_weight = tf.pow(1.0 - p_t, gamma)
        alpha_weight = y_true * alpha + (1.0 - y_true) * (1.0 - alpha)
        focal_loss_val = alpha_weight * focal_weight * cross_entropy
        return tf.reduce_mean(focal_loss_val)

    return loss_fn


def normalize_grid_features(X: np.ndarray) -> np.ndarray:
    """
    Normalizes 3-channel spatio-temporal inputs (Count, Max Mag, Total Energy) to [0, 1].
    """
    X_norm = np.zeros_like(X, dtype=np.float32)
    X_norm[:, :, :, :, 0] = (X[:, :, :, :, 0] - 0.0) / (432.0 - 0.0)
    X_norm[:, :, :, :, 1] = (X[:, :, :, :, 1] - 0.0) / (6.10 - 0.0)
    X_norm[:, :, :, :, 2] = (X[:, :, :, :, 2] - 0.0) / (126345866641408.0 - 0.0)
    return np.clip(X_norm, 0.0, 1.0)


def run_grid_prediction(threshold: float = 0.40, model_path=None) -> dict:
    """
    Executes live 2D spatial grid forecasting using ConvLSTM.
    Calculates cell-by-cell seismic hazard probabilities across the Marmara fault system.
    """
    if model_path is None:
        model_path = (
            CONVLSTM_V5_MODEL_PATH if CONVLSTM_V5_MODEL_PATH.exists() else CONVLSTM_MODEL_PATH
        )

    print(f"Running Marmara 2D Spatio-Temporal Risk Prediction ({model_path.name})...")

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = load_model(model_path, custom_objects={"loss_fn": focal_loss})
    print("ConvLSTM model loaded successfully.")

    end_date = datetime.now()
    start_date = end_date - timedelta(days=35)
    print(
        f"Querying live seismicity: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}"
    )

    df = fetch_date_range_quakes(start_date, end_date, show_progress=True)
    if df.empty:
        raise ValueError("No seismic records returned.")

    print(f"Retrieved {len(df)} seismic events.")

    lat_bins = np.arange(FOCUS_MIN_LAT, FOCUS_MAX_LAT + FOCUS_GRID_STEP, FOCUS_GRID_STEP)
    lon_bins = np.arange(FOCUS_MIN_LON, FOCUS_MAX_LON + FOCUS_GRID_STEP, FOCUS_GRID_STEP)

    n_lat = len(lat_bins) - 1
    n_lon = len(lon_bins) - 1
    n_days = 30
    n_features = 3

    df["date"] = pd.to_datetime(df["date"])
    df["energy"] = 10 ** (4.8 + 1.5 * df["magnitude"])

    target_end_date = df["date"].max().normalize()
    target_start_date = target_end_date - timedelta(days=n_days - 1)

    daily_input = np.zeros((1, n_days, n_lat, n_lon, n_features), dtype=np.float32)

    for d in range(n_days):
        day_start = target_start_date + timedelta(days=d)
        day_end = day_start + timedelta(days=1)
        daily_events = df[(df["date"] >= day_start) & (df["date"] < day_end)]

        if len(daily_events) > 0:
            counts, _, _ = np.histogram2d(
                daily_events["latitude"], daily_events["longitude"], bins=[lat_bins, lon_bins]
            )
            daily_input[0, d, :, :, 0] = counts

            for _, event in daily_events.iterrows():
                lat_idx = int((event["latitude"] - FOCUS_MIN_LAT) / FOCUS_GRID_STEP)
                lon_idx = int((event["longitude"] - FOCUS_MIN_LON) / FOCUS_GRID_STEP)

                if 0 <= lat_idx < n_lat and 0 <= lon_idx < n_lon:
                    if event["magnitude"] > daily_input[0, d, lat_idx, lon_idx, 1]:
                        daily_input[0, d, lat_idx, lon_idx, 1] = event["magnitude"]
                    daily_input[0, d, lat_idx, lon_idx, 2] += event["energy"]

    normalized_input = normalize_grid_features(daily_input)
    prediction_heatmap = model.predict(normalized_input, verbose=0)[0, :, :, 0]

    max_prob = float(np.max(prediction_heatmap))
    avg_prob = float(np.mean(prediction_heatmap))
    is_alert = max_prob > threshold
    status_label = "ELEVATED RISK" if is_alert else "NORMAL"

    # Identify peak probability coordinates
    peak_idx = np.unravel_index(np.argmax(prediction_heatmap), prediction_heatmap.shape)
    peak_lat = FOCUS_MIN_LAT + (peak_idx[0] * FOCUS_GRID_STEP) + (FOCUS_GRID_STEP / 2)
    peak_lon = FOCUS_MIN_LON + (peak_idx[1] * FOCUS_GRID_STEP) + (FOCUS_GRID_STEP / 2)

    print("\n" + "=" * 52)
    print(f"ANALYSIS DATE: {target_end_date.strftime('%Y-%m-%d')}")
    print("=" * 52)
    print(f"Peak Grid Cell Probability : {max_prob * 100:.2f}%")
    print(f"Mean Regional Background   : {avg_prob * 100:.4f}%")
    print(f"Peak Epicenter Coordinates : Lat ~{peak_lat:.2f}, Lon ~{peak_lon:.2f}")
    print(f"Alert Threshold            : {threshold * 100:.0f}%")
    print("-" * 52)

    if is_alert:
        print(f"STATUS: {status_label}")
        print(
            f"ConvLSTM detected localized seismic stress ({max_prob * 100:.1f}%) near Lat {peak_lat:.2f}, Lon {peak_lon:.2f}."
        )
    else:
        print(f"STATUS: {status_label}")
        print("No critical spatial clustering or anomalous energy accumulation detected.")
    print("=" * 52 + "\n")

    return {
        "max_risk": max_prob,
        "avg_risk": avg_prob,
        "peak_coordinates": (peak_lat, peak_lon),
        "status": status_label,
        "heatmap": prediction_heatmap,
    }


if __name__ == "__main__":
    run_grid_prediction()
