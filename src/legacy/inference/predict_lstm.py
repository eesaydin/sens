import os
from datetime import datetime, timedelta

import joblib
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

from ...config import (
    DEFAULT_RISK_THRESHOLD,
    LOOKBACK_WINDOW,
    LSTM_FEATURE_COLUMNS,
    LSTM_MODEL_PATH,
    LSTM_SCALER_PATH,
)
from ..api.kandilli import fetch_date_range_quakes
from ..data.preprocess_lstm import compute_daily_features

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


def run_lstm_prediction(threshold: float = DEFAULT_RISK_THRESHOLD) -> dict:
    """
    Fetches real-time seismic data for the last 35 days from Kandilli Observatory,
    prepares normalized feature windows, and predicts the 7-day regional earthquake risk (M >= 4.0).
    """
    print("Running Marmara 7-Day Regional Seismic Risk Prediction (1D LSTM)...")

    if not LSTM_MODEL_PATH.exists() or not LSTM_SCALER_PATH.exists():
        raise FileNotFoundError(
            f"Required model or scaler missing:\n- Model: {LSTM_MODEL_PATH}\n- Scaler: {LSTM_SCALER_PATH}"
        )

    model = load_model(LSTM_MODEL_PATH)
    scaler = joblib.load(LSTM_SCALER_PATH)
    print("Neural network and feature scaler loaded.")

    end_date = datetime.now()
    start_date = end_date - timedelta(days=35)
    print(
        f"Querying live seismicity: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}"
    )

    df = fetch_date_range_quakes(start_date, end_date, show_progress=True)

    if df.empty:
        raise ValueError("No seismic records returned for the requested observation window.")

    print(f"Analyzed {len(df)} seismic events across the Marmara region.")

    daily = compute_daily_features(df)
    recent_sequence = daily.tail(LOOKBACK_WINDOW)

    if len(recent_sequence) < LOOKBACK_WINDOW:
        missing_days = LOOKBACK_WINDOW - len(recent_sequence)
        print(
            f"Observation window has {len(recent_sequence)} days; padding {missing_days} leading zero days..."
        )
        zeros = pd.DataFrame(0.0, index=range(missing_days), columns=LSTM_FEATURE_COLUMNS)
        input_matrix = np.concatenate([zeros.values, recent_sequence[LSTM_FEATURE_COLUMNS].values])
    else:
        input_matrix = recent_sequence[LSTM_FEATURE_COLUMNS].values

    scaled_matrix = scaler.transform(input_matrix)
    input_tensor = np.expand_dims(scaled_matrix, axis=0)  # Shape: (1, 30, 7)

    probability = float(model.predict(input_tensor, verbose=0)[0][0])
    is_alert = probability >= threshold
    status_label = "HIGH RISK" if is_alert else "NORMAL"

    print("\n" + "=" * 48)
    print(f"REPORT DATE: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 48)
    print(f"7-Day Earthquake Risk Score : {probability * 100:.2f}%")
    print(f"Alert Threshold             : {threshold * 100:.0f}%")
    print("-" * 48)

    if is_alert:
        print(f"STATUS: {status_label}")
        print("Elevated probability of an M >= 4.0 event within the next 7 days.")
        print(
            "   (Recent cumulative seismic energy or spatial clustering indicates heightened strain.)"
        )
    else:
        print(f"STATUS: {status_label}")
        print("Normal background seismicity observed.")
        print("   (Fault segments are exhibiting regular seismic dissipation.)")
    print("=" * 48 + "\n")

    return {
        "timestamp": datetime.now().isoformat(),
        "probability": probability,
        "threshold": threshold,
        "status": status_label,
        "is_alert": is_alert,
        "event_count": len(df),
    }


if __name__ == "__main__":
    run_lstm_prediction()
