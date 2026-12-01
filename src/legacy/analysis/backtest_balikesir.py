import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

from ...config import (
    CONVLSTM_V5_MODEL_PATH,
    FOCUS_GRID_STEP,
    FOCUS_MAX_LAT,
    FOCUS_MAX_LON,
    FOCUS_MIN_LAT,
    FOCUS_MIN_LON,
)
from ..api.kandilli import fetch_date_range_quakes
from ..inference.predict_grid import focal_loss, normalize_grid_features

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


def run_balikesir_hindcast():
    """
    Backtesting analysis for the August 2025 Balikesir event (M6.1).
    Evaluates sensitivity when an event epicenter is near or just south of the monitored boundary.
    """
    target_event_date = datetime(2025, 8, 10)
    analysis_date = target_event_date - timedelta(days=1)

    print("BALIKESIR M6.1 SCENARIO BACKTEST")
    print(f"Simulation Date : {analysis_date.strftime('%Y-%m-%d')}")
    print(f"Target Event    : {target_event_date.strftime('%Y-%m-%d')} (M6.1 Balikesir)")
    print("-" * 52)
    print("Note: Grid boundaries cover [40.0° - 41.5° N].")
    print("-" * 52)

    if not CONVLSTM_V5_MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {CONVLSTM_V5_MODEL_PATH}")

    model = load_model(CONVLSTM_V5_MODEL_PATH, custom_objects={"loss_fn": focal_loss})
    print("ConvLSTM V5 model loaded.")

    start_date = analysis_date - timedelta(days=35)
    print(
        f"Querying historical data: {start_date.strftime('%Y-%m-%d')} to {analysis_date.strftime('%Y-%m-%d')}"
    )

    df = fetch_date_range_quakes(start_date, analysis_date, show_progress=True)
    if df.empty:
        raise ValueError("Could not retrieve seismic data for this scenario.")

    print(f"Retrieved {len(df)} seismic records.")

    lat_bins = np.arange(FOCUS_MIN_LAT, FOCUS_MAX_LAT + FOCUS_GRID_STEP, FOCUS_GRID_STEP)
    lon_bins = np.arange(FOCUS_MIN_LON, FOCUS_MAX_LON + FOCUS_GRID_STEP, FOCUS_GRID_STEP)

    n_lat = len(lat_bins) - 1
    n_lon = len(lon_bins) - 1
    n_days = 30
    n_features = 3

    df["date"] = pd.to_datetime(df["date"])
    df["energy"] = 10 ** (4.8 + 1.5 * df["magnitude"])

    window_end = pd.Timestamp(analysis_date).normalize()
    window_start = window_end - timedelta(days=n_days - 1)

    daily_input = np.zeros((1, n_days, n_lat, n_lon, n_features), dtype=np.float32)

    for d in range(n_days):
        day_start = window_start + timedelta(days=d)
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

    norm_input = normalize_grid_features(daily_input)
    heatmap = model.predict(norm_input, verbose=0)[0, :, :, 0]

    max_risk = float(np.max(heatmap))
    avg_risk = float(np.mean(heatmap))

    print("\n" + "=" * 52)
    print("BALIKESIR BACKTEST RESULTS")
    print("=" * 52)
    print(f"Peak Predicted Probability : {max_risk * 100:.2f}%")
    print(f"Regional Average Risk      : {avg_risk * 100:.4f}%")
    print("=" * 52 + "\n")

    return {"max_risk": max_risk, "avg_risk": avg_risk}


if __name__ == "__main__":
    run_balikesir_hindcast()
